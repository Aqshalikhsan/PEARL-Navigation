"""
Flight Controller Interface — converts PPO action to PPM signals via Arduino.

Hardware path:
  Laptop → USB-UART → Arduino → PPM → ELRS TX trainer port → ELRS RX → iNav FC
"""

import time
import struct
import threading
import numpy as np

try:
    import serial
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False
    print("[FlightController] pyserial not installed — mock mode.")


class FlightController:
    """
    Sends drone control commands to Arduino via serial.
    Arduino firmware expected to receive: <ch1,ch2,ch3,ch4,ch5>\\n (PPM microseconds)

    Channel mapping (iNav default):
        CH1 = Roll     (aileron)
        CH2 = Pitch    (elevator)
        CH3 = Throttle
        CH4 = Yaw      (rudder)
        CH5 = AUX1     (arm/mode)
    """

    CH_MID = 1500
    CH_MIN = 1000
    CH_MAX = 2000

    def __init__(self, cfg: dict):
        serial_cfg       = cfg.get("serial", {})
        self.port        = serial_cfg.get("port",     "/dev/ttyUSB0")
        self.baudrate    = serial_cfg.get("baudrate",  115200)
        self.ch_min      = serial_cfg.get("channel_min", 1000)
        self.ch_max      = serial_cfg.get("channel_max", 2000)
        self.ch_mid      = serial_cfg.get("channel_mid", 1500)
        self.throttle_ch = serial_cfg.get("throttle_ch", 3) - 1   # 0-indexed
        self.roll_ch     = serial_cfg.get("roll_ch",     1) - 1
        self.pitch_ch    = serial_cfg.get("pitch_ch",    2) - 1
        self.yaw_ch      = serial_cfg.get("yaw_ch",      4) - 1

        # Control params
        ctrl_cfg         = cfg.get("control", {})
        self.max_speed   = ctrl_cfg.get("max_forward_speed", 2.5)
        self.max_yaw     = ctrl_cfg.get("max_yaw_rate",     120.0)   # deg/s
        self.alpha       = ctrl_cfg.get("action_smoothing",   0.7)   # EMA

        # 5 channels: [roll, pitch, throttle, yaw, aux1]
        self._channels   = [self.ch_mid] * 5
        self._channels[self.throttle_ch] = 1200   # safe idle throttle
        self._channels[4]                = 1800   # AUX1 = ARM

        self._prev_action = np.zeros(2)
        self._armed       = False
        self._lock        = threading.Lock()
        self._ser         = None

        if SERIAL_AVAILABLE:
            self._connect()

    # ── Connection ───────────────────────────────────────────────────────

    def _connect(self):
        try:
            self._ser = serial.Serial(
                self.port, self.baudrate,
                timeout=0.1, write_timeout=0.1
            )
            time.sleep(1.5)   # Arduino resets on serial connect
            print(f"[FlightController] Connected: {self.port} @ {self.baudrate} baud")
        except Exception as e:
            print(f"[FlightController] Serial connect failed: {e} — mock mode.")
            self._ser = None

    def close(self):
        if self._ser and self._ser.is_open:
            self._send_channels([self.ch_mid] * 5)   # neutral before close
            time.sleep(0.1)
            self._ser.close()
            print("[FlightController] Serial closed.")

    # ── ARM / DISARM ─────────────────────────────────────────────────────

    def arm(self):
        """Arm the flight controller (AUX1 high)."""
        with self._lock:
            self._channels[4] = 1800   # ARM
            self._channels[self.throttle_ch] = 1100
        self._send_channels(self._channels)
        self._armed = True
        print("[FlightController] ARMED")

    def disarm(self):
        """Disarm immediately (AUX1 low, throttle min)."""
        with self._lock:
            self._channels[4] = 1000   # DISARM
            self._channels[self.throttle_ch] = self.ch_min
        self._send_channels(self._channels)
        self._armed = False
        print("[FlightController] DISARMED")

    def emergency_stop(self):
        """Cut throttle and disarm immediately."""
        channels = [self.ch_mid] * 5
        channels[self.throttle_ch] = self.ch_min
        channels[4] = 1000
        self._send_channels(channels)
        self._armed = False
        print("[FlightController] EMERGENCY STOP")

    # ── Action conversion ─────────────────────────────────────────────────

    def send_action(self, action: np.ndarray, hover_throttle: int = 1550):
        """
        Convert PPO action [v_x, omega_z] to PPM channels and send.

        Args:
            action:          (2,) — [v_x m/s, omega_z deg/s]
            hover_throttle:  base throttle to maintain altitude
        """
        # EMA smoothing
        action = self.alpha * action + (1 - self.alpha) * self._prev_action
        self._prev_action = action.copy()

        v_x     = float(np.clip(action[0], -self.max_speed, self.max_speed))
        omega_z = float(np.clip(action[1], -self.max_yaw,   self.max_yaw))

        # Map v_x  → pitch (forward = negative pitch in NED)
        pitch_us = self._map(v_x, -self.max_speed, self.max_speed,
                             self.ch_max, self.ch_min)    # inverted: fwd = lower pitch

        # Map omega_z → yaw
        yaw_us   = self._map(omega_z, -self.max_yaw, self.max_yaw,
                             self.ch_min, self.ch_max)

        with self._lock:
            self._channels[self.pitch_ch]    = int(pitch_us)
            self._channels[self.yaw_ch]      = int(yaw_us)
            self._channels[self.roll_ch]     = self.ch_mid          # no lateral
            self._channels[self.throttle_ch] = hover_throttle
            channels = self._channels.copy()

        self._send_channels(channels)

    def send_neutral(self):
        """Send neutral channels (hover, no yaw/pitch change)."""
        with self._lock:
            channels = [self.ch_mid] * 5
            channels[self.throttle_ch] = 1550
            channels[4] = 1800 if self._armed else 1000
        self._send_channels(channels)

    # ── Internal ─────────────────────────────────────────────────────────

    def _map(self, val, in_min, in_max, out_min, out_max) -> float:
        """Linear mapping with clamp."""
        ratio = (val - in_min) / (in_max - in_min + 1e-9)
        out   = out_min + ratio * (out_max - out_min)
        return float(np.clip(out, min(out_min, out_max), max(out_min, out_max)))

    def _send_channels(self, channels: list):
        """
        Serialize and send channel values to Arduino.
        Format: <1500,1500,1200,1500,1800>\\n
        """
        msg = "<" + ",".join(str(int(c)) for c in channels) + ">\n"
        if self._ser and self._ser.is_open:
            try:
                self._ser.write(msg.encode("ascii"))
                self._ser.flush()
            except Exception as e:
                print(f"[FlightController] Serial write error: {e}")
        # else: mock — silently drop

    def get_channels(self) -> list:
        with self._lock:
            return self._channels.copy()

    @property
    def is_armed(self) -> bool:
        return self._armed
