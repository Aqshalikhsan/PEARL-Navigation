"""
MAVLink Telemetry Monitor — reads attitude, battery, flight status from iNav FC.

Runs in background thread, exposes latest telemetry via get_telemetry().
"""

import threading
import time
from dataclasses import dataclass, field

try:
    from pymavlink import mavutil

    MAVLINK_AVAILABLE = True
except ImportError:
    MAVLINK_AVAILABLE = False
    print("[MAVLink] pymavlink not installed — mock telemetry.")


@dataclass
class TelemetryData:
    """Latest snapshot of flight telemetry."""

    # Attitude
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    # Position (if GPS enabled)
    lat: float = 0.0
    lon: float = 0.0
    alt_m: float = 0.0
    # Velocity
    vx_ms: float = 0.0
    vy_ms: float = 0.0
    vz_ms: float = 0.0
    # Power
    battery_v: float = 16.8
    battery_pct: float = 100.0
    # Status
    armed: bool = False
    flight_mode: str = "UNKNOWN"
    is_flying: bool = False
    # Timing
    timestamp: float = field(default_factory=time.time)
    # Safety
    min_dist_m: float = 99.0  # from distance sensor if available


class MAVLinkTelemetry:
    """
    Background MAVLink listener.
    Connects to iNav FC via UDP (or serial) and parses key messages.
    """

    def __init__(self, cfg: dict):
        mav_cfg = cfg.get("mavlink", {})
        self.connection_str = mav_cfg.get("connection", "udp:127.0.0.1:14550")
        self.log_telemetry = mav_cfg.get("log_telemetry", True)
        self.log_path = mav_cfg.get("log_path", "logs/flight_logs/")

        self._data = TelemetryData()
        self._lock = threading.Lock()
        self._running = False
        self._thread = None
        self._conn = None

        # Safety thresholds from deploy config
        safety_cfg = cfg.get("safety", {})
        self.battery_min_v = safety_cfg.get("battery_min_voltage", 14.0)
        self.max_mission_sec = safety_cfg.get("max_mission_time", 300)

        self._log_file = None
        self._start_time = None

    # ── Public API ───────────────────────────────────────────────────────

    def start(self):
        """Start background telemetry thread."""
        import os

        os.makedirs(self.log_path, exist_ok=True)

        if self.log_telemetry:
            ts = time.strftime("%Y%m%d_%H%M%S")
            log_fn = f"{self.log_path}telemetry_{ts}.csv"
            self._log_file = open(log_fn, "w")
            self._log_file.write("time,roll,pitch,yaw,alt,vx,vy,vz,bat_v,bat_pct,armed,mode\n")
            print(f"[MAVLink] Logging to {log_fn}")

        self._running = True
        self._start_time = time.time()
        self._thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._thread.start()
        print(f"[MAVLink] Started — {self.connection_str}")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)
        if self._log_file:
            self._log_file.close()
        if self._conn:
            try:
                self._conn.close()
            except Exception:
                pass
        print("[MAVLink] Stopped.")

    def get_telemetry(self) -> TelemetryData:
        """Thread-safe snapshot of latest telemetry."""
        with self._lock:
            import copy

            return copy.copy(self._data)

    def is_safe(self) -> bool:
        """Check basic safety conditions — call every inference step."""
        d = self.get_telemetry()
        if d.battery_v < self.battery_min_v:
            print(f"[MAVLink] LOW BATTERY: {
                    d.battery_v:.1f}V < {
                    self.battery_min_v}V")
            return False
        elapsed = time.time() - (self._start_time or time.time())
        if elapsed > self.max_mission_sec:
            print(f"[MAVLink] MISSION TIMEOUT: {elapsed:.0f}s")
            return False
        return True

    def elapsed_time(self) -> float:
        if self._start_time is None:
            return 0.0
        return time.time() - self._start_time

    # ── Internal ─────────────────────────────────────────────────────────

    def _connect(self):
        if not MAVLINK_AVAILABLE:
            return False
        try:
            self._conn = mavutil.mavlink_connection(self.connection_str)
            self._conn.wait_heartbeat(timeout=5)
            print(f"[MAVLink] Heartbeat received from system " f"{self._conn.target_system}")
            return True
        except Exception as e:
            print(f"[MAVLink] Connection failed: {e}")
            return False

    def _listen_loop(self):
        connected = self._connect()
        if not connected:
            print("[MAVLink] Running in mock telemetry mode.")
            self._mock_loop()
            return

        import math

        while self._running:
            try:
                msg = self._conn.recv_match(blocking=True, timeout=0.5)
                if msg is None:
                    continue
                mt = msg.get_type()

                with self._lock:
                    if mt == "ATTITUDE":
                        self._data.roll_deg = math.degrees(msg.roll)
                        self._data.pitch_deg = math.degrees(msg.pitch)
                        self._data.yaw_deg = math.degrees(msg.yaw)
                        self._data.timestamp = time.time()

                    elif mt == "GLOBAL_POSITION_INT":
                        self._data.lat = msg.lat / 1e7
                        self._data.lon = msg.lon / 1e7
                        self._data.alt_m = msg.alt / 1000.0
                        self._data.vx_ms = msg.vx / 100.0
                        self._data.vy_ms = msg.vy / 100.0
                        self._data.vz_ms = msg.vz / 100.0

                    elif mt == "SYS_STATUS":
                        self._data.battery_v = msg.voltage_battery / 1000.0
                        self._data.battery_pct = msg.battery_remaining

                    elif mt == "HEARTBEAT":
                        self._data.armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                        self._data.is_flying = self._data.armed

                    elif mt == "DISTANCE_SENSOR":
                        self._data.min_dist_m = msg.current_distance / 100.0

                    # Log
                    if self.log_telemetry and self._log_file:
                        d = self._data
                        self._log_file.write(f"{
                                d.timestamp:.3f},{
                                d.roll_deg:.2f},{
                                d.pitch_deg:.2f}," f"{
                                d.yaw_deg:.2f},{
                                d.alt_m:.2f},{
                                d.vx_ms:.2f}," f"{
                                d.vy_ms:.2f},{
                                    d.vz_ms:.2f},{
                                        d.battery_v:.2f}," f"{
                                            d.battery_pct:.1f},{
                                                d.armed},{
                                                    d.flight_mode}\n")

            except Exception as e:
                if self._running:
                    print(f"[MAVLink] Parse error: {e}")
                time.sleep(0.1)

    def _mock_loop(self):
        """Simulate reasonable telemetry values for testing."""
        import math

        t0 = time.time()
        while self._running:
            t = time.time() - t0
            with self._lock:
                self._data.roll_deg = 2.0 * math.sin(t * 0.5)
                self._data.pitch_deg = 1.5 * math.cos(t * 0.3)
                self._data.yaw_deg = (t * 15.0) % 360
                self._data.alt_m = 2.5 + 0.1 * math.sin(t)
                self._data.battery_v = max(14.5, 16.8 - t * 0.002)
                self._data.battery_pct = max(20.0, 100.0 - t * 0.1)
                self._data.armed = True
                self._data.is_flying = True
                self._data.timestamp = time.time()
            time.sleep(0.05)  # 20 Hz mock
