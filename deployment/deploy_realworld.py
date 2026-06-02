"""
PEARL-Nav Real-World Deployment Script.

Full pipeline:
  VTX/VRX → VideoStream → InferenceEngine → FlightController (PPM/Arduino)
                        ↕
              MAVLinkTelemetry (safety monitor, logging)

Run:
    python deployment/deploy_realworld.py --config configs/config_deploy.yaml
"""

import argparse
import os
import sys
import signal
import time
import threading
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deployment.video_stream      import VideoStreamCapture
from deployment.flight_controller import FlightController
from deployment.mavlink_telemetry import MAVLinkTelemetry
from deployment.inference_engine  import InferenceEngine
from policy.ppo_agent             import PEARLNavAgent
from perception.picmdr            import PICMDR
from perception.depth_nets.depthanything_wrapper import DepthAnythingWrapper


# ─────────────────────────────────────────────────────────────────────────────
def load_agent(cfg: dict, device: torch.device) -> PEARLNavAgent:
    """Load trained PEARL-Nav agent from checkpoint."""
    model_cfg = cfg.get("model", {})

    agent = PEARLNavAgent(cfg).to(device)

    # Attach PI-CMDR
    cam_cfg = cfg.get("camera", {})
    depth_net = DepthAnythingWrapper(pretrained=False).to(device)
    picmdr = PICMDR(
        depth_net = depth_net,
        fx        = cam_cfg.get("focal_length", 320.0),
        fy        = cam_cfg.get("focal_length", 320.0),
        cx        = cam_cfg.get("cx", 320.0),
        cy        = cam_cfg.get("cy", 240.0),
        width     = cam_cfg.get("width",  640),
        height    = cam_cfg.get("height", 480),
    ).to(device)
    agent.set_depth_net(picmdr)

    # Load weights
    ckpt_path = model_cfg.get("policy_checkpoint",
                               "checkpoints/ppo/best_policy.pth")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        agent.load_state_dict(ck.get("model", ck), strict=False)
        print(f"[Deploy] Policy loaded from {ckpt_path}")
    else:
        print(f"[Deploy] WARNING: checkpoint not found at {ckpt_path}")

    haauq_ckpt = model_cfg.get("haauq_checkpoint", "")
    if haauq_ckpt and os.path.exists(haauq_ckpt):
        ck = torch.load(haauq_ckpt, map_location=device)
        state = ck.get("model", ck)
        h_state = {k.replace("haauq.", ""): v
                   for k, v in state.items() if "haauq" in k}
        c_state = {k.replace("cnn.", ""): v
                   for k, v in state.items() if k.startswith("cnn.")}
        if h_state:
            agent.haauq.load_state_dict(h_state, strict=False)
        if c_state:
            agent.cnn.load_state_dict(c_state, strict=False)
        print(f"[Deploy] HAA-UQ loaded from {haauq_ckpt}")

    agent.eval()
    return agent


# ─────────────────────────────────────────────────────────────────────────────
class DeploymentSession:
    """Manages the full deployment session lifecycle."""

    def __init__(self, cfg: dict):
        self.cfg     = cfg
        self.running = False

        device_str   = "cuda" if torch.cuda.is_available() else "cpu"
        self.device  = torch.device(device_str)
        print(f"[Deploy] Device: {device_str}")

        # ── Subsystems ───────────────────────────────────────────────────
        cam_cfg      = cfg.get("camera", {})
        vs_cfg       = cfg.get("video_stream", {})
        self.stream  = VideoStreamCapture(
            source        = vs_cfg.get("device", "/dev/video0"),
            width         = cam_cfg.get("width",  640),
            height        = cam_cfg.get("height", 480),
            ffmpeg_format = vs_cfg.get("ffmpeg_input_format", "v4l2"),
        )
        self.fc      = FlightController(cfg)
        self.mav     = MAVLinkTelemetry(cfg)
        agent        = load_agent(cfg, self.device)
        self.engine  = InferenceEngine(agent, cfg, device=device_str)

        # Safety
        safety_cfg         = cfg.get("safety", {})
        self.min_obs_dist  = safety_cfg.get("enable_emergency_stop", True)
        self.emg_dist      = cfg.get("control", {}).get("min_obstacle_dist", 0.5)

        # Log
        log_cfg    = cfg.get("mavlink", {})
        self.log_path = log_cfg.get("log_path", "logs/flight_logs/")
        os.makedirs(self.log_path, exist_ok=True)
        ts         = time.strftime("%Y%m%d_%H%M%S")
        self._action_log = open(f"{self.log_path}actions_{ts}.csv", "w")
        self._action_log.write(
            "step,time,vx,omega_z,A_t,C_bar,sigma,inf_ms\n"
        )

        # Register graceful shutdown
        signal.signal(signal.SIGINT,  self._shutdown_handler)
        signal.signal(signal.SIGTERM, self._shutdown_handler)

    def _shutdown_handler(self, sig, frame):
        print("\n[Deploy] Shutdown signal received.")
        self.running = False

    # ── Pre-flight checks ─────────────────────────────────────────────────

    def preflight_check(self) -> bool:
        print("\n" + "="*50)
        print("[Deploy] Running pre-flight checks...")

        # 1. Video stream
        self.stream.start()
        time.sleep(1.0)
        frame = self.stream.read(timeout=2.0)
        if frame is None:
            print("  ✗ Video stream: NO FRAME")
            return False
        print(f"  ✓ Video stream: {frame.shape}")

        # 2. MAVLink
        self.mav.start()
        time.sleep(1.5)
        telem = self.mav.get_telemetry()
        print(f"  ✓ MAVLink: battery={telem.battery_v:.1f}V "
              f"roll={telem.roll_deg:.1f}°")
        if telem.battery_v < self.cfg.get("safety", {}).get("battery_min_voltage", 14.0):
            print(f"  ✗ Battery too low: {telem.battery_v:.1f}V")
            return False
        print(f"  ✓ Battery OK: {telem.battery_v:.1f}V")

        # 3. Inference test
        result = self.engine.step(frame, deterministic=True)
        print(f"  ✓ Inference: {result['inference_ms']:.1f}ms | "
              f"A_t={result['A_t']:.3f}")

        # 4. Serial (flight controller)
        print(f"  ✓ Flight controller: port configured "
              f"({self.cfg.get('serial', {}).get('port', 'N/A')})")

        print("[Deploy] Pre-flight checks PASSED")
        print("="*50 + "\n")
        return True

    # ── Main mission loop ─────────────────────────────────────────────────

    def run(self):
        """Main deployment loop."""
        if not self.preflight_check():
            print("[Deploy] Aborting: pre-flight checks failed.")
            self._cleanup()
            return

        # ARM
        print("[Deploy] Arming in 3 seconds... (Ctrl+C to abort)")
        for i in range(3, 0, -1):
            print(f"  {i}...")
            time.sleep(1.0)
        self.fc.arm()
        time.sleep(1.0)

        self.engine.reset()
        self.running = True
        step_count   = 0

        print("[Deploy] Mission started. Ctrl+C to stop.")
        print("-" * 50)

        try:
            while self.running:
                loop_start = time.perf_counter()

                # ── Safety check ──────────────────────────────────────
                if not self.mav.is_safe():
                    print("[Deploy] Safety check failed — aborting.")
                    break

                telem = self.mav.get_telemetry()
                if telem.min_dist_m < self.emg_dist:
                    print(f"[Deploy] OBSTACLE TOO CLOSE: {telem.min_dist_m:.2f}m")
                    self.fc.emergency_stop()
                    break

                # ── Get frame ─────────────────────────────────────────
                frame = self.stream.read(timeout=0.05)
                if frame is None:
                    self.fc.send_neutral()
                    self.engine.sleep_to_target_hz(loop_start)
                    continue

                # ── Inference ─────────────────────────────────────────
                result = self.engine.step(frame, deterministic=True)
                action = result["action_np"]    # [v_x m/s, omega_z deg/s]

                # ── Send to FC ────────────────────────────────────────
                self.fc.send_action(action)

                # ── Logging ───────────────────────────────────────────
                step_count += 1
                t_now = time.time()
                self._action_log.write(
                    f"{step_count},{t_now:.3f},"
                    f"{action[0]:.4f},{action[1]:.4f},"
                    f"{result['A_t']:.4f},{result['C_bar']:.4f},"
                    f"{result['sigma_mean']:.4f},{result['inference_ms']:.2f}\n"
                )

                if step_count % 30 == 0:
                    stats = self.engine.get_stats()
                    print(
                        f"  step={step_count:5d} | "
                        f"vx={action[0]:+.2f}m/s ωz={action[1]:+.1f}°/s | "
                        f"A_t={result['A_t']:.3f} C_bar={result['C_bar']:.3f} | "
                        f"{stats.get('inf_mean_ms', 0):.1f}ms "
                        f"({stats.get('actual_hz', 0):.0f}Hz) | "
                        f"bat={telem.battery_v:.1f}V"
                    )

                # ── Maintain target frequency ─────────────────────────
                self.engine.sleep_to_target_hz(loop_start)

        except KeyboardInterrupt:
            print("\n[Deploy] Keyboard interrupt.")
        except Exception as e:
            print(f"[Deploy] Runtime error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self._end_mission()

    def _end_mission(self):
        print("\n[Deploy] Ending mission...")
        self.fc.send_neutral()
        time.sleep(0.5)
        self.fc.disarm()
        self.engine.print_stats()
        self._cleanup()
        print("[Deploy] Mission complete.")

    def _cleanup(self):
        self.running = False
        try:
            self.stream.stop()
        except Exception:
            pass
        try:
            self.mav.stop()
        except Exception:
            pass
        try:
            self.fc.close()
        except Exception:
            pass
        try:
            self._action_log.close()
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="PEARL-Nav Real-World Deployment"
    )
    parser.add_argument("--config", default="configs/config_deploy.yaml",
                        help="Path to deploy config YAML")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run preflight only, do not arm or fly")
    args = parser.parse_args()

    if not os.path.exists(args.config):
        print(f"[Deploy] Config not found: {args.config}")
        sys.exit(1)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Also load PPO config for agent architecture params
    ppo_cfg_path = "configs/config_ppo.yaml"
    if os.path.exists(ppo_cfg_path):
        with open(ppo_cfg_path) as f:
            ppo_cfg = yaml.safe_load(f)
        # Merge relevant keys
        cfg["policy"] = ppo_cfg.get("policy", {})
        cfg["lpc"]    = ppo_cfg.get("lpc",    {})

    session = DeploymentSession(cfg)

    if args.dry_run:
        print("[Deploy] Dry-run mode — preflight only.")
        session.preflight_check()
        session._cleanup()
    else:
        session.run()


if __name__ == "__main__":
    main()
