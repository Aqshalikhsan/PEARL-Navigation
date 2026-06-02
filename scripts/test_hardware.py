"""
Pre-Flight Hardware Check — verifies all hardware components before deployment.

Checks:
  1. Video stream (VTX/VRX)
  2. Serial connection (Arduino PPM)
  3. MAVLink telemetry (iNav FC)
  4. Model checkpoint loading
  5. Inference latency test

Run:
    python scripts/test_hardware.py --config configs/config_deploy.yaml
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def check_video_stream(cfg: dict) -> bool:
    from deployment.video_stream import VideoStreamCapture

    vs_cfg = cfg.get("video_stream", {})
    cam_cfg = cfg.get("camera", {})
    print("  [1] Video Stream...")
    stream = VideoStreamCapture(
        source=vs_cfg.get("device", "/dev/video0"),
        width=cam_cfg.get("width", 640),
        height=cam_cfg.get("height", 480),
    )
    stream.start()
    time.sleep(1.0)
    frame = stream.read(timeout=3.0)
    stream.stop()
    if frame is None:
        print("     ✗ FAIL — no frame received")
        return False
    print(f"     ✓ OK — frame shape {frame.shape}, dtype {frame.dtype}")
    return True


def check_serial(cfg: dict) -> bool:
    print("  [2] Serial / Flight Controller...")
    try:
        import serial

        s_cfg = cfg.get("serial", {})
        port = s_cfg.get("port", "/dev/ttyUSB0")
        baud = s_cfg.get("baudrate", 115200)
        ser = serial.Serial(port, baud, timeout=1.0)
        time.sleep(1.0)
        ser.write(b"<1500,1500,1200,1500,1800>\n")
        ser.flush()
        ser.close()
        print(f"     ✓ OK — {port} @ {baud} baud")
        return True
    except Exception as e:
        print(f"     ✗ FAIL — {e} (mock mode will be used)")
        return False  # non-fatal: mock mode


def check_mavlink(cfg: dict) -> bool:
    print("  [3] MAVLink Telemetry...")
    from deployment.mavlink_telemetry import MAVLinkTelemetry

    mav = MAVLinkTelemetry(cfg)
    mav.start()
    time.sleep(2.5)
    telem = mav.get_telemetry()
    mav.stop()

    bat_ok = telem.battery_v > cfg.get(
        "safety", {}).get("battery_min_voltage", 14.0)
    print(
        f"     Battery  : {telem.battery_v:.1f}V {'✓' if bat_ok else '✗ LOW'}")
    print(f"     Roll     : {telem.roll_deg:.1f}°")
    print(f"     Armed    : {telem.armed}")
    if not bat_ok:
        print("     ✗ FAIL — battery too low")
        return False
    print("     ✓ OK")
    return True


def check_model(cfg: dict) -> bool:
    print("  [4] Model Checkpoint...")
    model_cfg = cfg.get("model", {})
    ckpt = model_cfg.get("policy_checkpoint",
                         "checkpoints/ppo/best_policy.pth")
    if not os.path.exists(ckpt):
        print(f"     ✗ FAIL — checkpoint not found: {ckpt}")
        return False
    ck = torch.load(ckpt, map_location="cpu")
    keys = len(ck.get("model", ck))
    print(f"     ✓ OK — {ckpt} ({keys} parameter tensors)")
    return True


def check_inference(cfg: dict) -> bool:
    print("  [5] Inference Latency...")
    from deployment.deploy_realworld import load_agent
    from deployment.inference_engine import InferenceEngine

    # Merge PPO config
    ppo_cfg_path = "configs/config_ppo.yaml"
    if os.path.exists(ppo_cfg_path):
        with open(ppo_cfg_path) as f:
            ppo_cfg = yaml.safe_load(f)
        cfg["policy"] = ppo_cfg.get("policy", {})
        cfg["lpc"] = ppo_cfg.get("lpc", {})

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        agent = load_agent(cfg, torch.device(device))
        engine = InferenceEngine(agent, cfg, device=device)

        dummy_frame = np.random.randint(
            0,
            255,
            (
                cfg.get("camera", {}).get("height", 480),
                cfg.get("camera", {}).get("width", 640),
                3,
            ),
            dtype=np.uint8,
        )
        # Warmup
        for _ in range(3):
            engine.step(dummy_frame)
        engine.reset()

        # Benchmark
        latencies = []
        for _ in range(10):
            r = engine.step(dummy_frame)
            latencies.append(r["inference_ms"])

        mean_ms = np.mean(latencies)
        hz = 1000.0 / mean_ms
        target = cfg.get("control", {}).get("inference_hz", 30)
        ok = hz >= target * 0.8  # within 80% of target

        print(
            f"     Mean: {mean_ms:.1f}ms | {hz:.1f}Hz "
            f"(target={target}Hz) {'✓' if ok else '⚠ slow'}"
        )
        return ok
    except Exception as e:
        print(f"     ✗ FAIL — {e}")
        return False


def run_checks(cfg_path: str):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    print("\n" + "=" * 55)
    print(" PEARL-Nav Pre-Flight Hardware Check")
    print("=" * 55)

    results = {}
    results["video"] = check_video_stream(cfg)
    results["serial"] = check_serial(cfg)  # non-fatal
    results["mavlink"] = check_mavlink(cfg)
    results["model"] = check_model(cfg)
    results["inference"] = check_inference(cfg)

    print("\n" + "-" * 55)
    print(" Summary:")
    all_pass = True
    for name, passed in results.items():
        symbol = "✓ PASS" if passed else "✗ FAIL"
        print(f"   {name:<12}: {symbol}")
        if not passed and name not in ("serial",):  # serial is non-fatal
            all_pass = False

    print("-" * 55)
    if all_pass:
        print(" ✓ All checks passed — READY TO FLY")
    else:
        print(" ✗ Some checks FAILED — do not arm")
    print("=" * 55 + "\n")
    return all_pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config_deploy.yaml")
    args = parser.parse_args()
    ok = run_checks(args.config)
    sys.exit(0 if ok else 1)
