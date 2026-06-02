"""
AirSim Data Collection — captures (rgb_t, rgb_t+1, depth_gt, action) tuples
for self-supervised PI-CMDR training.

Run:
    python scripts/collect_data.py --config configs/config_airsim.yaml \
                                   --output data/simulation/ \
                                   --frames 5000
"""

import argparse
import math
import os
import random
import sys
import time

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def collect(cfg_path: str, output_dir: str, n_frames: int):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    conn = cfg.get("connection", {})
    cam = cfg.get("camera", {})
    drone = cfg.get("drone", {})
    W = cam.get("width", 640)
    H = cam.get("height", 480)
    vehicle = conn.get("vehicle_name", "PearNav_Drone")

    # Output dirs
    for sub in ["rgb_t", "rgb_t1", "depth_gt"]:
        os.makedirs(os.path.join(output_dir, sub), exist_ok=True)

    try:
        import airsim
    except ImportError:
        print("[collect_data] airsim not installed — generating mock data.")
        _generate_mock_data(output_dir, n_frames, H, W)
        return

    client = airsim.MultirotorClient(
        ip=conn.get("host", "127.0.0.1"), port=conn.get("port", 41451)
    )
    client.confirmConnection()
    client.enableApiControl(True, vehicle)
    client.armDisarm(True, vehicle)
    client.takeoffAsync(vehicle_name=vehicle).join()

    # Move to hover altitude
    hover_alt = drone.get("hover_altitude", -2.5)
    client.moveToZAsync(hover_alt, 1.0, vehicle_name=vehicle).join()
    time.sleep(0.5)

    actions = []
    max_speed = drone.get("max_forward_speed", 2.5)
    max_yaw_deg = 120.0

    print(f"[collect_data] Collecting {n_frames} frame pairs...")
    for i in range(n_frames):
        # Random action for diverse coverage
        v_x = random.uniform(-max_speed * 0.5, max_speed * 0.8)
        omega_z = random.uniform(-max_yaw_deg * 0.5, max_yaw_deg * 0.5)
        action = np.array([v_x, math.radians(omega_z)], dtype=np.float32)

        # Capture frame t
        responses_t = client.simGetImages(
            [
                airsim.ImageRequest(
                    "front_center", airsim.ImageType.Scene, False, False
                ),
                airsim.ImageRequest(
                    "front_center", airsim.ImageType.DepthPerspective, True, False
                ),
            ],
            vehicle_name=vehicle,
        )

        # Execute action
        client.moveByVelocityAsync(
            v_x,
            0,
            0,
            duration=0.1,
            yaw_mode=airsim.YawMode(is_rate=True, yaw_or_rate=omega_z),
            vehicle_name=vehicle,
        ).join()

        # Capture frame t+1
        responses_t1 = client.simGetImages(
            [
                airsim.ImageRequest(
                    "front_center", airsim.ImageType.Scene, False, False
                ),
            ],
            vehicle_name=vehicle,
        )

        # Save rgb_t
        if len(responses_t[0].image_data_uint8) > 0:
            rgb_t = np.frombuffer(
                responses_t[0].image_data_uint8, dtype=np.uint8
            ).reshape(H, W, 3)
            cv2.imwrite(
                os.path.join(output_dir, "rgb_t", f"{i:06d}.png"),
                cv2.cvtColor(rgb_t, cv2.COLOR_RGB2BGR),
            )

        # Save depth_gt
        if len(responses_t[1].image_data_float) > 0:
            depth = airsim.list_to_2d_float_array(
                responses_t[1].image_data_float, W, H
            ).astype(np.float32)
            np.save(os.path.join(
                output_dir, "depth_gt", f"{i:06d}.npy"), depth)

        # Save rgb_t1
        if len(responses_t1[0].image_data_uint8) > 0:
            rgb_t1 = np.frombuffer(
                responses_t1[0].image_data_uint8, dtype=np.uint8
            ).reshape(H, W, 3)
            cv2.imwrite(
                os.path.join(output_dir, "rgb_t1", f"{i:06d}.png"),
                cv2.cvtColor(rgb_t1, cv2.COLOR_RGB2BGR),
            )

        actions.append(action)

        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{n_frames} frames collected")

        # Reset if drone drifts out of bounds
        if (i + 1) % 500 == 0:
            x, y, z = (
                cfg.get("environment", {})
                .get("spawn_positions", {})
                .get("free_navigation", {})
                .get("start", [0, 0, -2.5])
            )
            pose = airsim.Pose(airsim.Vector3r(x, y, z),
                               airsim.Quaternionr(0, 0, 0, 1))
            client.simSetVehiclePose(
                pose, ignore_collision=True, vehicle_name=vehicle)
            time.sleep(0.2)

    # Save actions
    np.save(os.path.join(output_dir, "actions.npy"), np.stack(actions))
    print(f"[collect_data] Done. Saved {n_frames} pairs to {output_dir}")

    client.armDisarm(False, vehicle)
    client.enableApiControl(False, vehicle)


def _generate_mock_data(output_dir: str, n: int, H: int, W: int):
    """Generate random mock data when AirSim is unavailable."""
    print(f"[collect_data] Generating {n} mock frame pairs...")
    actions = []
    for i in range(n):
        rgb = np.random.randint(0, 255, (H, W, 3), dtype=np.uint8)
        cv2.imwrite(os.path.join(output_dir, "rgb_t", f"{i:06d}.png"), rgb)
        cv2.imwrite(os.path.join(output_dir, "rgb_t1", f"{i:06d}.png"), rgb)
        depth = np.random.uniform(0.5, 20.0, (H, W)).astype(np.float32)
        np.save(os.path.join(output_dir, "depth_gt", f"{i:06d}.npy"), depth)
        actions.append(
            np.array(
                [np.random.uniform(-1.0, 2.0), np.random.uniform(-0.5, 0.5)],
                dtype=np.float32,
            )
        )
    np.save(os.path.join(output_dir, "actions.npy"), np.stack(actions))
    print("[collect_data] Mock data generated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config_airsim.yaml")
    parser.add_argument("--output", default="data/simulation/")
    parser.add_argument("--frames", type=int, default=5000)
    args = parser.parse_args()
    collect(args.config, args.output, args.frames)
