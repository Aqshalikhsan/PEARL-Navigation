"""
Evaluate navigation policy: Success Rate, Collision Rate, Trajectory Deviation.
Run:
    python evaluation/eval_navigation.py --config configs/config_ppo.yaml \
                                          --checkpoint checkpoints/ppo/best_policy.pth \
                                          --episodes 100
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import yaml
from tqdm import tqdm

from envs.airsim_env import AirSimEnv
from perception.depth_nets.depthanything_wrapper import DepthAnythingWrapper
from perception.picmdr import PICMDR
from policy.ppo_agent import PEARLNavAgent


def _path_errors(trajectory, start, goal) -> np.ndarray:
    """
    Perpendicular distance, in metres, of each flown position from the reference
    path. The reference is the straight segment from start to goal, which is the
    shortest admissible route for the free-navigation mission.

    Returns an empty array when the trajectory or the endpoints are unavailable,
    or when start and goal coincide.
    """
    if not trajectory or start is None or goal is None:
        return np.empty(0)

    pts = np.asarray(trajectory, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return np.empty(0)

    p0 = np.asarray(start, dtype=np.float64)[:2]
    p1 = np.asarray(goal, dtype=np.float64)[:2]
    axis = p1 - p0
    length = np.linalg.norm(axis)
    if length < 1e-6:
        return np.empty(0)

    unit = axis / length
    rel = pts[:, :2] - p0
    along = rel @ unit                      # projection onto the path
    perp = rel - np.outer(along, unit)      # component across the path
    return np.linalg.norm(perp, axis=1)


def preprocess_obs(obs, device):
    t = torch.from_numpy(obs).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return ((t - mean) / std).unsqueeze(0).to(device)


def evaluate(cfg_path: str, ckpt_path: str, n_episodes: int = 100):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    airsim_cfg_path = "configs/config_airsim.yaml"
    if os.path.exists(airsim_cfg_path):
        with open(airsim_cfg_path) as f:
            cfg["configs"] = yaml.safe_load(f)
    else:
        cfg["configs"] = {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = AirSimEnv(cfg)
    agent = PEARLNavAgent(cfg).to(device)

    depth_net = DepthAnythingWrapper(pretrained=False).to(device)
    picmdr = PICMDR(depth_net=depth_net).to(device)
    agent.set_depth_net(picmdr)

    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        agent.load_state_dict(ck.get("model", ck), strict=False)
        print(f"[eval_navigation] Loaded: {ckpt_path}")

    agent.eval()
    results = {
        "success": [],
        "collision": [],
        "deviation": [],
        "rmse": [],
        "steps": [],
        "reward": [],
    }

    for ep in tqdm(range(n_episodes), desc="Evaluating"):
        obs, _ = env.reset()
        hidden = None
        prev_act = torch.zeros(1, 2, device=device)
        ep_reward = 0.0
        trajectory = []
        done = False

        while not done:
            obs_t = preprocess_obs(obs, device)
            with torch.no_grad():
                action, _, _, hidden, _ = agent.act(
                    obs_t, action_prev=prev_act, hidden=hidden, deterministic=True
                )
            action_np = action.squeeze(0).cpu().numpy()
            obs, reward, done, truncated, info = env.step(action_np)
            ep_reward += reward
            if "pos" in info:
                trajectory.append(np.asarray(info["pos"], dtype=np.float64))
            prev_act = action.detach()
            done = done or truncated

        results["success"].append(float(info.get("success", False)))
        results["collision"].append(float(info.get("collision", False)))
        results["steps"].append(info.get("step", 0))
        results["reward"].append(ep_reward)

        # Trajectory error against the reference path. The reference is the
        # straight segment from start to goal; the per-step error is the
        # perpendicular distance of the flown position from that segment, in
        # metres. Trajectory Deviation is its mean, RMSE its root-mean-square.
        errs = _path_errors(
            trajectory,
            info.get("start"),
            info.get("goal"),
        )
        if errs.size:
            results["deviation"].append(float(np.mean(errs)))
            results["rmse"].append(float(np.sqrt(np.mean(errs**2))))
        else:
            results["deviation"].append(0.0)
            results["rmse"].append(0.0)

    sr = np.mean(results["success"]) * 100
    cr = np.mean(results["collision"]) * 100
    dev = np.mean(results["deviation"])
    rmse = np.mean(results["rmse"])
    steps = np.mean(results["steps"])
    rew = np.mean(results["reward"])

    print(f"\n{'='*55}")
    print(f"Navigation Evaluation | {n_episodes} episodes")
    print(f"  Checkpoint   : {ckpt_path}")
    print(f"{'='*55}")
    print(f"  Success Rate      : {sr:.1f}%")
    print(f"  Collision Rate    : {cr:.1f}%")
    print(f"  Traj Deviation    : {dev:.3f} m")
    print(f"  Traj RMSE         : {rmse:.3f} m")
    print(f"  Avg Steps         : {steps:.1f}")
    print(f"  Avg Episode Reward: {rew:.1f}")
    print(f"{'='*55}\n")

    env.close()
    return {
        "success_rate": sr,
        "collision_rate": cr,
        "deviation": dev,
        "rmse": rmse,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config_ppo.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/ppo/best_policy.pth")
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    evaluate(args.config, args.checkpoint, args.episodes)
