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

import torch
import numpy as np
import yaml
from tqdm import tqdm

from policy.ppo_agent    import PEARLNavAgent
from perception.picmdr   import PICMDR
from perception.depth_nets.depthanything_wrapper import DepthAnythingWrapper
from envs.airsim_env     import AirSimEnv


def preprocess_obs(obs, device):
    t    = torch.from_numpy(obs).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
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
    env    = AirSimEnv(cfg)
    agent  = PEARLNavAgent(cfg).to(device)

    depth_net = DepthAnythingWrapper(pretrained=False).to(device)
    picmdr = PICMDR(depth_net=depth_net).to(device)
    agent.set_depth_net(picmdr)

    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        agent.load_state_dict(ck.get("model", ck), strict=False)
        print(f"[eval_navigation] Loaded: {ckpt_path}")

    agent.eval()
    results = {"success": [], "collision": [], "deviation": [],
               "steps": [], "reward": []}

    for ep in tqdm(range(n_episodes), desc="Evaluating"):
        obs, _   = env.reset()
        hidden   = None
        prev_act = torch.zeros(1, 2, device=device)
        ep_reward = 0.0
        trajectory = []
        done = False

        while not done:
            obs_t = preprocess_obs(obs, device)
            with torch.no_grad():
                action, _, _, hidden, _ = agent.act(
                    obs_t, action_prev=prev_act,
                    hidden=hidden, deterministic=True
                )
            action_np = action.squeeze(0).cpu().numpy()
            obs, reward, done, truncated, info = env.step(action_np)
            ep_reward += reward
            trajectory.append(info.get("d_goal", 0.0))
            prev_act = action.detach()
            done = done or truncated

        results["success"].append(float(info.get("success",   False)))
        results["collision"].append(float(info.get("collision",False)))
        results["steps"].append(info.get("step", 0))
        results["reward"].append(ep_reward)

        # Trajectory deviation: std of distance-to-goal (proxy for smoothness)
        if len(trajectory) > 1:
            results["deviation"].append(float(np.std(np.diff(trajectory))))
        else:
            results["deviation"].append(0.0)

    sr   = np.mean(results["success"])  * 100
    cr   = np.mean(results["collision"])* 100
    dev  = np.mean(results["deviation"])
    steps= np.mean(results["steps"])
    rew  = np.mean(results["reward"])

    print(f"\n{'='*55}")
    print(f"Navigation Evaluation | {n_episodes} episodes")
    print(f"  Checkpoint   : {ckpt_path}")
    print(f"{'='*55}")
    print(f"  Success Rate      : {sr:.1f}%")
    print(f"  Collision Rate    : {cr:.1f}%")
    print(f"  Traj Deviation    : {dev:.4f}")
    print(f"  Avg Steps         : {steps:.1f}")
    print(f"  Avg Episode Reward: {rew:.1f}")
    print(f"{'='*55}\n")

    env.close()
    return {"success_rate": sr, "collision_rate": cr, "deviation": dev}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",     default="configs/config_ppo.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/ppo/best_policy.pth")
    parser.add_argument("--episodes",   type=int, default=100)
    args = parser.parse_args()
    evaluate(args.config, args.checkpoint, args.episodes)
