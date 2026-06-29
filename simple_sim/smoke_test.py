"""
Smoke test for the lightweight SimpleNavEnv (no AirSim / Unreal required).

Exercises the sim end-to-end on CPU:
  1. Greedy controller in an obstacle-free setting -> drone reaches the goal
     (validates kinematics, reward sign, success detection).
  2. Greedy controller in the full repetitive obstacle field -> reports
     success / collision statistics.
  3. Full perception -> belief -> policy forward pass on rendered frames
     (validates that synthetic observations flow through the network stack).

Run:
    python simple_sim/smoke_test.py
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from simple_sim.env import SimpleNavEnv


def greedy_action(env) -> np.ndarray:
    """Proportional controller steering toward the goal."""
    to_goal = env.goal_pos - env._pos
    desired = math.atan2(to_goal[1], to_goal[0])
    err = (desired - env._theta + math.pi) % (2 * math.pi) - math.pi
    omega = float(np.clip(2.0 * err, -env.max_yaw, env.max_yaw))
    v = env.max_speed * (1.0 if abs(err) < 0.6 else 0.3)
    return np.array([v, omega], dtype=np.float32)


def run_episode(env) -> dict:
    obs, _ = env.reset(seed=0)
    done = False
    total_r = 0.0
    while not done:
        obs, r, done, trunc, info = env.step(greedy_action(env))
        total_r += r
    return {"reward": total_r, **info}


def part1_obstacle_free():
    print("=" * 60)
    print("[1] Greedy controller, obstacle-free -> should reach goal")
    env = SimpleNavEnv({"ppo": {"max_steps_per_episode": 400}})
    env._obstacles = np.zeros((0, 2), dtype=np.float32)  # clear the field
    out = run_episode(env)
    print(
        f"    success={out['success']}  steps={out['step']}  "
        f"d_goal={out['d_goal']:.2f}m  reward={out['reward']:.1f}"
    )


def part2_full_field(n=5):
    print("=" * 60)
    print(f"[2] Greedy controller, full obstacle field -> {n} episodes")
    env = SimpleNavEnv({"ppo": {"max_steps_per_episode": 400}})
    env.set_difficulty(0.3)
    succ, coll = [], []
    for ep in range(n):
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            obs, r, done, trunc, info = env.step(greedy_action(env))
        succ.append(info["success"])
        coll.append(info["collision"])
    print(
        f"    success_rate={100*np.mean(succ):.0f}%  "
        f"collision_rate={100*np.mean(coll):.0f}%"
    )


def part3_pipeline():
    print("=" * 60)
    print("[3] Perception -> belief -> policy forward on rendered frames")
    from perception.cnn_encoder import CNNEncoder
    from perception.haauq import HAAUQ
    from perception.lstm_belief import LSTMBelief
    from perception.picmdr import PICMDR
    from policy.actor import Actor
    from policy.critic import Critic

    class _DepthNet(torch.nn.Module):
        def forward(self, x):
            b, _, h, w = x.shape
            return torch.ones(b, 1, h, w)

    cfg = {"configs": {"camera": {"width": 64, "height": 48}}}
    env = SimpleNavEnv(cfg)

    cnn = CNNEncoder("resnet18", pretrained=False, embed_dim=256, num_scales=3).eval()
    haauq = HAAUQ(embed_dim=256, num_heads=8, num_layers=2, num_scales=3).eval()
    lstm = LSTMBelief(embed_dim=256, depth_dim=64, latent_dim=256, lstm_hidden=256).eval()
    picmdr = PICMDR(depth_net=_DepthNet(), width=64, height=48).eval()
    actor, critic = Actor(256).eval(), Critic(256).eval()

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    obs, _ = env.reset(seed=0)
    hidden = None
    with torch.no_grad():
        for t in range(4):
            x = torch.from_numpy(obs).permute(2, 0, 1).float() / 255.0
            x = ((x - mean) / std).unsqueeze(0)
            feats = cnn(x)
            Z_t, sigma_t, _ = haauq(feats)
            _, _, C_bar, _, d_t, _ = picmdr(x)
            s_t, hidden, delta_h = lstm(Z_t, d_t, sigma_t, hidden)
            action, _, _ = actor.get_action(s_t, deterministic=True)
            value = critic(s_t)
            obs, r, done, trunc, info = env.step(action.squeeze(0).numpy())
            print(
                f"    t={t}  s_t={tuple(s_t.shape)}  "
                f"action=[{action[0,0]:+.2f},{action[0,1]:+.2f}]  "
                f"V={value.item():+.2f}  delta_h={delta_h.item():.3f}  "
                f"finite={bool(torch.isfinite(s_t).all())}"
            )
    print("    pipeline OK")


if __name__ == "__main__":
    part1_obstacle_free()
    part2_full_field()
    part3_pipeline()
    print("=" * 60)
    print("Smoke test complete.")
