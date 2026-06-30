"""
Training timelapse for the SimpleNavEnv sandbox.

Loads the per-checkpoint policies saved during PPO training
(simple_sim/results/ppo/policy_epN.pth), runs one episode with each, records the
trajectory, and renders a pseudo-3D frame per checkpoint annotated with the
episode and success rate. Frames are stitched into an MP4 (and a montage PNG) so
you can watch how the actor's route evolves over training — from early wandering
to driving down the corridor.

Run:
    python simple_sim/timelapse.py                 # all checkpoints
    python simple_sim/timelapse.py --from 230 --to 400
"""

import argparse
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import torch
import yaml

from simple_sim.env import SimpleNavEnv
from simple_sim.visualize import MAP, _bounds, _Policy, _topdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PPO_DIR = os.path.join(ROOT, "simple_sim", "results", "ppo")
RESULTS = os.path.join(ROOT, "simple_sim", "results")


def _episode_num(path):
    m = re.search(r"policy_ep(\d+)\.pth", os.path.basename(path))
    return int(m.group(1)) if m else -1


def _ckpt_sr(path):
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        return float(ck.get("sr", float("nan")))
    except Exception:
        return float("nan")


def run(args):
    cfgp = os.path.join(ROOT, "simple_sim", "configs", "sim_env_train.yaml")
    with open(cfgp) as f:
        sim_cfg = yaml.safe_load(f)
    sim_cfg.setdefault("environment", {})["mission_type"] = args.mission
    cfg = {"configs": sim_cfg, "ppo": {"max_steps_per_episode": args.steps}}

    ckpts = sorted(glob.glob(os.path.join(PPO_DIR, "policy_ep*.pth")), key=_episode_num)
    ckpts = [c for c in ckpts if args.start <= _episode_num(c) <= args.end]
    if not ckpts:
        print(f"[timelapse] no checkpoints in [{args.start},{args.end}] under {PPO_DIR}")
        return
    print(f"[timelapse] {len(ckpts)} checkpoints: ep"
          f"{_episode_num(ckpts[0])}..{_episode_num(ckpts[-1])}")

    out_mp4 = os.path.join(RESULTS, "training_timelapse.mp4")
    vw = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (MAP, MAP))
    frames = []

    device = torch.device("cpu")
    for c in ckpts:
        ep = _episode_num(c)
        sr = _ckpt_sr(c)
        env = SimpleNavEnv(cfg)
        env.set_difficulty(args.kappa)
        obs, _ = env.reset(seed=args.seed)
        lo, span = _bounds(env)
        pol = _Policy(env, c, device, deterministic=not args.stochastic, seed=args.seed)
        trail = [env._pos.copy()]
        done = False
        info = {"step": 0, "d_goal": float(np.linalg.norm(env._pos - env.goal_pos))}
        while not done:
            a = pol(env, obs)
            obs, r, done, trunc, info = env.step(a)
            trail.append(env._pos.copy())
        outcome = ("SUCCESS" if info.get("success") else
                   "COLLISION" if info.get("collision") else "TIMEOUT")
        frame = _topdown(env, trail, lo, span, info)
        # banner: episode + training SR + this rollout's outcome
        cv2.rectangle(frame, (0, 0), (MAP, 30), (20, 20, 20), -1)
        cv2.putText(frame, f"episode {ep:4d}   trainSR={sr:4.0f}%   [{outcome}]",
                    (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 2)
        for _ in range(args.hold):
            vw.write(frame)
        frames.append(frame)
        print(f"  ep{ep:4d}  SR={sr:4.0f}%  {outcome}  d_goal={info['d_goal']:.1f}")

    vw.release()

    # montage of up to 8 evenly-spaced checkpoints
    n = min(8, len(frames))
    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    sel = [cv2.resize(frames[i], (MAP // 2, MAP // 2)) for i in idx]
    rows = [np.hstack(sel[i:i + 4]) for i in range(0, len(sel), 4)]
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=255)
            for r in rows]
    montage = np.vstack(rows)
    out_png = os.path.join(RESULTS, "training_timelapse_montage.png")
    cv2.imwrite(out_png, montage)

    print(f"[timelapse] video   : {out_mp4}")
    print(f"[timelapse] montage : {out_png}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--from", dest="start", type=int, default=0)
    p.add_argument("--to", dest="end", type=int, default=10_000)
    p.add_argument("--mission", default="basic_pollination")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--kappa", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--fps", type=int, default=4)
    p.add_argument("--hold", type=int, default=4, help="video frames held per checkpoint")
    p.add_argument("--stochastic", action="store_true")
    args = p.parse_args()
    run(args)
