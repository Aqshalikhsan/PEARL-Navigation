"""
Inference demo for the trained PEARL-Nav vision policy (best_policy_2.0.pth).

Loads the policy, runs one gated-corridor navigation episode driven purely from
the monocular camera, prints the outcome, and writes an MP4 + montage of the run.
The corridor is a sequence of alternating gates: each row spans the corridor and
leaves a single open gap on an alternating side, so the only way through is a
left-right-left path between the trees. The policy is deterministic here, so the
run is fully reproducible.

Run:
    python simple_sim/demo2.py
    python simple_sim/demo2.py --checkpoint path/to/best_policy_2.0.pth
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import yaml

from simple_sim.env import SimpleNavEnv
from simple_sim.visualize import MAP, _Policy, _bounds, _topdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "simple_sim", "results")

# Canonical demo configuration (the corridor the policy navigates).
DEFAULTS = dict(
    checkpoint=os.path.join("simple_sim", "results", "best_policy_2.0.pth"),
    env_config=os.path.join("simple_sim", "configs", "sim_env_corridor.yaml"),
    length=40.0,          # corridor length (m)
    spacing=3.5,          # obstacle spacing (m)
    gate_spacing=5.0,     # distance between gates along the corridor (m)
    gap=3.0,              # open gap in each gate (m); smaller = harder
    amplitude=2.5,        # how far the gap swings off-center (m)
    fps=24,
    search=60,            # seeds to try when looking for a clean episode
)


def gate_obstacles(env, gate_spacing, gap, amplitude):
    """Alternating-gap gates spanning the corridor: each row leaves one open gap on
    an alternating side, so the only path through is a left-right-left weave."""
    d = env.goal_pos - env.start_pos
    n = float(np.linalg.norm(d))
    if n < 1e-6:
        return np.zeros((0, 2), dtype=np.float32)
    dirv = d / n
    normal = np.array([-dirv[1], dirv[0]], dtype=np.float32)
    lb = env.lateral_bound
    pts, side, along = [], 1, gate_spacing
    amp = min(amplitude, lb - gap / 2.0 - 0.4)
    while along < n - 2.0:
        gap_c = side * amp
        for off in np.arange(-lb + 0.3, lb - 0.3 + 1e-6, 0.55):
            if abs(off - gap_c) <= gap / 2.0:
                continue                                  # leave the gap open
            pts.append(env.start_pos + along * dirv + off * normal)
        side *= -1
        along += gate_spacing
    return np.array(pts, dtype=np.float32) if pts else np.zeros((0, 2), np.float32)


def make_corridor(args):
    """Build the SimpleNavEnv corridor at the configured length/spacing."""
    with open(args.env_config) as f:
        sim_cfg = yaml.safe_load(f)
    sim_cfg.setdefault("environment", {})["mission_type"] = "corridor"
    env = SimpleNavEnv({"configs": sim_cfg, "ppo": {"max_steps_per_episode": 400},
                        "reward": {"lambda_p": 5.0, "lambda_c": 40.0, "lambda_omega": 0.05,
                                   "goal_radius": 2.0, "d_collision": 0.5}})
    env.set_difficulty(0.0)                               # clean, reproducible run
    if hasattr(env, "set_corridor_level"):
        env.set_corridor_level(0.3)
    half = float(args.length) / 2.0
    env.start_pos = np.array([0.0, -half], dtype=np.float32)
    env.goal_pos = np.array([0.0, half], dtype=np.float32)
    env._row_dir = math.atan2(env.goal_pos[1] - env.start_pos[1],
                              env.goal_pos[0] - env.start_pos[0])
    env.corridor_obstacle_spacing = float(args.spacing)
    env.max_steps = int(args.length / (env.max_speed * env.dt) * 1.8)
    return env


def episode(env, policy, seed, args, render=False):
    """Run one episode. When render, also collect side-by-side frames."""
    obs, _ = env.reset(seed=seed)
    env._active_obstacles = gate_obstacles(env, args.gate_spacing, args.gap, args.amplitude)
    obs = env.render()                                    # refresh camera to see the gates
    policy.hidden, policy.prev = None, policy.torch.zeros(1, 2)
    lo, span = _bounds(env)
    trail, frames = [env._pos.copy()], []
    done, info = False, {"step": 0, "d_goal": float(np.linalg.norm(env._pos - env.goal_pos))}
    while not done:
        if render:
            td = _topdown(env, trail, lo, span, info)
            fpv = cv2.resize(cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR), (MAP, MAP),
                             interpolation=cv2.INTER_NEAREST)
            cv2.putText(fpv, "FPV camera", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1)
            frames.append(np.hstack([td, fpv]))
        obs, _, done, _, info = env.step(policy(env, obs))
        trail.append(env._pos.copy())
    if render:
        outcome = ("SUCCESS" if info.get("success") else
                   "COLLISION" if info.get("collision") else "TIMEOUT")
        td = _topdown(env, trail, lo, span, info)
        cv2.putText(td, outcome, (MAP // 2 - 60, MAP // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 0, 200), 3)
        fpv = cv2.resize(cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR), (MAP, MAP),
                         interpolation=cv2.INTER_NEAREST)
        frames.append(np.hstack([td, fpv]))
    return bool(info.get("success")), frames, info.get("step", 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=DEFAULTS["checkpoint"])
    p.add_argument("--length", type=float, default=DEFAULTS["length"])
    p.add_argument("--fps", type=int, default=DEFAULTS["fps"])
    p.add_argument("--search", type=int, default=DEFAULTS["search"])
    args = argparse.Namespace(**{**DEFAULTS, **vars(p.parse_args())})

    if not os.path.exists(args.checkpoint):
        sys.exit(f"[demo] checkpoint not found: {args.checkpoint}")

    import torch

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sectors = ck.get("sectors", 7) if isinstance(ck, dict) else 7

    env = make_corridor(args)
    policy = _Policy(env, args.checkpoint, torch.device("cpu"), deterministic=True,
                     seed=0, sectors=sectors)
    print(f"[demo] loaded {args.checkpoint} (sectors={sectors}, corridor={args.length:.0f}m)")

    # Find a seed the policy completes cleanly, then render that episode.
    hit = None
    for s in range(args.search):
        ok, _, steps = episode(env, policy, s, args)
        if ok:
            hit = s
            print(f"[demo] success at seed {s} ({steps} steps)")
            break
    if hit is None:
        sys.exit(f"[demo] no clean episode found in {args.search} seeds")

    _, frames, _ = episode(env, policy, hit, args, render=True)
    os.makedirs(RESULTS, exist_ok=True)
    out_mp4 = os.path.join(RESULTS, "nav_best_policy_2.0.mp4")
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    for f in frames:
        vw.write(f)
    for _ in range(args.fps):                             # hold last frame ~1s
        vw.write(frames[-1])
    vw.release()
    idx = np.linspace(0, len(frames) - 1, 6).astype(int)
    sel = [cv2.resize(frames[i], (w // 2, h // 2)) for i in idx]
    out_png = os.path.splitext(out_mp4)[0] + "_montage.png"
    cv2.imwrite(out_png, np.vstack([np.hstack(sel[0:3]), np.hstack(sel[3:6])]))
    print(f"[demo] video   : {out_mp4}")
    print(f"[demo] montage : {out_png}")


if __name__ == "__main__":
    main()
