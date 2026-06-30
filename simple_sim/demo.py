"""
One-command inference demo for the journal.

Loads a trained PEARL-Nav policy (best.pth), runs ONE corridor navigation
episode with a fixed seed, prints the per-episode outcome, and writes an MP4 +
montage so the run can be shown as a representative successful navigation
episode. Because the seed is fixed, anyone who runs this reproduces the exact
same trajectory.

NOTE (reporting honesty): this is a *qualitative* demonstration of a single
episode. The quantitative success rate must be reported separately over many
random episodes (see eval below) — do not quote a single seed as the SR.

Run:
    python simple_sim/demo.py                 # default: best 16 m slalom example
    python simple_sim/demo.py --seed 5        # a different reproducible episode
    python simple_sim/demo.py --eval 50       # honest SR over 50 random episodes
"""

import argparse
import os
import sys
from argparse import Namespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Canonical demo configuration (the env + policy used in the paper figure).
DEFAULTS = dict(
    checkpoint="simple_sim/results/ppo/best_policy_curr16.pth",
    env_config="simple_sim/configs/sim_env_corridor.yaml",
    mission="corridor",
    corridor_level=0.2,   # 16 m / 2 central obstacles
    sectors=3,            # must match the checkpoint
    sector_norm=8.0,
    controller="policy",
    map="topdown",
    stochastic=True,      # the policy was trained stochastic; seed makes it reproducible
    steps=220,
    kappa=0.3,
    fps=15,
    seed=2,               # a reproducible SUCCESS episode (illustration only)
)


def evaluate(checkpoint, n, env_config, corridor_level, sectors, sector_norm,
             stochastic, steps, kappa):
    """Honest success rate over n random-seed episodes (no cherry-picking)."""
    import numpy as np
    import torch

    from simple_sim.env import SimpleNavEnv
    from simple_sim.visualize import _Policy

    import yaml
    with open(env_config) as f:
        sim_cfg = yaml.safe_load(f)
    sim_cfg.setdefault("environment", {})["mission_type"] = "corridor"
    cfg = {"configs": sim_cfg, "ppo": {"max_steps_per_episode": steps}}

    succ = coll = to = 0
    for s in range(n):
        env = SimpleNavEnv(cfg)
        env.set_difficulty(kappa)
        if corridor_level >= 0.0:
            env.set_corridor_level(corridor_level)
        obs, _ = env.reset(seed=s)
        pol = _Policy(env, checkpoint, torch.device("cpu"),
                      deterministic=not stochastic, seed=s,
                      sectors=sectors, sector_norm=sector_norm)
        done = False
        info = {}
        while not done:
            a = pol(env, obs)
            obs, _, done, _, info = env.step(a)
        if info.get("success"):
            succ += 1
        elif info.get("collision"):
            coll += 1
        else:
            to += 1
    sr = 100.0 * succ / n
    print(f"[demo] honest eval over {n} random episodes: "
          f"SR={sr:.1f}%  (success={succ} collision={coll} timeout={to})")
    return sr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=DEFAULTS["checkpoint"])
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    p.add_argument("--eval", type=int, default=0,
                   help="if >0, report honest SR over this many random episodes instead of rendering")
    args = p.parse_args()

    if not os.path.exists(args.checkpoint):
        sys.exit(f"[demo] checkpoint not found: {args.checkpoint}")

    if args.eval > 0:
        evaluate(args.checkpoint, args.eval, DEFAULTS["env_config"],
                 DEFAULTS["corridor_level"], DEFAULTS["sectors"],
                 DEFAULTS["sector_norm"], DEFAULTS["stochastic"],
                 DEFAULTS["steps"], DEFAULTS["kappa"])
        return

    from simple_sim.visualize import run
    run(Namespace(**{**DEFAULTS, "checkpoint": args.checkpoint, "seed": args.seed}))


if __name__ == "__main__":
    main()
