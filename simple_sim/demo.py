"""
One-command inference demo.

Loads a trained PEARL-Nav policy, runs one corridor navigation episode with a
fixed seed, prints the episode outcome, and writes an MP4 + montage so the run
can be shown as a representative navigation episode. Because the seed is fixed,
running this reproduces the exact same trajectory.

Run:
    python simple_sim/demo.py                 # default 16 m corridor example
    python simple_sim/demo.py --seed 5        # a different reproducible episode
"""

import argparse
import os
import sys
from argparse import Namespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Canonical demo configuration (the env + policy used for the figure).
DEFAULTS = dict(
    checkpoint="simple_sim/results/ppo/best_policy.pth",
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
    seed=2,               # reproducible navigation episode
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=DEFAULTS["checkpoint"])
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    args = p.parse_args()

    if not os.path.exists(args.checkpoint):
        sys.exit(f"[demo] checkpoint not found: {args.checkpoint}")

    from simple_sim.visualize import run
    run(Namespace(**{**DEFAULTS, "checkpoint": args.checkpoint, "seed": args.seed}))


if __name__ == "__main__":
    main()
