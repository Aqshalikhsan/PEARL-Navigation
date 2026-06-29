"""
End-to-end sandbox training demo on SimpleNavEnv.

Runs the THREE real PEARL-Nav training stages — train_haauq, train_picmdr,
train_ppo — unchanged, using data generated from SimpleNavEnv and the small demo
configs in simple_sim/configs/. Writes a compact metrics summary to
simple_sim/results/summary.json.

This validates that every module's training loop actually learns (loss moves,
metrics improve) WITHOUT AirSim. The numbers are sandbox sanity checks, NOT the
paper's results (which require the high-fidelity AirSim environment).

Run:
    python simple_sim/train_demo.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from simple_sim.generate_dataset import generate
from training import train_haauq, train_picmdr, train_ppo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(ROOT, "simple_sim", "configs")
RESULTS = os.path.join(ROOT, "simple_sim", "results")
DATA = os.path.join(ROOT, "simple_sim", "data")


def _ckpt_metrics(path: str) -> dict:
    if os.path.exists(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        return ck.get("metrics", {})
    return {}


def main(n_frames: int = 240):
    os.makedirs(RESULTS, exist_ok=True)

    # ── Data ─────────────────────────────────────────────────────────────
    if not os.path.exists(os.path.join(DATA, "picmdr", "actions.npy")):
        print("\n=== Generating sandbox dataset from SimpleNavEnv ===")
        generate(DATA, n_frames=n_frames)

    summary = {}

    # ── Stage 1: HAA-UQ ──────────────────────────────────────────────────
    print("\n=== Stage 1/3: HAA-UQ (CNN + aliasing-aware attention) ===")
    train_haauq.train(os.path.join(CFG, "haauq_demo.yaml"))
    summary["stage1_haauq"] = _ckpt_metrics(
        os.path.join(RESULTS, "haauq", "best_haauq.pth")
    )

    # ── Stage 2: PI-CMDR ─────────────────────────────────────────────────
    print("\n=== Stage 2/3: PI-CMDR (physics-informed depth refinement) ===")
    train_picmdr.train(os.path.join(CFG, "picmdr_demo.yaml"))
    summary["stage2_picmdr"] = _ckpt_metrics(
        os.path.join(RESULTS, "picmdr", "best_picmdr.pth")
    )

    # ── Stage 3: PPO + LPC + PGET ────────────────────────────────────────
    print("\n=== Stage 3/3: PPO + LPC + PGET on SimpleNavEnv ===")
    ppo_metrics = train_ppo.train(os.path.join(CFG, "ppo_demo.yaml"))
    summary["stage3_ppo"] = ppo_metrics or {}

    # ── Save summary ─────────────────────────────────────────────────────
    summary["_note"] = (
        "Sandbox sanity metrics from SimpleNavEnv (NOT paper results). "
        "Same modules/training code as the AirSim pipeline; only the env differs."
    )
    out = os.path.join(RESULTS, "summary.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Demo summary ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
