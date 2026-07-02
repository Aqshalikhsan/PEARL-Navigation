# simple_sim — Lightweight Oil-Palm Navigation Sandbox

A pure-NumPy 2D simulator (`SimpleNavEnv`) that runs the **exact same**
PEARL-Nav modules **without AirSim / Unreal Engine 4.27**. Built for quick
review, debugging, and CI — no GPU, no heavy dependencies, no complex setup.

> For **industrial-grade** training and evaluation, swap in the full Unreal
> Engine 4.27 + AirSim pipeline (see `deployment/` and the `env1.0` / `env2.0`
> branches). The sandbox reuses the identical perception, policy, and training
> code — only the environment backend changes.




<div align="center">
  <video src="https://github.com/user-attachments/assets/011a8309-eed9-4d5b-a876-41ce9655f81d" width="800"></video>
</div>

<div align="center">
  <video src="assets/0702_demo.mp4" controls style="max-width: 100%;"></video>
</div>

## What's open vs. available on request

**Open (everything needed to understand and run the method):**
- Full PEARL-Nav code — perception, policy, training (`perception/`, `policy/`, `training/`)
- Pure-NumPy sandbox environment (`simple_sim/env.py`)
- Reproducible inference demos (`simple_sim/demo.py`, `simple_sim/demo2.py`)
- Unreal Engine 4.27 worlds on the `env1.0` and `env2.0` branches (Releases)
- Sandbox demo policy — runs immediately on CPU (`simple_sim/results/ppo/best_policy.pth` via Git LFS)

**Available on request (maintained under our ongoing industry collaboration):**
- Policy weights trained in the high-fidelity AirSim + UE 4.27 environment
  (the `best_policy.pth` / `best_policy_2.0.pth` that reproduce the paper's
  reported navigation results)
- Tuned training configuration (hyperparameters) behind those numbers

As with most deep-RL setups, training is sensitive to these hyperparameters,
so reaching comparable stability typically takes tuning. The checkpoint shipped
with the sandbox is a small illustrative policy, not the high-fidelity model.

## Quick start

```bash
# 1. Reproducible inference demo (vision-only corridor navigation).
#    Loads the trained policy, runs one episode, writes a video + montage.
python simple_sim/demo.py

# 1b. Stronger policy on a longer gated corridor (best_policy_2.0.pth).
python simple_sim/demo2.py

# 2. Quick end-to-end pipeline check (no training).
python simple_sim/smoke_test.py
```

`demo.py` needs the trained policy `simple_sim/results/ppo/best_policy.pth`.
The checkpoint is stored with **Git LFS**, so fetch it with:

```bash
git lfs install
git lfs pull
```

## Assets matching the paper
`SimpleNavEnv` reproduces the paper's experimental configuration:

| Item | Paper value | In `env.py` |
|------|-------------|-------------|
| Arena | 50 m × 50 m | `area = 50` |
| Tree height | 6–8 m | `tree_height = 7.0` |
| Trunk diameter | 0.4–0.5 m | `trunk_radius = 0.225` |
| Canopy diameter | 4–6 m | `canopy_radius = 2.5` |
| Intra-row spacing | 5–6 m | `intra_row = 5.5` |
| Inter-row spacing | 7–9 m | `inter_row = 8.0` |
| Max forward speed | 2.5 m/s | `max_speed = 2.5` |
| Max yaw rate | 120 °/s | `max_yaw` |
| Camera | mono RGB, 90° FOV | pinhole render |
| Missions | basic_pollination / free_navigation / complex / corridor | `mission_type` |

The drone flies at a fixed hover altitude (−2.5 m), **below the canopy**, so at
flight height the obstacle is the trunk (collision radius = `trunk_radius +
d_collision`); the canopy is rendered for context only. Mission preview renders
are in [`assets/`](assets/).

## Layout
```
simple_sim/
  env.py              SimpleNavEnv (the only thing that differs from AirSim)
  demo.py             one-command reproducible inference demo
  demo2.py            inference demo for best_policy_2.0.pth (gated corridor)
  visualize.py        render an episode: top-down map + FPV camera -> MP4/montage
  monitor.py          stream PEARL-Nav signals per step; evaluate N episodes
  live_plot.py        lightweight live training viewer (SR/reward PNG)
  timelapse.py        build a trajectory timelapse from a training log
  depth_gt.py         analytic ground-truth depth (for PI-CMDR data)
  generate_dataset.py dump datasets in DepthPairDataset / OilPalmDataset formats
  train_demo.py       run the real train_haauq / train_picmdr / train_ppo stages
  smoke_test.py       quick end-to-end pipeline check
  configs/            sandbox configs (same keys as configs/, smaller)
  assets/             mission preview images
  results/            committed sandbox summary (summary.json)
```

## Usage

### Inference & visualization
```bash
# Reproducible demo episode (fixed seed) -> simple_sim/results/nav_corridor.mp4
python simple_sim/demo.py
python simple_sim/demo.py --seed 5          # a different reproducible episode

# Stronger policy on a longer gated corridor (best_policy_2.0.pth):
#   -> simple_sim/results/nav_best_policy_2.0.mp4 (+ montage)
# Download best_policy_2.0.pth from the GitHub Release into simple_sim/results/,
# then run (the checkpoint is self-contained; no extra weights needed):
python simple_sim/demo2.py
python simple_sim/demo2.py --checkpoint path/to/best_policy_2.0.pth

# Full control over the render (controller, env config, view, etc.):
python simple_sim/visualize.py --controller policy \
    --checkpoint simple_sim/results/ppo/best_policy.pth \
    --mission corridor --env-config simple_sim/configs/sim_env_corridor.yaml \
    --corridor-level 0.2 --sectors 3 --map topdown
```

### Training
```bash
# 3-stage demo training on the sandbox env -> simple_sim/results/summary.json
python simple_sim/train_demo.py

# PPO on the corridor env (runs the real training/train_ppo loop):
python training/train_ppo.py --config simple_sim/configs/ppo_train.yaml

# Watch progress live (re-renders an SR/reward PNG from the training log):
python simple_sim/live_plot.py --log <training-log>
```

### Monitoring & evaluation
```bash
# Stream per-step PEARL-Nav signals (sigma_t, C_bar, A_t, belief drift,
# PGET counter, LPC kappa, value, FPS):
python simple_sim/monitor.py --mission complex

# Evaluate N episodes -> table + simple_sim/results/eval_<mission>.{json,csv}:
python simple_sim/monitor.py --episodes 10 \
    --checkpoint simple_sim/results/ppo/best_policy.pth
```

`monitor.py` runs the real `PEARLNavAgent` + PI-CMDR inference path; the same
signals/structure apply to real deployment by swapping `SimpleNavEnv` for the
live MAVLink telemetry + video stream in `deployment/`.

The PPO stage runs the real `train_ppo` loop on `SimpleNavEnv` simply by setting
`env: {type: simple}` in the config; the AirSim path is unchanged and remains the
default for the full pipeline.
