# simple_sim — Lightweight Oil-Palm Navigation Sandbox

A pure-NumPy 2D simulator (`SimpleNavEnv`) that lets you run the **exact same**
PEARL-Nav modules and training scripts **without AirSim / Unreal Engine 4.27**.
Only the environment is different — all perception (`perception/`), policy
(`policy/`), and training code (`training/`) is reused unchanged.

> ⚠️ This is a sandbox for testing, debugging, and CI. Numbers produced here are
> sanity checks, **not** the paper's results, which require the high-fidelity
> AirSim environment.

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
| Missions | basic_pollination / free_navigation / complex | `mission_type` |

Preview renders are in [`assets/`](assets/).

## Layout
```
simple_sim/
  env.py              SimpleNavEnv (the only thing that differs from AirSim)
  depth_gt.py         analytic ground-truth depth (for PI-CMDR data)
  generate_dataset.py dumps datasets in DepthPairDataset / OilPalmDataset formats
  train_demo.py       runs the real train_haauq / train_picmdr / train_ppo
  smoke_test.py       quick end-to-end pipeline check
  configs/            small demo configs (same keys as configs/, smaller)
  assets/             mission preview images
  results/            committed sandbox metrics (summary.json)
```

## Usage
```bash
# Quick check (no training):
python simple_sim/smoke_test.py

# Full 3-stage demo training on the sandbox env -> simple_sim/results/summary.json
python simple_sim/train_demo.py

# Live monitor — stream PEARL-Nav signals per step (sigma_t, C_bar, A_t,
# belief drift, PGET counter, LPC kappa, value, FPS):
python simple_sim/monitor.py --mission complex

# Evaluate N episodes -> table + simple_sim/results/eval_<mission>.{json,csv}:
python simple_sim/monitor.py --episodes 10
python simple_sim/monitor.py --episodes 10 --checkpoint simple_sim/results/ppo/best_policy.pth
```

`monitor.py` runs the real `PEARLNavAgent` + PI-CMDR inference path; the same
signals/structure apply to real deployment by swapping `SimpleNavEnv` for the
live MAVLink telemetry + video stream in `deployment/`.

The PPO stage runs the real `train_ppo` loop on `SimpleNavEnv` simply by setting
`env: {type: simple}` in `configs/ppo_demo.yaml`; the AirSim path is unchanged and
remains the default.
