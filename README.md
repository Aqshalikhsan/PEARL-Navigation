<div align="center">

<img width="7779" height="2989" alt="assets" src="https://github.com/user-attachments/assets/fda8765c-5995-49b5-b74e-d28b7ee66ac7" />

<br/>

<p>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/AirSim-Simulator-2E8B57?style=flat-square" />
  <img src="https://img.shields.io/badge/Unreal%20Engine-4.27-313131?style=flat-square&logo=unrealengine&logoColor=white" />
  <img src="https://img.shields.io/badge/status-active-brightgreen?style=flat-square" />
  <img src="https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white" />
</p>

</div>

<div align="center">

  ### PEARL: Perception-Enhanced and Uncertainty-Aware Reinforcement Learning for Navigation

**[Aqshal Nur Ikhsan](https://scholar.google.com/citations?user=kZksRg4AAAAJ&hl=id)**, **[Ronny Mardiyanto](https://scholar.google.com/citations?user=Mv4b4TUAAAAJ&hl=id)**, **[Kai-Yi Wong](https://scholar.google.com/citations?user=D1CUvlcAAAAJ&hl=zh-TW)**, [Mokhamad Nur Cahyadi](https://scholar.google.co.id/citations?user=FFHVqk4H-20C&hl=id)

*IEEE Sensors Journal, 2026*

</div>

<p align="center">
  <img src="assets/real-drone.gif" width="800">
</p>

---

## Overview

PEARL-Nav is a **vision-only** (monocular RGB) UAV navigation framework for
repetitive, perceptually-aliased environments such as oil-palm plantations. A
perception stack (CNN → HAA-UQ → LSTM → PI-CMDR) produces an uncertainty-aware
latent state that drives a PPO policy trained with a Learned Perceptual
Curriculum (LPC) and Perception-Guided Episode Truncation (PGET).

This repository is the **reference implementation** of the method — the
perception modules, the policy, the full training pipeline, and the real-world
deployment stack — built to be reproducible and to transfer from simulation to a
real drone (sim-to-real).

## Environments

The same PEARL-Nav code runs in two environments; only the environment layer
changes.

### Env 1 — High-fidelity AirSim + Unreal Engine 4.27
The photorealistic oil-palm environment used to produce the paper's results.
**The Unreal Engine 4.27 environment assets are not published here**, as they are
part of an ongoing collaboration with an industry partner. The full integration
code is provided nonetheless (`scripts/collect_data.py`, the AirSim configs, and
the `env: airsim` training path), so you can still run the complete pipeline
against **your own** AirSim/UE setup by pointing the configs at it and adjusting
a few environment parameters (camera intrinsics, spawn points, plantation
layout).

### Env 2 — `simple_sim` lightweight sandbox
A pure-NumPy 2D simulator (`SimpleNavEnv`) that runs the **exact same** modules
and training scripts with **no AirSim / UE dependency** — only the environment
differs. Use it for development, debugging, CI, and quick reproducible demos. It
provides:

- **Training** — the real 3-stage pipeline (HAA-UQ → PI-CMDR → PPO/LPC/PGET) on a
  lightweight corridor/plantation env.
- **Inference demo** — one command (`python simple_sim/demo.py`) to load a trained
  policy and render a reproducible navigation episode.
- **Visualization** — top-down map + first-person camera video of an episode.
- **Monitoring & evaluation** — per-step PEARL-Nav signals and N-episode metrics.
- **Dataset generation** — analytic ground-truth depth for perception training.

See [`simple_sim/README.md`](simple_sim/README.md) for details. The Quick Start
below covers the full AirSim pipeline (Env 1).

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
# For simulation:
pip install airsim==1.8.1
# For real-world deployment:
pip install pymavlink pyserial ffmpeg-python
```

### 2. Collect depth training data (AirSim must be running)
```bash
python scripts/collect_data.py --config configs/config_airsim.yaml \
                                --output data/simulation/ --frames 5000
```

### 3. Train HAA-UQ (Stage 1)
```bash
python training/train_haauq.py --config configs/config_haauq.yaml
```

### 4. Train PI-CMDR (Stage 2)
```bash
python training/train_picmdr.py --config configs/config_picmdr.yaml
```

### 5. Train PPO + LPC + PGET (Stage 3)
```bash
python training/train_ppo.py --config configs/config_ppo.yaml \
                              --airsim_config configs/config_airsim.yaml
```

### 6. Evaluate
```bash
python evaluation/eval_navigation.py --config configs/config_ppo.yaml \
                                      --checkpoint checkpoints/ppo/best_policy.pth \
                                      --episodes 100
```

### 7. Export to ONNX
```bash
python scripts/export_onnx.py --output_dir checkpoints/onnx/
```

### 8. Pre-flight check
```bash
python scripts/test_hardware.py --config configs/config_deploy.yaml
```

### 9. Real-world deployment
```bash
python deployment/deploy_realworld.py --config configs/config_deploy.yaml
```

---

## Architecture
```
o_t → CNN → HAA-UQ → LSTM → PI-CMDR Fusion → s_t → π_PPO(a_t | s_t)
```

| Module    | File                          | Purpose                                |
|-----------|-------------------------------|----------------------------------------|
| CNN       | `perception/cnn_encoder.py`   | Multi-scale local feature extraction   |
| HAA-UQ    | `perception/haauq.py`         | Aliasing-aware attention + uncertainty |
| LSTM      | `perception/lstm_belief.py`   | Temporal belief aggregation            |
| PI-CMDR   | `perception/picmdr.py`        | Physics-informed depth refinement      |
| Actor     | `policy/actor.py`             | Gaussian policy π_θ(a|s)               |
| Critic    | `policy/critic.py`            | Value function V_ψ(s)                  |
| LPC       | `training/curriculum.py`      | Learned perceptual curriculum          |
| PGET      | `training/pget.py`            | Perception-guided episode truncation   |

---

## Target Performance

| Metric                        | Target     |
|-------------------------------|-----------|
| Navigation Success Rate       | ≥ 96.1%   |
| Depth Abs Rel Reduction       | 10–15%    |
| Scale Consistency Improvement | up to 30% |
| Training Episodes (vs PPO)    | −30%      |
| Real-world RMSE               | ≤ 0.39 m  |

---

## Hardware (Real-World)
- Laptop (GPU) → USB-UART → **Arduino** → PPM → ELRS TX → ELRS RX → **iNav FC**
- Drone camera → VTX → (5.8 GHz RF) → VRX → USB → Laptop
- iNav FC → MAVLink UDP → Laptop (telemetry)
