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

PEARL-Nav is a vision-only navigation framework for drones flying through
repetitive, hard-to-localize places — think the endless look-alike rows of an
oil-palm plantation. Everything is driven by a single forward-facing RGB camera:
a perception stack (CNN → HAA-UQ → LSTM → PI-CMDR) turns each frame into an
uncertainty-aware state estimate, and a PPO policy — trained with a Learned
Perceptual Curriculum (LPC) and Perception-Guided Episode Truncation (PGET) —
turns that estimate into flight commands.

This branch (`main`) holds the method itself: the perception modules, the policy,
the training pipeline, and the real-world deployment stack. It's built to be
reproducible and to carry over from simulation to a real drone (sim-to-real).

## How this repository is organized

The project is made of a few very different pieces — portable Python learning
code, two heavyweight photorealistic Unreal Engine worlds, the AirSim glue that
connects them, and a lightweight sandbox for quick experiments. Instead of
forcing all of that into one branch, each piece lives on its own, so you only
pull the multi-gigabyte simulation projects when you actually need them.

| Branch | What's inside | Why it's on its own branch |
|--------|---------------|----------------------------|
| `main` | The PEARL-Nav method: perception, policy, training, evaluation, and deployment code. | Lightweight and pip-installable — the part most people read and reuse. |
| `env1.0` | The Unreal Engine 4.27 plantation world with **static** trees (`env_sawit_test.uproject`), plus the Blender → Substance → UE build pipeline. [**↓ Download clean project**](../../releases/tag/env-v1.0-static) | A binary UE project (assets, maps) that's far too heavy to sit on `main`. |
| `env2.0` | The Unreal Engine 4.27 plantation world with **dynamic** elements — weather, moving NPCs, and dynamic obstacles. [**↓ Download clean project**](../../releases/tag/env-v2.0-dynamic) | Same story as `env1.0`: a standalone UE project kept apart. |
| `airsim-unreal` | The AirSim × UE4.27 glue: AirSim settings, control scripts, and docs for flying the drone inside `env1.0` / `env2.0`. | It's the bridge between the learning code and the UE worlds, and stands on its own. |
| `feature/simple-sim-sandbox` | A pure-NumPy 2D sandbox (`SimpleNavEnv`) that runs the **exact same** modules and training scripts with no AirSim/UE dependency. | For development, debugging, CI, and quick reproducible demos — no GPU or game engine required. |

**The short version:** grab the photorealistic world — either from the
[Releases](../../releases) (a clean, ready-to-open UE4.27 project zip) or by
checking out `env1.0` / `env2.0` — take the AirSim config and scripts from
`airsim-unreal` to fly in it, and train the policy with the code here on `main`.
If you just want to watch the pipeline run end-to-end without a game engine, the
`feature/simple-sim-sandbox` branch does exactly that in a few seconds.

> **What's open vs. available on request.** Everything needed to run the method
> is open here: the full PEARL-Nav code, the Unreal Engine 4.27 worlds
> ([Releases](../../releases) / branches `env1.0` & `env2.0`), and a sandbox demo
> policy you can run right away (`simple_sim/demo.py`). What is **not** published
> is specifically:
>
> 1. the **policy weights trained in the high-fidelity AirSim + UE4.27
>    environment** (the `best_policy.pth` that reproduces the paper's reported
>    navigation results), and
> 2. the **tuned training configuration** (the hyperparameters) behind those
>    numbers.
>
> Both are maintained under our ongoing industry collaboration and are
> **available on reasonable request**. As with most deep-RL setups, training is
> sensitive to these hyperparameters, so reaching comparable stability typically
> takes some tuning. (The checkpoint shipped with the sandbox demo is a small
> illustrative policy, not the high-fidelity model.)

### The lightweight sandbox at a glance
The sandbox mirrors the AirSim interface, so the whole PEARL-Nav pipeline runs on
top of it unchanged:

- **Training** — the real 3-stage pipeline (HAA-UQ → PI-CMDR → PPO/LPC/PGET).
- **Inference demo** — one command (`python simple_sim/demo.py`) loads a trained
  policy and renders a reproducible navigation episode.
- **Visualization** — top-down map + first-person camera video of a run.
- **Monitoring & evaluation** — per-step PEARL-Nav signals and N-episode metrics.
- **Dataset generation** — analytic ground-truth depth for perception training.

See [`simple_sim/README.md`](simple_sim/README.md) for the sandbox docs. The
Quick Start below covers the full AirSim + UE4.27 pipeline.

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
