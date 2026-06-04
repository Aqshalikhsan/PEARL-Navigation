<div align="center">
  
<img width="3575" height="1303" alt="Untitled-3-01" src="https://github.com/user-attachments/assets/a25a99df-0dbf-4664-b8be-6bd8d226deb5" />



<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python">
  <img src="https://img.shields.io/badge/PyTorch-2.x-red?logo=pytorch">
  <img src="https://img.shields.io/badge/AirSim-Simulator-green">
  <img src="https://img.shields.io/badge/Unreal%20Engine-4.27-black?logo=unrealengine">
  <img src="https://img.shields.io/badge/status-active-brightgreen">
  <img src="https://img.shields.io/badge/GitHub-181717?logo=github&logoColor=white">
</p>

### Perception-Enhanced and Uncertainty-Aware Reinforcement Learning for Navigation

**[Aqshal Nur Ikhsan](https://scholar.google.com/citations?user=kZksRg4AAAAJ&hl=id)**, **[Ronny Mardiyanto](https://scholar.google.com/citations?user=Mv4b4TUAAAAJ&hl=id)**, **[Kai-Yi Wong](https://scholar.google.com/citations?user=D1CUvlcAAAAJ&hl=zh-TW)**, [Mokhamad Nur Cahyadi](https://scholar.google.co.id/citations?user=FFHVqk4H-20C&hl=id)

*IEEE Sensors Journal, 2026*

</div>

<p align="center">
  <img src="assets/real-drone.gif" width="800">
</p>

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
