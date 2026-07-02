<h1 align="center">
Oil Palm Static Sim — AirSim × UE4.27
</h1>

<p align="center">
Drone navigation simulation for oil palm plantation environments using AirSim + Unreal Engine 4.27.
This repository contains the **AirSim configuration, control scripts, and documentation** used alongside the UE4.27 environments in branches `env1.0` / `env2.0`.
</p>

---

<div align="center">

https://github.com/user-attachments/assets/5fb2224d-36e3-4a97-9b36-a958f5e997dc

</div>

## Branch Structure

```
main      → AirSim config, Python scripts, documentation
env1.0    → UE4.27 project: env_sawit_test (STATIC objects)
env2.0    → UE4.27 project: env_sawit_test (DYNAMIC objects)
```

> **How it works:** Checkout `env1.0` or `env2.0` to get the UE project,
> then use the scripts and config from `main` to fly the drone.

---

## Quick Start

Follow these steps in order:

### Step 1 — Clone repo + checkout environment

```bash
git clone https://github.com/<username>/Autonomous-Drone.git
cd Autonomous-Drone

# Choose one environment:
git checkout env1.0   # static objects (lighter, recommended for development)
git checkout env2.0   # dynamic objects
```

### Step 2 — Install AirSim plugin into the UE project

Full guide → **[docs/INSTALL_AIRSIM.md](docs/INSTALL_AIRSIM.md)**

Summary:
1. Build AirSim from source (`build.cmd`)
2. Copy plugin folder to `Plugins/AirSim/` inside the UE project
3. Regenerate Visual Studio project files

### Step 3 — Copy AirSim settings

Switch to `main` to grab the config, then copy it:

```bash
git checkout main

copy config\settings.json %USERPROFILE%\Documents\AirSim\settings.json
```

### Step 4 — Launch UE4.27

1. Checkout the environment branch (`env1.0` or `env2.0`)
2. Open `env_sawit_test.uproject`
3. Click **Play** in Unreal Editor

### Step 5 — Run the control script

Open a new terminal (keep UE running), then:

```bash
# Install dependencies (once only)
pip install airsim pynput

# Test connection first
python scripts/utils/connect_test.py

# Fly the drone
python scripts/control/lockhead.py
```

---

## Main Branch Structure

```
Autonomous-Drone/  (branch: main)
├── config/
│   └── settings.json              # AirSim config (vehicle, sensors, viewmode)
├── scripts/
│   ├── control/
│   │   ├── lockhead.py            # ← Primary script, WASD manual control
│   │   ├── test_no_safety.py      # Manual control, higher speed
│   │   └── test_level_camera.py   # Manual control, always-level camera
│   └── utils/
│       └── connect_test.py        # Verify AirSim connection before flying
├── docs/
│   ├── INSTALL_AIRSIM.md          # Full AirSim + UE4.27 installation guide
│   └── CONTROLS.md                # Key bindings reference for all scripts
├── .gitignore
└── README.md
```

---

## Vehicle

Drone name: **`Drone_Riset_Aksal`**
Type: SimpleFlight | View: SpringArmChase
Sensors: 4× Distance sensors (front, rear, left, right)

---

## Controls (`lockhead.py`)

| Key | Action |
|-----|--------|
| `W` / `S` | Forward / Backward |
| `A` / `D` | Strafe Left / Right |
| `SPACE` | Ascend |
| `SHIFT` | Descend |
| `Z` / `C` | Rotate Left / Right |
| `ESC` | Exit + auto land |

Full reference → [docs/CONTROLS.md](docs/CONTROLS.md)

---

## Requirements

| | Version |
|-|---------|
| OS | Windows 10/11 64-bit |
| Unreal Engine | 4.27.x |
| Visual Studio | 2019 (with C++ workloads) |
| Python | 3.8+ |
| AirSim | [microsoft/AirSim](https://github.com/microsoft/AirSim) |

Python packages: `airsim`, `pynput`
