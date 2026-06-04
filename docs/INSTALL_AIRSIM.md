# AirSim + UE4.27 Installation Guide

This guide explains how to connect the AirSim plugin to the UE project
`env_sawit_test.uproject` located in branches `env1.0` / `env2.0`.

---

## Prerequisites

Make sure the following are installed before you begin:

| Software | Version | Notes |
|----------|---------|-------|
| Windows | 10/11 64-bit | Required for UE4 + AirSim |
| Unreal Engine | **4.27.x** | Install via Epic Games Launcher |
| Visual Studio | **2019** | Required — do not use 2022 |
| Git | Latest | |
| Python | 3.8+ | |

**Visual Studio 2019** — during installation, check these two workloads:
- ✅ `Desktop development with C++`
- ✅ `Game development with C++`

---

## Part 1 — Build AirSim from Source

> Done once only. The output is the plugin folder that gets copied into the UE project.

**1.1 Clone AirSim**

```bash
git clone https://github.com/microsoft/AirSim.git
cd AirSim
```

**1.2 Run the build script**

```bash
build.cmd
```

This takes **15–30 minutes**. Wait until it completes without errors.

**1.3 Verify the build output**

After completion, confirm this folder exists and is not empty:

```
AirSim/
└── Unreal/
    └── Plugins/
        └── AirSim/
            ├── AirSim.uplugin   ← must be present
            ├── Source/
            └── Content/
```

If this folder is present → build succeeded, continue to Part 2.

---

## Part 2 — Checkout the UE Environment

Choose which environment to use:

```bash
# Go back to this repo's folder
cd sawit-drone-sim

# Static environment (lighter, recommended to start with)
git checkout env1.0

# OR dynamic environment
git checkout env2.0
```

After checkout, the UE project folder is available:

```
sawit-drone-sim/
├── env_sawit_test.uproject   ← UE4.27 project file
├── Content/
└── Config/
```

---

## Part 3 — Install AirSim Plugin into the UE Project

**3.1 Create the Plugins folder**

Inside the project folder (`sawit-drone-sim/`), create a new folder:

```bash
mkdir Plugins
```

**3.2 Copy the plugin from the AirSim build**

```bash
# Replace the path with where you cloned AirSim
xcopy /E /I "C:\path\to\AirSim\Unreal\Plugins\AirSim" "Plugins\AirSim"
```

Final folder structure should look like:

```
sawit-drone-sim/
├── Plugins/
│   └── AirSim/
│       ├── AirSim.uplugin
│       ├── Source/
│       └── Content/
├── env_sawit_test.uproject
└── Content/
```

**3.3 Register the plugin in the `.uproject` file**

Open `env_sawit_test.uproject` in any text editor (Notepad, VS Code, etc.)
and add the `"Plugins"` block:

```json
{
  "FileVersion": 3,
  "EngineAssociation": "4.27",
  "Category": "",
  "Description": "",
  "Modules": [],
  "Plugins": [
    {
      "Name": "AirSim",
      "Enabled": true
    }
  ]
}
```

> If a `"Plugins"` array already exists, just append the AirSim object to it.

**3.4 Generate Visual Studio project files**

Right-click `env_sawit_test.uproject` → **Generate Visual Studio project files**

Wait for the process to complete. A new `.sln` file will be created.

**3.5 Build the project**

1. Open the newly generated `.sln` in Visual Studio 2019
2. Set configuration to `Development Editor` and platform to `Win64`
3. Click **Build → Build Solution** (`Ctrl+Shift+B`)
4. Wait until complete (first-time build takes 10–20 minutes)

---

## Part 4 — Configure AirSim

**4.1 Copy settings.json**

Switch to `main` to grab the config, then copy it:

```bash
git checkout main

copy config\settings.json %USERPROFILE%\Documents\AirSim\settings.json
```

Or manually copy `config/settings.json` from this repo to:
```
C:\Users\<YourUsername>\Documents\AirSim\settings.json
```

**4.2 Set GameMode in UE Editor**

1. Open `env_sawit_test.uproject` (double-click or launch from VS)
2. In Unreal Editor, open **Window → World Settings**
3. Set **GameMode Override** → `AirSimGameMode`
4. Save the map (`Ctrl+S`)

> This only needs to be done once per environment.

---

## Part 5 — Verify Connection

**5.1 Launch the environment**

Checkout the environment branch:

```bash
git checkout env1.0   # or env2.0
```

Open and play:
1. Open `env_sawit_test.uproject`
2. Click the **Play** ▶ button in Unreal Editor
3. Keep UE running in the background

**5.2 Install Python dependencies**

Open a new terminal (do not close UE):

```bash
pip install airsim pynput
```

**5.3 Switch to main and run the connection test**

```bash
git checkout main
python scripts/utils/connect_test.py
```

Expected output:

```
==================================================
AirSim Connection Test
==================================================
✓ Connected to AirSim
✓ Vehicle: Drone_Riset_Aksal
✓ Position: x=0.00, y=0.00, z=0.00
✓ Landed state: 1
Sensor check:
  Distance1: 8.24 m
  Distance2: 6.11 m
  Distance3: 9.50 m
  Distance4: 7.33 m
✓ All sensors active
==================================================
✓ Connection successful! Ready to run control script.
==================================================
```

---

## Part 6 — Fly the Drone

```bash
python scripts/control/lockhead.py
```

Focus on the Unreal Engine window and use WASD to control the drone.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `Connection refused` in Python | Make sure UE has clicked **Play** before running the script |
| Plugin not showing in editor | Check that `Plugins/AirSim/AirSim.uplugin` exists and is not empty |
| Drone does not spawn | Add a `PlayerStart` actor to the level in UE Editor |
| Build error "Cannot find AirSim module" | Re-run "Generate VS project files" then rebuild |
| UE crashes on Play | Verify `settings.json` has been copied to `Documents/AirSim/` |
| `build.cmd` fails | Ensure VS 2019 with C++ workloads is properly installed |
