<div align="center">

# Oil Palm Plantation (Static) — Production Pipeline

This document describes the full production pipeline for building the oil palm plantation simulation environment (`env_sawit_test`), from 3D asset creation in Blender to final deployment in Unreal Engine 4.27.

</div>

---

## Pipeline Overview

```
3D Modeling (Blender)
    ↓
Texture Creation (Substance Designer)
    ↓
Texture Application & FBX Export (Blender)
    ↓
Import to Unreal Engine 4.27
    ↓
Environment Setup (Terrain + Materials + Painting)
    ↓
Palm Tree Array System (Blueprint)
```

---

## 1. 3D Model Creation
3D models are built in **Blender**. Two main assets are prepared:

### 1.1 Oil Palm Tree
- Model is kept as lightweight as possible using **Low-poly** geometry to minimize system load.

<img width="940" height="533" alt="image" src="https://github.com/user-attachments/assets/03cfd564-fce1-4d1c-8b8a-14b62f97dbd5" />

### 1.2 ITS Flag
- Same approach as the palm tree — kept as light as possible, though it still requires **cloth simulation** for the flag movement.

<img width="940" height="526" alt="image" src="https://github.com/user-attachments/assets/7a0e3552-74ad-4bf4-91a7-adb5a43a9f9e" />

---

## 2. Texture Creation

Textures are created in **Substance Designer** using a **stylized** art style. This approach is chosen to:
- Reduce texture production time
- Lighten rendering computation inside Unreal Engine

### Textures produced:
- Palm Trunk Texture

<img width="763" height="770" alt="image" src="https://github.com/user-attachments/assets/e9895758-e00e-4034-bbbc-ea3411f88b10" />
<img width="763" height="770" alt="image" src="https://github.com/user-attachments/assets/e2dcdfab-9e39-42ca-beff-6a4663ed0cf2" />

- Palm Fruit Texture

<img width="702" height="620" alt="image" src="https://github.com/user-attachments/assets/0b04d4cf-e0fc-4ec1-84d3-bb9835182fc9" />
<img width="940" height="479" alt="image" src="https://github.com/user-attachments/assets/45aa240e-a31e-46bb-8a4f-9d9d3764ec17" />


---

## 3. Texture Application & Export

Once all models and textures are ready:

1. **Apply textures to models inside Blender**
2. **Pack all assets** into a single cohesive unit
3. **Export as FBX**

### Oil Palm Tree — Material Nodes

<img width="940" height="863" alt="image" src="https://github.com/user-attachments/assets/e2c29c9e-1c56-4fa7-8776-0bf751b95624" />


The palm tree object uses the following material slots:

| Material Slot | Description |
|---------------|-------------|
| Palm Trunk | Material + texture for the trunk |
| Palm Leaf | Material + texture for the leaves |
| Palm Fruit | Material + texture for the fruit clusters |

- Palm Trunk material and texture
<img width="416" height="414" alt="image" src="https://github.com/user-attachments/assets/556ce5b5-f760-499f-9bbb-767301e44a2f" />

- Palm Leaf material and texture
<img width="444" height="233" alt="image" src="https://github.com/user-attachments/assets/e5862ee4-284d-4c39-8dd2-41bf73faa420" />

- Palm Fruit material and texture

### ITS Flag — Material Nodes
<img width="416" height="420" alt="image" src="https://github.com/user-attachments/assets/2a000f47-6ea8-4c4b-a6ef-f5d6f68230f1" />

The flag object uses two material slots:
- **Pole** — material and texture for the flagpole
- **Flag** — material and texture for the flag cloth

<img width="852" height="492" alt="image" src="https://github.com/user-attachments/assets/a68246ca-f718-4301-88fb-2fe34117f020" />
<img width="278" height="294" alt="image" src="https://github.com/user-attachments/assets/e9497ade-cce8-4efa-8e68-3c625ec8b696" />


After all textures and materials are assigned, all assets must be **packed into one unit** before export.

### FBX Export Settings

Export using the standard Blender FBX export settings configured for Unreal Engine compatibility.

<img width="940" height="565" alt="image" src="https://github.com/user-attachments/assets/32c69475-d3a0-44a9-a7f3-9772432573fe" />

---

## 4. Import to Unreal Engine 4.27

Once the FBX is exported:

> Simply **drag and drop** the `.fbx` file into the Unreal Engine Content Browser.

---

## 5. Unreal Environment Setup

The environment setup consists of the following stages:

### 5.1 Terrain Creation

1. Go to **Mode menu → Landscape → New**
2. Adjust the terrain area size as needed
3. Click **Create** — the terrain is generated automatically
4. Use the **Sculpt** tool to shape the terrain (hills, valleys, cliffs, etc.)

### 5.2 Terrain Material Creation
<img width="297" height="320" alt="image" src="https://github.com/user-attachments/assets/9510b3f6-f962-477f-bf7c-d68a73ead739" />
<img width="603" height="130" alt="image" src="https://github.com/user-attachments/assets/68f32660-2662-4ed0-986a-eb7e5e99546b" />

After the terrain shape is finalized, apply a material to the terrain:

1. Create a **Landscape Material** using the node setup (see docs/screenshots)
2. Two textures are blended simultaneously in one material to add variation and avoid repetitive/monotonous tiling

<img width="901" height="756" alt="image" src="https://github.com/user-attachments/assets/8c9fc675-ff6f-4def-b614-1d306d0e93fe" />

### 5.3 Terrain Painting
<img width="749" height="133" alt="image" src="https://github.com/user-attachments/assets/d2477b5d-62c6-4b88-8b98-7b87d38cf91d" />

Painting defines which areas use Texture 1 and which use Texture 2:

1. Switch to **Landscape Mode**
2. Select **Paint**
3. Texture layers appear in the left panel
4. Paint areas as needed to distribute texture variation across the terrain

<img width="940" height="644" alt="image" src="https://github.com/user-attachments/assets/9649d625-c3ed-4731-aae8-e21e0d8118c5" />

---

## 6. Oil Palm Tree Array System

The palm tree array system uses **Unreal Engine Blueprints** as its pipeline.

<img width="406" height="301" alt="image" src="https://github.com/user-attachments/assets/7a60bffb-908c-4d20-8643-62cb35d0f60d" />

<img width="734" height="706" alt="image" src="https://github.com/user-attachments/assets/fb6ec747-8e35-4a1e-86fa-c19e0b43323d" />


### Files to prepare:

| File | Type | Purpose |
|------|------|---------|
| `BP_Array` | Blueprint Class | Main array logic |
| `F_AssetData` | Blueprint Structure | Stores asset reference variables |
| `F_InstanceData` | Blueprint Structure | Stores per-instance data variables |

### Setup Steps:

1. **Create `F_AssetData`** — define asset reference variables inside this struct
2. **Create `F_InstanceData`** — define the same pattern for per-instance data
3. **Build `BP_Array` logic nodes** — wire the Blueprint node graph
4. **Attach to palm tree object** — connect the Blueprint to the oil palm mesh
5. **Adjust parameters** as needed (spacing, density, rotation, scale, etc.)

<img width="940" height="554" alt="image" src="https://github.com/user-attachments/assets/66cdbba4-1fa8-4861-b282-52d50798e46a" />

### Output

The array system procedurally distributes oil palm trees across the terrain based on the configured parameters.

<img width="940" height="486" alt="image" src="https://github.com/user-attachments/assets/9cb173cc-6865-4c6e-a524-7394d4e40369" />

---

## Software & Tools Used

| Tool | Purpose |
|------|---------|
| Blender | 3D modeling, rigging, texture application, FBX export |
| Substance Designer | Stylized texture creation |
| Unreal Engine 4.27 | Environment setup, terrain, rendering |

---

## Related Branches

| Branch | Environment |
|--------|-------------|
| `env1.0` | Static objects |
| `env2.0` | Dynamic objects (cloth simulation active) |

See the `main` branch for AirSim connection scripts and configuration.
