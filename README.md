# Plantation Simulation & Random NPC in Unreal Engine

Documentation for setting up the **Weather System** and **Random NPC-AI** in an Unreal Engine project.

---

## Table of Contents

- [Plantation Types](#plantation-types)
- [Weather Documentation](#weather-documentation)
- [Weather Settings](#weather-settings)
  - [Light Source](#light-source)
  - [Sky Sphere](#sky-sphere)
- [Random NPC](#random-npc)
  - [Character & Animation Preparation](#character--animation-preparation)
  - [Exporting from Blender to Unreal](#exporting-from-blender-to-unreal)
  - [Importing into Unreal Engine](#importing-into-unreal-engine)
  - [Blend Shape ID](#blend-shape-id-blend_spid)
  - [Animation Blueprint](#animation-blueprint-bp_animate)
  - [Blueprint Class](#blueprint-class-bp_character)
  - [NavMesh Bounds Volume](#navmesh-bounds-volume)

---

## Plantation Types

| Random Spacing | Standard Plantation | Identical Rows |
|---|---|---|
| <img width="248" height="248" alt="image" src="https://github.com/user-attachments/assets/0e890a39-5591-4999-87cf-9fa4fe5f8ee8" />| <img width="248" height="248" alt="image" src="https://github.com/user-attachments/assets/3ef40ba7-09cf-42bb-9c33-051c8989a8bb" /> | <img width="248" height="248" alt="image" src="https://github.com/user-attachments/assets/9c157de9-6597-4fb3-b72a-c9659d537ef2" />|
| <img width="266" height="149" alt="image" src="https://github.com/user-attachments/assets/3dc5e401-bd5f-4ac8-a16f-90e14d82993c" />| <img width="266" height="149" alt="image" src="https://github.com/user-attachments/assets/02ed3709-090b-4adf-8d2b-2e162a2849b9" />| <img width="266" height="149" alt="image" src="https://github.com/user-attachments/assets/cac1b5f5-c6a7-40b4-81ba-bba954dab813" />|

---

## Weather Documentation

| Clear Afternoon | Cloudy Afternoon |
|---|---|
|<img width="413" height="225" alt="image" src="https://github.com/user-attachments/assets/ee008ea1-b3a8-4143-877f-a94bbc2da4b9" />| ![Uploading image.png…]()|

| Clear Evening | Cloudy Evening |
|---|---|
| ![Clear Evening](placeholder | ![Cloudy Evening](placeholder) |

---

## Weather Settings

The two main components for configuring weather are **Light Source** and **Sky Sphere**.

### Light Source

Use the **Transform** component's **Rotation** variable to control the direction of sunlight.

- **Intensity** — Controls the brightness of the sunlight. Higher values produce brighter light; lower values dim it.
- **Light Color** — Used to change the color of the sun.

### Sky Sphere

Sky Sphere handles the visual appearance of the sky and clouds. Key variables to note:

| Variable | Function |
|---|---|
| **Cloud Opacity** | Increases cloud density/intensity |
| **Sun Height** | Sets the time of day (morning, noon, evening, night) |
| Sun Brightness | Optional — overall sun brightness |
| Zenith Color | Optional — color of the upper sky |
| Horizon Color | Optional — color of the horizon |
| Cloud Color | Optional — color of the clouds |

> ⚠️ **Note:** `Sun Height` does **not** change the direction of sunlight — it only affects the visual representation of the time of day.

---

## 🧍 Random NPC

### Character & Animation Preparation

The NPC character uses two animations:
- **Idle** — Standing still animation
- **Walk** — Walking animation

Both animations will be used to control character movement in Unreal Engine.

---

### Exporting from Blender to Unreal

Once the character and animations are ready, export the object to Unreal Engine with the following settings:

**Armature Group:**
- ❌ Disable **Add Leaf Bones**
- ✅ Enable **Only Deform Bones**

**Animation Group:**
- ❌ Disable **All Actions** — to prevent unwanted animation data conversion

---

### Importing into Unreal Engine

1. Drag and drop the exported file into the `Asset` folder inside your Unreal Engine project.
2. When the import dialog appears, make sure the following are enabled:
   - ✅ **Skeletal Mesh**
   - ✅ **Import Animation**

---

### Creating the Random NPC-AI

There are **3 files** required to build the NPC-AI:

1. [Blend Shape ID](#blend-shape-id-blend_spid)
2. [Animation Blueprint](#animation-blueprint-bp_animate)
3. [Blueprint Class](#blueprint-class-bp_character)

---

### Blend Shape ID (`Blend_spID`)

> Right-click in the **Content Browser** → search for `Blend Shape ID`

This file handles the animation transition between **idle** and **walk**.

**Steps:**
1. Change the **Name** and **Maximum Axis Value** variables (adjust as needed).
2. Assign the **Idle** animation to point `0.0`.
3. Assign the **Walk** animation to point `150.0`.

> 💡 These points determine how smooth the transition is from standing to walking.

---

### Animation Blueprint (`BP_Animate`)

> Right-click in the **Content Browser** → search for `Animation Blueprint`

**In the Event Graph:**

1. Set up the required nodes.
2. Create a new variable under **My Blueprint** → **Variables**:
   - **Name:** `Speed`
   - **Variable Type:** `Float`
3. Drag the `Speed` variable into the graph → select **Set Speed** → connect it.
4. Compile and Save.

**In the AnimGraph:**

1. Add the `Speed` variable using **Get Speed**.
2. Connect the **Blend Shape ID** created earlier.
3. Arrange the nodes accordingly.
4. Compile and Save.

---

### Blueprint Class (`BP_Character`)

> Right-click in the **Content Browser** → search for `Blueprint Class`

This is the **core component** of the Random NPC-AI.

**Character Mesh Setup:**
1. Click **Mesh (Character Mesh)** in the components panel.
2. In the details panel on the right, assign the character object to **Skeletal Mesh**.

**Character Movement Setup:**
1. Click **Character Movement** in the components panel.
2. Find `Max Walk Speed` in the details panel.
3. Set the value to `150.0` (matching the value set in Blend Shape ID).
4. Compile and Save.

**Random AI Move Setup (in Event Graph):**

1. Create the following nodes:
   - **GetRandomReachablePointInRadius** → set `Radius` to `2000`
     > The larger the radius, the wider the area the NPC will roam.
   - **Delay** → set `Duration` as needed
     > This is how long the NPC pauses after reaching its destination.
2. Connect both **On Success** and **On Fail** conditions back to the same action loop, so the NPC continuously searches for a new destination.
3. Compile and Save.

---

### NavMesh Bounds Volume

**NavMeshBoundsVolume** is used to define the area in which NPCs can navigate on the map.

**How to add it:**
1. Go to **Place Actors** → search for `NavMeshBoundsVolume`.
2. Place it in the map and adjust its size to cover the desired area.

**Color Guide:**
| Color | Description |
|---|---|
| 🟢 Green | Area accessible to NPCs |
| No color | Area **not** accessible to NPCs |

> 💡 Press **`P`** on your keyboard to toggle the green overlay on/off.

**Final Step:**

Drag and drop the **Blueprint Class (`BP_Character`)** into the map, then duplicate it as many times as needed. The NPCs will now walk around randomly and continuously. ✅
