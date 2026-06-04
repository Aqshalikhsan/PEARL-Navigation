# Controls Reference

---

## `lockhead.py` — Primary Script

Body frame control with automatic collision respawn.

| Key | Action |
|-----|--------|
| `W` | Forward (relative to drone heading) |
| `S` | Backward |
| `A` | Strafe left |
| `D` | Strafe right |
| `SPACE` | Ascend |
| `SHIFT` | Descend |
| `Z` | Rotate left (yaw) |
| `C` | Rotate right (yaw) |
| `ESC` | Exit — drone lands and disarms automatically |

Config: speed 3.5 m/s · yaw 45°/s · auto respawn on collision

---

## `test_no_safety.py` — High Speed Control

Same as lockhead but with higher speed and more lenient collision filtering.

| Key | Action |
|-----|--------|
| `W/S/A/D` | Move (body frame) |
| `SPACE` | Ascend |
| `SHIFT` | Descend |
| `Z` / `C` | Yaw left / right |
| `ESC` | Exit |

Config: speed 5 m/s · yaw 60°/s

---

## `test_level_camera.py` — Level Camera Control

Camera always stays horizontal — does not tilt when the drone pitches forward.
Useful for stable observation and data collection.

| Key | Action |
|-----|--------|
| `W/S` | Forward / Backward (world frame) |
| `A/D` | Strafe left / right |
| `Q` | Ascend |
| `E` | Descend |
| `Z` / `C` | Yaw left / right |
| `SPACE` | Stop all movement |
| `ESC` | Exit |

Config: speed 2.0 m/s · rotate 30°/s · auto respawn on collision

---

## Body Frame vs World Frame

| | Body Frame | World Frame |
|--|-----------|-------------|
| Used in | `lockhead`, `test_no_safety` | `test_level_camera` |
| W key | Always moves toward **drone heading** | Always moves toward **world North** |
| Camera | Tilts with drone movement | Always horizontal |
| Best for | Manual FPV control | Data collection, stable observation |
