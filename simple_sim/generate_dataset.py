"""
Generate training datasets from SimpleNavEnv in the EXACT formats expected by
the real PEARL-Nav training scripts — so train_haauq.py / train_picmdr.py can be
run unchanged on sandbox data:

  PI-CMDR (DepthPairDataset):   <out>/picmdr/{rgb_t,rgb_t1,depth_gt}/NNNNNN.*  + actions.npy
  HAA-UQ  (OilPalmDataset):     <out>/haauq/sim/{train,val}/{class_0,class_1}/NNNNNN.png

class_1 = an oil-palm trunk is directly ahead (within a forward cone), class_0
otherwise — a synthetic but well-defined perception label.

Run:
    python simple_sim/generate_dataset.py --out simple_sim/data --frames 240
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from simple_sim.depth_gt import render_depth
from simple_sim.env import SimpleNavEnv


def _tree_ahead(env, cone_deg=20.0, max_r=7.0) -> int:
    if len(env._active_obstacles) == 0:
        return 0
    rel = env._active_obstacles - env._pos
    rng = np.linalg.norm(rel, axis=1)
    bearing = np.array([env._wrap(math.atan2(r[1], r[0]) - env._theta) for r in rel])
    cone = math.radians(cone_deg)
    return int(np.any((rng < max_r) & (np.abs(bearing) < cone)))


def _save_rgb(path, rgb):
    cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def generate(out_dir: str, n_frames: int = 240, w: int = 64, h: int = 48, seed: int = 0,
             env_config: str = ""):
    pic = os.path.join(out_dir, "picmdr")
    for sub in ("rgb_t", "rgb_t1", "depth_gt"):
        os.makedirs(os.path.join(pic, sub), exist_ok=True)
    haa = os.path.join(out_dir, "haauq", "sim")
    for split in ("train", "val"):
        for cls in ("class_0", "class_1"):
            os.makedirs(os.path.join(haa, split, cls), exist_ok=True)

    base_cfg = None
    if env_config and os.path.exists(env_config):
        import yaml

        with open(env_config) as f:
            base_cfg = yaml.safe_load(f)

    missions = ["free_navigation", "basic_pollination", "complex"]
    actions = []
    rng = np.random.default_rng(seed)
    i = 0
    ep = 0
    while i < n_frames:
        if base_cfg is not None:
            cfg = {"configs": base_cfg, "ppo": {"max_steps_per_episode": 60}}
        else:
            mission = missions[ep % len(missions)]
            cfg = {
                "configs": {
                    "camera": {"width": w, "height": h, "fov_degrees": 90},
                    "environment": {"mission_type": mission},
                },
                "ppo": {"max_steps_per_episode": 60},
            }
        env = SimpleNavEnv(cfg)
        env.set_difficulty(0.3)
        env.reset(seed=seed + ep)
        ep += 1

        done = False
        steps = 0
        while not done and steps < 30 and i < n_frames:
            rgb_t = env.render()
            depth = render_depth(env)
            label = _tree_ahead(env)

            # Exploratory action biased forward.
            action = np.array(
                [rng.uniform(0.6, env.max_speed), rng.uniform(-env.max_yaw, env.max_yaw)],
                dtype=np.float32,
            )
            _, _, done, _, _ = env.step(action)
            rgb_t1 = env.render()

            name = f"{i:06d}"
            _save_rgb(os.path.join(pic, "rgb_t", name + ".png"), rgb_t)
            _save_rgb(os.path.join(pic, "rgb_t1", name + ".png"), rgb_t1)
            np.save(os.path.join(pic, "depth_gt", name + ".npy"), depth)
            actions.append(action)

            split = "val" if (i % 5 == 0) else "train"
            cls = f"class_{label}"
            _save_rgb(os.path.join(haa, split, cls, name + ".png"), rgb_t)

            i += 1
            steps += 1

    np.save(os.path.join(pic, "actions.npy"), np.stack(actions))
    print(f"[generate_dataset] wrote {i} frames to {out_dir}")
    print(f"  PI-CMDR pairs : {pic}")
    print(f"  HAA-UQ images : {haa}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="simple_sim/data")
    p.add_argument("--frames", type=int, default=240)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--height", type=int, default=48)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--env-config", dest="env_config", default="",
                   help="YAML env config (camera+mission+spawn) to generate from")
    args = p.parse_args()
    generate(args.out, args.frames, args.width, args.height, args.seed, args.env_config)
