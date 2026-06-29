"""
Analytic ground-truth depth renderer for SimpleNavEnv.

Produces a (H, W) metric depth map geometrically consistent with the env's RGB
render (same pinhole projection, same trunk/canopy billboards), so the sandbox
can generate (rgb, depth_gt) pairs for the PI-CMDR Stage-2 training script —
which expects real depth ground truth, exactly as the AirSim DepthPerspective
sensor would provide.
"""

import math

import numpy as np


def render_depth(env) -> np.ndarray:
    """Return a (H, W) float32 depth map (metres) for the env's current pose."""
    H, W = env.img_h, env.img_w
    horizon = int(H * 0.55)
    far = float(env.view_dist)
    depth = np.full((H, W), far, dtype=np.float32)

    # Ground plane (rows below the horizon): a horizontal camera sees nearer
    # ground toward the bottom of the image. depth = cam_height * f / (row-horizon).
    rows = np.arange(horizon, H, dtype=np.float32)
    dg = env.cam_height * env.focal_px / np.clip(rows - horizon, 1.0, None)
    depth[horizon:, :] = np.clip(dg, 0.5, far)[:, None]

    if len(env._active_obstacles) == 0:
        return depth

    rel = env._active_obstacles - env._pos
    rng_ = np.linalg.norm(rel, axis=1)
    bearing = np.array(
        [env._wrap(math.atan2(r[1], r[0]) - env._theta) for r in rel]
    )
    half_fov = env.fov / 2.0
    visible = (rng_ < env.view_dist) & (np.abs(bearing) < half_fov * 0.98)
    idx = np.where(visible)[0]
    idx = idx[np.argsort(-rng_[idx])]  # far first so near trees overwrite

    for i in idx:
        r = max(float(rng_[i]), 0.5)
        b = float(bearing[i])
        col = int(W / 2.0 + env.focal_px * math.tan(b))

        trunk_h = env.focal_px * env.tree_height / r
        trunk_w = max(env.focal_px * (2 * env.trunk_radius) / r, 1.0)
        canopy_w = env.focal_px * (2 * env.canopy_radius) / r
        canopy_h = env.focal_px * env.canopy_height / r

        base = horizon
        top = int(base - trunk_h)
        _fill(depth, top, base, int(col - trunk_w / 2), int(col + trunk_w / 2 + 1), r)
        _fill(
            depth,
            int(top - canopy_h),
            int(top + canopy_h * 0.4),
            int(col - canopy_w / 2),
            int(col + canopy_w / 2 + 1),
            r,
        )

    return depth


def _fill(buf, r0, r1, c0, c1, val):
    H, W = buf.shape
    r0, r1 = max(int(r0), 0), min(int(r1), H)
    c0, c1 = max(int(c0), 0), min(int(c1), W)
    if r1 > r0 and c1 > c0:
        buf[r0:r1, c0:c1] = val
