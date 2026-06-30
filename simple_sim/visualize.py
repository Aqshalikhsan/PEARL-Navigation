"""
Visualize a SimpleNavEnv episode: top-down map (trees / goal / drone + heading +
trajectory) side-by-side with the first-person camera (FPV). Writes an MP4 video
and a montage PNG so you can actually watch the drone move through the obstacle
field.

Controllers:
  greedy  (default) : go-to-goal with reactive obstacle avoidance (scripted) —
                      gives a clear visual of navigating between trees.
  policy            : use the real PEARLNavAgent (optionally --checkpoint).

Run:
    python simple_sim/visualize.py --mission complex
    python simple_sim/visualize.py --controller policy --checkpoint simple_sim/results/ppo/best_policy.pth
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from simple_sim.env import SimpleNavEnv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "simple_sim", "results")

MAP = 480  # top-down canvas size (px)


def greedy_avoid(env) -> np.ndarray:
    """Go-to-goal with simple reactive avoidance of frontal trees."""
    to_goal = env.goal_pos - env._pos
    desired = math.atan2(to_goal[1], to_goal[0])
    err = (desired - env._theta + math.pi) % (2 * math.pi) - math.pi

    if len(env._active_obstacles):
        rel = env._active_obstacles - env._pos
        rng = np.linalg.norm(rel, axis=1)
        bear = np.array([env._wrap(math.atan2(r[1], r[0]) - env._theta) for r in rel])
        frontal = (rng < 4.5) & (np.abs(bear) < math.radians(45))
        if np.any(frontal):
            j = np.where(frontal)[0][np.argmin(rng[frontal])]
            b = bear[j]
            turn = env.max_yaw if abs(b) < math.radians(6) else -np.sign(b) * env.max_yaw
            return np.array([env.max_speed * 0.45, float(turn)], dtype=np.float32)

    omega = float(np.clip(2.0 * err, -env.max_yaw, env.max_yaw))
    v = env.max_speed * (1.0 if abs(err) < 0.6 else 0.35)
    return np.array([v, omega], dtype=np.float32)


class _Policy:
    """Wraps the real PEARLNavAgent for the 'policy' controller."""

    def __init__(self, env, checkpoint, device, deterministic=True, seed=0,
                 sectors=0, sector_norm=8.0):
        import torch

        from perception.depth_nets.depthanything_wrapper import DepthAnythingWrapper
        from perception.picmdr import PICMDR
        from policy.ppo_agent import PEARLNavAgent

        self.torch = torch
        self.device = device
        self.deterministic = deterministic
        torch.manual_seed(seed)  # reproducible action sampling
        w, h = env.img_w, env.img_h
        cfg = {"policy": {"cnn_backbone": "resnet18", "cnn_pretrained": False,
                          "spatial_sectors": sectors, "sector_norm": sector_norm}}
        self.agent = PEARLNavAgent(cfg).to(device)
        dn = DepthAnythingWrapper(pretrained=False, target_h=h, target_w=w).to(device)
        self.agent.set_depth_net(
            PICMDR(dn, fx=w / 2, fy=w / 2, cx=w / 2, cy=h / 2, width=w, height=h).to(device)
        )
        if checkpoint and os.path.exists(checkpoint):
            ck = torch.load(checkpoint, map_location=device, weights_only=False)
            self.agent.load_state_dict(ck.get("model", ck), strict=False)
            print(f"[visualize] loaded {checkpoint}")
        self.agent.eval()
        self.hidden = None
        self.prev = torch.zeros(1, 2, device=device)
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __call__(self, env, obs):
        t = self.torch.from_numpy(obs).permute(2, 0, 1).float() / 255.0
        x = ((t - self.mean) / self.std).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            a, _, _, self.hidden, _ = self.agent.act(
                x, action_prev=self.prev, hidden=self.hidden,
                deterministic=self.deterministic,
            )
        self.prev = a.detach()
        return a.squeeze(0).cpu().numpy()


def _bounds(env):
    pts = [env.start_pos, env.goal_pos]
    if len(env._active_obstacles):
        pts.append(env._active_obstacles.min(0))
        pts.append(env._active_obstacles.max(0))
    arr = np.array(pts)
    lo = arr.min(0) - 4.0
    hi = arr.max(0) + 4.0
    span = max(hi - lo) + 1e-6
    return lo, span


def _w2p(p, lo, span):
    x = (p[0] - lo[0]) / span * (MAP - 1)
    y = (MAP - 1) - (p[1] - lo[1]) / span * (MAP - 1)  # flip y so +y is up
    return int(x), int(y)


def _iso(env, trail, lo, span, info):
    """Pseudo-3D isometric (oblique) view: trees as pole+canopy, elevated drone."""
    img = np.full((MAP, MAP, 3), 245, np.uint8)
    s = MAP / (span * 1.9)
    wc = lo + span / 2.0
    cx, cy = MAP / 2.0, MAP * 0.62

    def proj(wx, wy, wz=0.0):
        rx, ry = wx - wc[0], wy - wc[1]
        sx = cx + (rx - ry) * s * 0.87
        sy = cy + (rx + ry) * s * 0.5 - wz * s
        return int(sx), int(sy)

    # ground quad
    corners = [proj(lo[0], lo[1]), proj(lo[0] + span, lo[1]),
               proj(lo[0] + span, lo[1] + span), proj(lo[0], lo[1] + span)]
    cv2.fillPoly(img, [np.array(corners, np.int32)], (120, 150, 110))

    # depth-sorted trees (far first), drawn as trunk pole + canopy ball
    if len(env._active_obstacles):
        order = np.argsort(env._active_obstacles[:, 0] + env._active_obstacles[:, 1])
        for i in order:
            o = env._active_obstacles[i]
            base, top = proj(o[0], o[1], 0.0), proj(o[0], o[1], env.tree_height)
            cv2.line(img, base, top, (40, 60, 90), max(int(env.trunk_radius * s * 2), 2))
            cv2.circle(img, top, max(int(env.canopy_radius * s), 3), (55, 135, 55), -1)

    # trajectory on the ground
    if len(trail) > 1:
        pts = np.array([proj(p[0], p[1], 0.0) for p in trail], np.int32)
        cv2.polylines(img, [pts], False, (200, 80, 30), 2)

    # goal marker
    cv2.drawMarker(img, proj(*env.goal_pos, 0.0), (0, 160, 0), cv2.MARKER_TILTED_CROSS, 22, 3)

    # drone elevated with shadow pole + heading arrow
    dh = 1.5
    db, dt = proj(env._pos[0], env._pos[1], 0.0), proj(env._pos[0], env._pos[1], dh)
    cv2.line(img, db, dt, (170, 170, 170), 1)
    cv2.circle(img, dt, 6, (220, 40, 40), -1)
    ha = proj(env._pos[0] + 2.5 * math.cos(env._theta),
              env._pos[1] + 2.5 * math.sin(env._theta), dh)
    cv2.arrowedLine(img, dt, ha, (220, 40, 40), 2, tipLength=0.4)

    cv2.putText(img, f"pseudo-3D | {env.mission}", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1)
    cv2.putText(img, f"step {info['step']}  d_goal {info['d_goal']:.1f}m", (8, MAP - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1)
    return img


def _topdown(env, trail, lo, span, info):
    img = np.full((MAP, MAP, 3), 235, np.uint8)
    # Real no-go radius at flight altitude: collision fires when distance to the
    # trunk center < trunk_radius + d_collision (the drone flies UNDER the canopy,
    # so only the trunk blocks it). Draw that solid red disc as the true obstacle,
    # with the leaf canopy as a faint outline for context only.
    d_coll = getattr(env.reward_fn, "d_collision", 0.5)
    no_go = env.trunk_radius + d_coll
    for o in env._active_obstacles:
        c = _w2p(o, lo, span)
        # faint canopy outline (above flight height — not a collision body)
        cv2.circle(img, c, max(int(env.canopy_radius / span * MAP), 2), (170, 205, 170), 1)
        # solid no-go collision disc at flight altitude (trunk + safety)
        cv2.circle(img, c, max(int(no_go / span * MAP), 2), (70, 90, 200), -1)
        cv2.circle(img, c, max(int(env.trunk_radius / span * MAP), 1), (40, 50, 110), -1)
    # goal
    g = _w2p(env.goal_pos, lo, span)
    cv2.drawMarker(img, g, (0, 160, 0), cv2.MARKER_TILTED_CROSS, 22, 3)
    cv2.circle(img, g, max(int(env.reward_fn.goal_radius / span * MAP), 3), (0, 160, 0), 1)
    # trajectory
    if len(trail) > 1:
        pts = np.array([_w2p(p, lo, span) for p in trail], np.int32)
        cv2.polylines(img, [pts], False, (200, 80, 30), 2)
    # drone (triangle pointing along heading)
    d = _w2p(env._pos, lo, span)
    th = env._theta
    tip = (int(d[0] + 12 * math.cos(th)), int(d[1] - 12 * math.sin(th)))
    l = (int(d[0] + 8 * math.cos(th + 2.5)), int(d[1] - 8 * math.sin(th + 2.5)))
    r = (int(d[0] + 8 * math.cos(th - 2.5)), int(d[1] - 8 * math.sin(th - 2.5)))
    cv2.fillPoly(img, [np.array([tip, l, r], np.int32)], (220, 40, 40))
    # overlay text
    cv2.putText(img, f"mission: {env.mission}", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1)
    cv2.putText(img, f"step {info['step']}  d_goal {info['d_goal']:.1f}m", (8, MAP - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1)
    return img


def run(args):
    if args.env_config and os.path.exists(args.env_config):
        # Use the exact env (camera + spawns) the policy was trained on.
        import yaml

        with open(args.env_config) as f:
            sim_cfg = yaml.safe_load(f)
        sim_cfg.setdefault("environment", {})["mission_type"] = args.mission
        cfg = {"configs": sim_cfg, "ppo": {"max_steps_per_episode": args.steps}}
    else:
        cfg = {
            "configs": {
                "camera": {"width": 160, "height": 120, "fov_degrees": 90},
                "environment": {"mission_type": args.mission},
            },
            "ppo": {"max_steps_per_episode": args.steps},
        }
    env = SimpleNavEnv(cfg)
    env.set_difficulty(args.kappa)
    # Match the curriculum length/obstacles the policy was trained on (e.g. 16 m).
    if args.corridor_level >= 0.0 and hasattr(env, "set_corridor_level"):
        env.set_corridor_level(args.corridor_level)
    obs, _ = env.reset(seed=args.seed)
    lo, span = _bounds(env)
    map_fn = _iso if args.map == "iso" else _topdown

    controller = None
    if args.controller == "policy":
        import torch

        controller = _Policy(env, args.checkpoint, torch.device("cpu"),
                             deterministic=not args.stochastic, seed=args.seed,
                             sectors=args.sectors, sector_norm=args.sector_norm)

    os.makedirs(RESULTS, exist_ok=True)
    out_mp4 = os.path.join(RESULTS, f"nav_{args.mission}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(out_mp4, fourcc, args.fps, (MAP + MAP, MAP))

    trail = [env._pos.copy()]
    frames = []
    info = {"step": 0, "d_goal": float(np.linalg.norm(env._pos - env.goal_pos))}
    done = False
    while not done:
        action = controller(env, obs) if controller else greedy_avoid(env)
        td = map_fn(env, trail, lo, span, info)
        fpv = cv2.resize(
            cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR), (MAP, MAP),
            interpolation=cv2.INTER_NEAREST,
        )
        cv2.putText(fpv, "FPV camera", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        combo = np.hstack([td, fpv])
        vw.write(combo)
        frames.append(combo)

        obs, r, done, trunc, info = env.step(action)
        trail.append(env._pos.copy())

    # final frame with outcome
    outcome = ("SUCCESS" if info.get("success") else
               "COLLISION" if info.get("collision") else "TIMEOUT")
    td = map_fn(env, trail, lo, span, info)
    cv2.putText(td, outcome, (MAP // 2 - 60, MAP // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 200), 3)
    fpv = cv2.resize(cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR), (MAP, MAP),
                     interpolation=cv2.INTER_NEAREST)
    combo = np.hstack([td, fpv])
    for _ in range(int(args.fps)):  # hold last frame ~1s
        vw.write(combo)
    frames.append(combo)
    vw.release()

    # montage of 6 evenly-spaced frames
    idx = np.linspace(0, len(frames) - 1, 6).astype(int)
    sel = [cv2.resize(frames[i], (MAP, MAP // 2)) for i in idx]
    montage = np.vstack([np.hstack(sel[0:3]), np.hstack(sel[3:6])])
    out_png = os.path.join(RESULTS, f"nav_{args.mission}_montage.png")
    cv2.imwrite(out_png, montage)

    print(f"[visualize] outcome={outcome} steps={info['step']}")
    print(f"[visualize] video   : {out_mp4}")
    print(f"[visualize] montage : {out_png}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mission", default="complex",
                   choices=["free_navigation", "basic_pollination", "complex", "corridor"])
    p.add_argument("--controller", default="greedy", choices=["greedy", "policy"])
    p.add_argument("--map", default="topdown", choices=["iso", "topdown"],
                   help="topdown = flat map (default, easiest to read); iso = pseudo-3D")
    p.add_argument("--checkpoint", default="")
    p.add_argument("--env-config", dest="env_config", default="",
                   help="YAML with camera+spawns (match the policy's training env)")
    p.add_argument("--stochastic", action="store_true",
                   help="sample actions (matches training) instead of using the mean")
    p.add_argument("--sectors", type=int, default=0,
                   help="spatial depth sectors fed to the policy (must match the checkpoint; 3 for curr16)")
    p.add_argument("--sector-norm", dest="sector_norm", type=float, default=8.0)
    p.add_argument("--corridor-level", dest="corridor_level", type=float, default=-1.0,
                   help="curriculum level 0..1 for corridor (0.2 = 16 m / 2 obstacles); -1 = config default")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--kappa", type=float, default=0.3)
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    run(args)
