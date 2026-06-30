"""
SimpleNavEnv — a lightweight, dependency-free oil-palm navigation simulator.

A pure NumPy 2D simulator that mirrors the AirSimEnv interface so the full
PEARL-Nav pipeline (perception -> belief -> policy -> reward) can be exercised
WITHOUT AirSim / Unreal Engine. The assets and dynamics follow the paper's
experimental configuration:

  Arena            : 50 m x 50 m bounded flight area
  Oil-palm tree    : height 6-8 m, trunk diameter 0.4-0.5 m,
                     canopy diameter 4-6 m, intra-row 5-6 m, inter-row 7-9 m
  Drone (Pavo Femto analog) : max forward speed 2.5 m/s, max yaw rate 120 deg/s,
                     monocular forward RGB camera, 90 deg FOV
  Missions         : basic_pollination (corridor), free_navigation (open),
                     complex (narrow, irregular)

It is meant for smoke-testing, debugging, and CI — not for reproducing paper
results, which require the high-fidelity AirSim environment.
"""

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from envs.reward import RewardCalculator


class SimpleNavEnv(gym.Env):
    """Gymnasium-compatible lightweight stand-in for AirSimEnv."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, cfg: dict = None):
        super().__init__()
        cfg = cfg or {}
        self.cfg = cfg
        a_cfg = cfg.get("configs", {})

        # ── Camera (paper: monocular RGB, 640x480, 90deg FOV) ───────────────
        cam = a_cfg.get("camera", {})
        self.img_w = cam.get("width", 160)  # smaller default for fast CPU tests
        self.img_h = cam.get("height", 120)
        self.fov = math.radians(cam.get("fov_degrees", 90))
        self.focal_px = (self.img_w / 2.0) / math.tan(self.fov / 2.0)

        # ── Drone limits (paper Table: Pavo Femto analog) ───────────────────
        drone = a_cfg.get("drone", {})
        self.max_speed = drone.get("max_forward_speed", 2.5)  # m/s
        self.max_yaw = drone.get("max_yaw_rate", 120.0) * math.pi / 180.0  # rad/s
        self.cam_height = abs(drone.get("hover_altitude", -2.5))  # m above ground
        self.dt = 0.1
        self.max_steps = cfg.get("ppo", {}).get("max_steps_per_episode", 400)

        # ── Oil-palm asset parameters (paper Table: tree config) ────────────
        env_cfg = a_cfg.get("environment", {})
        self.area = env_cfg.get("area_size", 50.0)  # 50 m x 50 m
        self.tree_height = 7.0  # 6-8 m
        self.trunk_radius = 0.225  # diameter 0.4-0.5 m
        self.canopy_radius = 2.5  # diameter 4-6 m
        self.canopy_height = 2.0  # vertical extent of fronds
        self.intra_row = 5.5  # tree spacing within a row (5-6 m)
        self.inter_row = 8.0  # row spacing between rows (7-9 m)
        self.corridor_halfwidth = env_cfg.get("corridor_halfwidth", 3.0)  # wall dist (m)
        self.lateral_bound = env_cfg.get("lateral_bound", 4.0)  # transparent fence (m)
        self.corridor_obstacle_spacing = env_cfg.get("corridor_obstacle_spacing", 4.0)
        self.view_dist = 25.0  # render / sensing range (m)
        self.wind_max = env_cfg.get("wind_speed_max", 5.0)  # m/s

        # ── Mission + spawn (paper: 3 scenarios) ────────────────────────────
        self.mission = env_cfg.get("mission_type", "free_navigation")
        spawns = env_cfg.get("spawn_positions", {})
        defaults = {
            "basic_pollination": {"start": [0.0, -20.0], "goal": [0.0, 20.0]},
            "free_navigation": {"start": [-18.0, -18.0], "goal": [18.0, 18.0]},
            "complex": {"start": [-18.0, -18.0], "goal": [18.0, 18.0]},
        }
        sp = spawns.get(self.mission, defaults.get(self.mission, defaults["free_navigation"]))
        self.start_pos = np.array(sp["start"][:2], dtype=np.float32)
        self.goal_pos = np.array(sp["goal"][:2], dtype=np.float32)

        self._kappa = 0.2
        self.reward_fn = RewardCalculator(cfg)
        self._row_dir = math.atan2(
            self.goal_pos[1] - self.start_pos[1],
            self.goal_pos[0] - self.start_pos[0],
        )

        self.observation_space = spaces.Box(
            low=0, high=255, shape=(self.img_h, self.img_w, 3), dtype=np.uint8
        )
        self.action_space = spaces.Box(
            low=np.array([-self.max_speed, -self.max_yaw], dtype=np.float32),
            high=np.array([self.max_speed, self.max_yaw], dtype=np.float32),
            dtype=np.float32,
        )

        self._obstacles = self._build_obstacles()

        # Episode state
        self._pos = self.start_pos.copy()
        self._theta = float(self._row_dir)
        self._step_count = 0
        self._prev_dist = None
        self._prev_omega = 0.0

    # ── Asset layout ─────────────────────────────────────────────────────
    def _build_obstacles(self) -> np.ndarray:
        """
        Plant trees in a grid aligned to the start->goal travel axis, then apply
        a per-mission layout:
          - free_navigation : full grid, agent weaves between trees
          - basic_pollination: a clear central corridor (rows on both sides)
          - complex          : narrower corridor with staggered intrusions
        Returns world-frame (x, y) trunk centers.
        """
        # Corridor SLALOM: obstacles randomized per episode (see reset /
        # _build_corridor_obstacles). This is just the initial default.
        if self.mission == "corridor":
            return self._build_corridor_obstacles(np.random.default_rng(0))

        # Travel frame: u along start->goal, v perpendicular.
        c, s = math.cos(self._row_dir), math.sin(self._row_dir)
        span = float(np.linalg.norm(self.goal_pos - self.start_pos)) + self.area
        half = self.area / 2.0 + 6.0

        us = np.arange(-self.intra_row, span, self.intra_row)
        vs = np.arange(-half, half, self.inter_row)

        mid = self.start_pos + 0.0  # u origin at start

        pts = []
        for v in vs:
            in_lane = abs(v) < self.inter_row * 0.75  # central corridor band
            for k, u in enumerate(us):
                if self.mission == "basic_pollination" and in_lane:
                    continue  # keep corridor clear
                if self.mission == "complex" and in_lane:
                    # narrow + staggered intrusions every 3rd tree
                    if k % 3 != 0:
                        continue
                # world = start + u*dir + v*perp
                x = mid[0] + u * c - v * s
                y = mid[1] + u * s + v * c
                pts.append((x, y))

        pts = np.array(pts, dtype=np.float32) if pts else np.zeros((0, 2), np.float32)

        # Carve small clearings around start and goal so they are reachable.
        for anchor in (self.start_pos, self.goal_pos):
            if len(pts):
                d = np.linalg.norm(pts - anchor, axis=1)
                pts = pts[d > 2.5]
        return pts

    def _to_world(self, u, v):
        c, s = math.cos(self._row_dir), math.sin(self._row_dir)
        return (self.start_pos[0] + u * c - v * s,
                self.start_pos[1] + u * s + v * c)

    def _build_corridor_obstacles(self, rng=None) -> np.ndarray:
        """
        FIXED corridor slalom: central obstacles at deterministic, alternating
        sides (weave right/left) spaced by corridor_obstacle_spacing, plus side
        reference rows just outside the transparent fence. One fixed course the
        vision policy learns to dodge (straight + dodge).
        """
        L = float(np.linalg.norm(self.goal_pos - self.start_pos))
        pts = []
        k = 0
        for u in np.arange(3.0, L - 2.0, self.corridor_obstacle_spacing):
            off = 2.0 if (k % 2 == 0) else -2.0
            pts.append(self._to_world(u, off))
            k += 1
        for u in np.arange(-3.0, L + 5.0, self.intra_row):
            for side in (5.5, -5.5):
                pts.append(self._to_world(u, side))
        return np.array(pts, dtype=np.float32)

    def _jittered_obstacles(self, rng: np.random.Generator) -> np.ndarray:
        """Position jitter (planting irregularity) grows with difficulty kappa."""
        if len(self._obstacles) == 0:
            return self._obstacles
        jitter = 0.6 * self._kappa
        return self._obstacles + rng.normal(
            0.0, jitter, self._obstacles.shape
        ).astype(np.float32)

    # ── Gymnasium interface ──────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._rng = np.random.default_rng(seed)
        if self.mission == "corridor":
            # Re-randomize obstacles every episode so the policy learns general
            # vision-based dodging rather than memorizing one fixed route.
            self._active_obstacles = self._build_corridor_obstacles(self._rng)
        else:
            self._active_obstacles = self._jittered_obstacles(self._rng)
        self._pos = self.start_pos.copy()
        self._theta = float(self._row_dir)
        self._step_count = 0
        self._prev_omega = 0.0
        self._prev_dist = float(np.linalg.norm(self._pos - self.goal_pos))
        return self._render(), {}

    def step(self, action: np.ndarray):
        assert len(action) == 2, "Action must be [v_x, omega_z]"
        v_x = float(np.clip(action[0], -self.max_speed, self.max_speed))
        omega_z = float(np.clip(action[1], -self.max_yaw, self.max_yaw))

        # Body-frame unicycle integration.
        self._theta = self._wrap(self._theta + omega_z * self.dt)
        self._pos = self._pos + np.array(
            [v_x * math.cos(self._theta), v_x * math.sin(self._theta)],
            dtype=np.float32,
        ) * self.dt

        # Wind disturbance (paper: 0-5 m/s) scaled by curriculum difficulty.
        if self._kappa > 0:
            gust = self.wind_max * self._kappa * 0.02
            self._pos = self._pos + self._rng.normal(0.0, gust, size=2).astype(
                np.float32
            )

        # Hard invisible side wall for the corridor: the drone CANNOT cross the
        # lateral bound — its position is clamped (slides along the wall). No
        # cross-and-reset; it must still go forward and dodge the obstacles.
        if self.mission == "corridor":
            self._clamp_to_corridor()

        self._step_count += 1
        d_curr = float(np.linalg.norm(self._pos - self.goal_pos))
        d_min = self._min_obstacle_dist()

        reward_dict = self.reward_fn.compute(
            d_prev=self._prev_dist,
            d_curr=d_curr,
            d_min=d_min,
            heading=self._theta,
            row_dir=self._row_dir,
            omega_t=omega_z,
            omega_prev=self._prev_omega,
            A_t=0.0,  # uncertainty term added by the training loop, as in AirSimEnv
            action_norm=float(np.linalg.norm(action)),
        )
        reward = reward_dict["total"]

        # Transparent lateral fence (corridor):
        #  - DENSE near-fence penalty: free to weave in the inner band, penalty
        #    ramps up only in the outer 40% as it approaches the fence (so it
        #    learns "avoid the edge" without forbidding the central dodging).
        #  - crossing the fence ends the episode (reset) with a terminal penalty.
        # Hard wall now clamps position, so the drone can't cross. Keep only a
        # gentle penalty for hugging the wall (encourages staying off the edge).
        out_corridor = False
        if self.mission == "corridor":
            lat = self._lateral_dev()
            margin = max(0.0, lat - 0.6 * self.lateral_bound)
            reward += -0.4 * (margin / (0.4 * self.lateral_bound))

        success = self.reward_fn.is_success(d_curr)
        collision = self.reward_fn.is_collision(d_min)
        out_of_bounds = bool(np.any(np.abs(self._pos) > self.area / 2.0 + 6.0))
        timeout = self._step_count >= self.max_steps

        done = bool(success or collision or timeout or out_of_bounds or out_corridor)
        # out_corridor is a penalized terminal (no value bootstrap), like collision.
        truncated = bool((timeout or out_of_bounds) and not (success or collision))

        self._prev_dist = d_curr
        self._prev_omega = omega_z

        info = {
            **reward_dict,
            "success": success,
            "collision": collision,
            "out_corridor": out_corridor,
            "d_goal": d_curr,
            "d_min": d_min,
            "step": self._step_count,
        }
        return self._render(), reward, done, truncated, info

    def render(self):
        return self._render()

    def close(self):
        pass

    def set_difficulty(self, kappa: float):
        self._kappa = float(np.clip(kappa, 0.0, 1.0))

    def set_corridor_level(self, level: float):
        """
        Curriculum control for the corridor: level 0 = short & 1 obstacle (easy),
        level 1 = long & many obstacles (hard). Updates start/goal length and
        obstacle spacing, then rebuilds the course.
        """
        level = float(np.clip(level, 0.0, 1.0))
        self.curriculum_level = level
        L = 8.0 + level * (48.0 - 8.0)          # corridor length 8 m .. 48 m
        half = L / 2.0
        self.start_pos = np.array([0.0, -half], dtype=np.float32)
        self.goal_pos = np.array([0.0, half], dtype=np.float32)
        self._row_dir = math.atan2(
            self.goal_pos[1] - self.start_pos[1], self.goal_pos[0] - self.start_pos[0]
        )
        n_obs = int(round(1 + level * 5))        # 1 .. 6 central obstacles
        self.corridor_obstacle_spacing = L / (n_obs + 1)
        # Episode length scales with corridor length so easy (short) levels end
        # quickly — success is close, fewer wasted wandering steps.
        self.max_steps = int(L / (self.max_speed * self.dt) * 1.8)
        self._obstacles = self._build_obstacles()

    # ── Internals ────────────────────────────────────────────────────────
    @staticmethod
    def _wrap(angle: float) -> float:
        return (angle + math.pi) % (2 * math.pi) - math.pi

    def _clamp_to_corridor(self):
        """Hard invisible side wall: clamp lateral position to +/- lateral_bound."""
        d = self.goal_pos - self.start_pos
        n = float(np.linalg.norm(d))
        if n < 1e-6:
            return
        dirv = d / n
        rel = self._pos - self.start_pos
        along = float(np.dot(rel, dirv))
        perp = rel - along * dirv
        latmag = float(np.linalg.norm(perp))
        if latmag > self.lateral_bound:
            perp = perp * (self.lateral_bound / latmag)
            self._pos = (self.start_pos + along * dirv + perp).astype(np.float32)

    def _lateral_dev(self) -> float:
        """Perpendicular distance of the drone from the start->goal centerline."""
        d = self.goal_pos - self.start_pos
        n = float(np.linalg.norm(d))
        if n < 1e-6:
            return 0.0
        dirv = d / n
        rel = self._pos - self.start_pos
        perp = rel - float(np.dot(rel, dirv)) * dirv
        return float(np.linalg.norm(perp))

    def _min_obstacle_dist(self) -> float:
        if len(self._active_obstacles) == 0:
            return self.view_dist
        d = np.linalg.norm(self._active_obstacles - self._pos, axis=1)
        return float(max(d.min() - self.trunk_radius, 0.0))

    def _render(self) -> np.ndarray:
        """Forward-facing pinhole render of oil-palm trunks + canopies (uint8)."""
        H, W = self.img_h, self.img_w
        horizon = int(H * 0.55)
        img = np.empty((H, W, 3), dtype=np.float32)
        # Sky (top) and ground (bottom).
        img[:horizon] = np.array([135, 170, 215], dtype=np.float32)  # sky
        img[horizon:] = np.array([95, 110, 70], dtype=np.float32)  # ground

        if len(self._active_obstacles) == 0:
            return img.clip(0, 255).astype(np.uint8)

        rel = self._active_obstacles - self._pos
        rng_ = np.linalg.norm(rel, axis=1)
        bearing = np.array(
            [self._wrap(math.atan2(r[1], r[0]) - self._theta) for r in rel]
        )

        half_fov = self.fov / 2.0
        visible = (rng_ < self.view_dist) & (np.abs(bearing) < half_fov * 0.98)
        idx = np.where(visible)[0]
        # Draw far trees first so nearer ones occlude them.
        idx = idx[np.argsort(-rng_[idx])]

        for i in idx:
            r = max(float(rng_[i]), 0.5)
            b = float(bearing[i])
            col = int(W / 2.0 + self.focal_px * math.tan(b))

            # Apparent sizes via pinhole projection (pixels = f * size / range).
            trunk_h = self.focal_px * self.tree_height / r
            trunk_w = max(self.focal_px * (2 * self.trunk_radius) / r, 1.0)
            canopy_w = self.focal_px * (2 * self.canopy_radius) / r
            canopy_h = self.focal_px * self.canopy_height / r

            shade = float(np.clip(1.0 - r / self.view_dist, 0.25, 1.0))

            # Trunk: base at horizon, extends upward.
            base = horizon
            top = int(base - trunk_h)
            c0, c1 = int(col - trunk_w / 2), int(col + trunk_w / 2 + 1)
            trunk_col = np.array([110, 75, 45], dtype=np.float32) * shade
            self._fill(img, top, base, c0, c1, trunk_col)

            # Canopy: green ellipse-ish blob above the trunk.
            cy = top
            ct, cb = int(cy - canopy_h), int(cy + canopy_h * 0.4)
            cc0, cc1 = int(col - canopy_w / 2), int(col + canopy_w / 2 + 1)
            canopy_col = np.array([40, 120, 45], dtype=np.float32) * shade
            self._fill(img, ct, cb, cc0, cc1, canopy_col)

        return img.clip(0, 255).astype(np.uint8)

    def _fill(self, img, r0, r1, c0, c1, color):
        H, W = img.shape[:2]
        r0, r1 = max(int(r0), 0), min(int(r1), H)
        c0, c1 = max(int(c0), 0), min(int(c1), W)
        if r1 > r0 and c1 > c0:
            img[r0:r1, c0:c1, :] = color
