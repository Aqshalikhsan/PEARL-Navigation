"""
AirSim Environment Wrapper — Gym-compatible interface for PEARL-Nav.

Connects to UE4.27 + AirSim, provides:
  - step(action) → obs, reward, done, info
  - reset()      → obs
  - Monocular RGB image observations (640×480)
  - Curriculum difficulty control via set_difficulty(kappa)
"""

import math
import time

import cv2
import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces

try:
    import airsim

    AIRSIM_AVAILABLE = True
except ImportError:
    AIRSIM_AVAILABLE = False
    print("[AirSimEnv] WARNING: airsim not installed — mock mode active.")

from envs.reward import RewardCalculator


class AirSimEnv(gym.Env):
    """
    Gymnasium-compatible AirSim UAV environment for PEARL-Nav.
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        a_cfg = cfg.get("configs", {})  # loaded airsim config dict
        self.a_cfg = a_cfg

        # Camera params
        self.img_w = a_cfg.get("camera", {}).get("width", 640)
        self.img_h = a_cfg.get("camera", {}).get("height", 480)
        self.cam = a_cfg.get("camera", {}).get("name", "front_center")
        self.vehicle = a_cfg.get("connection", {}).get("vehicle_name", "PearNav_Drone")

        # Flight params
        drone_cfg = a_cfg.get("drone", {})
        self.hover_alt = drone_cfg.get("hover_altitude", -2.5)
        self.max_speed = drone_cfg.get("max_forward_speed", 2.5)
        self.max_yaw = drone_cfg.get("max_yaw_rate", 120.0) * math.pi / 180.0
        self.max_steps = cfg.get("ppo", {}).get("max_steps_per_episode", 800)

        # Mission config
        self.mission = a_cfg.get("environment", {}).get(
            "mission_type", "free_navigation"
        )
        spawns = a_cfg.get("environment", {}).get("spawn_positions", {})
        sp = spawns.get(self.mission, {"start": [0, 0, -2.5], "goal": [0, 40, -2.5]})
        self.start_pos = np.array(sp["start"], dtype=np.float32)
        self.goal_pos = np.array(sp["goal"], dtype=np.float32)

        # Curriculum difficulty (kappa in [0,1])
        self._kappa = 0.2

        # Reward calculator
        self.reward_fn = RewardCalculator(cfg)

        # Observation + action spaces
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(self.img_h, self.img_w, 3), dtype=np.uint8
        )
        self.action_space = spaces.Box(
            low=np.array([-self.max_speed, -self.max_yaw], dtype=np.float32),
            high=np.array([self.max_speed, self.max_yaw], dtype=np.float32),
            dtype=np.float32,
        )

        # Internal state
        self._step_count = 0
        self._prev_dist = None
        self._prev_omega = 0.0
        self._prev_pos = None
        self._row_dir = 0.0  # dominant row direction (radians)

        # Connect to AirSim
        self.client = None
        if AIRSIM_AVAILABLE:
            self._connect()

    def _connect(self):
        conn = self.a_cfg.get("connection", {})
        host = conn.get("host", "127.0.0.1")
        port = conn.get("port", 41451)
        try:
            self.client = airsim.MultirotorClient(ip=host, port=port)
            self.client.confirmConnection()
            self.client.enableApiControl(True, self.vehicle)
            self.client.armDisarm(True, self.vehicle)
            print(f"[AirSimEnv] Connected to {host}:{port}")
        except Exception as e:
            print(f"[AirSimEnv] Connection failed: {e} — running in mock mode.")
            self.client = None

    # ── Gymnasium interface ──────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._step_count = 0
        self._prev_omega = 0.0

        if self.client:
            self.client.reset()
            self.client.enableApiControl(True, self.vehicle)
            self.client.armDisarm(True, self.vehicle)
            self.client.takeoffAsync(vehicle_name=self.vehicle).join()

            # Teleport to start position
            x, y, z = self.start_pos
            pose = airsim.Pose(airsim.Vector3r(x, y, z), airsim.Quaternionr(0, 0, 0, 1))
            self.client.simSetVehiclePose(
                pose, ignore_collision=True, vehicle_name=self.vehicle
            )
            time.sleep(0.3)

            # Apply wind based on kappa
            self._set_wind()

        pos = self._get_position()
        self._prev_pos = pos.copy()
        self._prev_dist = np.linalg.norm(pos[:2] - self.goal_pos[:2])

        obs = self._get_obs()
        return obs, {}

    def step(self, action: np.ndarray):
        assert len(action) == 2, "Action must be [v_x, omega_z]"
        v_x = float(np.clip(action[0], -self.max_speed, self.max_speed))
        omega_z = float(np.clip(action[1], -self.max_yaw, self.max_yaw))

        # Send control to AirSim
        if self.client:
            yaw_rate_deg = math.degrees(omega_z)
            # Body-frame forward velocity so v_x follows the drone heading.
            # World-frame moveByVelocityAsync would always push along world +X
            # regardless of yaw, which breaks heading-dependent navigation and
            # is inconsistent with the body-frame motion model in PI-CMDR.
            self.client.moveByVelocityBodyFrameAsync(
                v_x,
                0,
                0,
                duration=0.1,
                yaw_mode=airsim.YawMode(is_rate=True, yaw_or_rate=yaw_rate_deg),
                vehicle_name=self.vehicle,
            ).join()

        self._step_count += 1
        pos = self._get_position()
        d_min = self._get_min_obstacle_dist()
        heading = self._get_heading()
        d_curr = np.linalg.norm(pos[:2] - self.goal_pos[:2])

        reward_dict = self.reward_fn.compute(
            d_prev=self._prev_dist,
            d_curr=d_curr,
            d_min=d_min,
            heading=heading,
            row_dir=self._row_dir,
            omega_t=omega_z,
            omega_prev=self._prev_omega,
            A_t=0.0,  # updated externally by training loop
            action_norm=float(np.linalg.norm(action)),
        )
        reward = reward_dict["total"]

        success = self.reward_fn.is_success(d_curr)
        collision = self.reward_fn.is_collision(d_min)
        timeout = self._step_count >= self.max_steps

        done = success or collision or timeout
        truncated = timeout and not (success or collision)

        self._prev_dist = d_curr
        self._prev_omega = omega_z
        self._prev_pos = pos.copy()

        obs = self._get_obs()
        info = {
            **reward_dict,
            "success": success,
            "collision": collision,
            "d_goal": d_curr,
            "d_min": d_min,
            "step": self._step_count,
        }
        return obs, reward, done, truncated, info

    def render(self):
        return self._get_obs()

    def close(self):
        if self.client:
            self.client.armDisarm(False, self.vehicle)
            self.client.enableApiControl(False, self.vehicle)

    # ── Internal helpers ─────────────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        """Capture monocular RGB frame (H, W, 3) uint8."""
        if self.client:
            responses = self.client.simGetImages(
                [airsim.ImageRequest(self.cam, airsim.ImageType.Scene, False, False)],
                vehicle_name=self.vehicle,
            )
            if responses and len(responses[0].image_data_uint8) > 0:
                img = np.frombuffer(responses[0].image_data_uint8, dtype=np.uint8)
                img = img.reshape(self.img_h, self.img_w, 3)
                return img
        # Fallback: random noise
        return np.random.randint(0, 255, (self.img_h, self.img_w, 3), dtype=np.uint8)

    def _get_obs_and_depth(self):
        """Return (rgb, depth) pair — used for PI-CMDR training data collection."""
        if self.client:
            responses = self.client.simGetImages(
                [
                    airsim.ImageRequest(self.cam, airsim.ImageType.Scene, False, False),
                    airsim.ImageRequest(
                        self.cam, airsim.ImageType.DepthPerspective, True, False
                    ),
                ],
                vehicle_name=self.vehicle,
            )
            if len(responses) == 2:
                rgb = np.frombuffer(
                    responses[0].image_data_uint8, dtype=np.uint8
                ).reshape(self.img_h, self.img_w, 3)
                depth = airsim.list_to_2d_float_array(
                    responses[1].image_data_float, self.img_w, self.img_h
                )
                return rgb, depth
        return self._get_obs(), np.ones((self.img_h, self.img_w), np.float32)

    def _get_position(self) -> np.ndarray:
        if self.client:
            state = self.client.getMultirotorState(vehicle_name=self.vehicle)
            pos = state.kinematics_estimated.position
            return np.array([pos.x_val, pos.y_val, pos.z_val], np.float32)
        return self.start_pos.copy()

    def _get_heading(self) -> float:
        if self.client:
            state = self.client.getMultirotorState(vehicle_name=self.vehicle)
            q = state.kinematics_estimated.orientation
            # Yaw from quaternion
            siny = 2.0 * (q.w_val * q.z_val + q.x_val * q.y_val)
            cosy = 1.0 - 2.0 * (q.y_val**2 + q.z_val**2)
            return math.atan2(siny, cosy)
        return 0.0

    def _get_min_obstacle_dist(self) -> float:
        if self.client:
            try:
                dist_info = self.client.getDistanceSensorData(
                    distance_sensor_name="Distance", vehicle_name=self.vehicle
                )
                return max(dist_info.distance, 0.1)
            except Exception as e:
                # Sensor not defined in settings.json — warn once and fall back
                # to a safe clearance instead of crashing the rollout.
                if not getattr(self, "_warned_distance_sensor", False):
                    print(
                        "[AirSimEnv] Distance sensor 'Distance' unavailable "
                        f"({e}); using default clearance. Add it to settings.json."
                    )
                    self._warned_distance_sensor = True
                return 5.0
        return 5.0  # mock: far from obstacles

    def _set_wind(self):
        """Apply wind magnitude based on curriculum kappa."""
        if self.client:
            env_cfg = self.a_cfg.get("environment", {})
            w_max = env_cfg.get("wind_speed_max", 5.0)
            w_speed = w_max * self._kappa
            w_dir = np.random.uniform(-math.pi, math.pi)
            wind_vec = airsim.Vector3r(
                w_speed * math.cos(w_dir), w_speed * math.sin(w_dir), 0.0
            )
            self.client.simSetWind(wind_vec)

    def set_difficulty(self, kappa: float):
        """Called by LPC to adjust environment complexity."""
        self._kappa = float(np.clip(kappa, 0.0, 1.0))
