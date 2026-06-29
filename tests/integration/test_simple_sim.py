"""
Integration tests for the lightweight SimpleNavEnv (no AirSim required).

Validates the simulator dynamics/termination and that synthetic observations
flow through the perception -> belief -> policy stack.
"""

import math

import numpy as np
import torch

from simple_sim.env import SimpleNavEnv


def _cfg(w=64, h=48, max_steps=400):
    return {
        "configs": {"camera": {"width": w, "height": h}},
        "ppo": {"max_steps_per_episode": max_steps},
    }


class TestSimpleNavEnvDynamics:
    def test_reset_obs_shape(self):
        env = SimpleNavEnv(_cfg())
        obs, info = env.reset(seed=0)
        assert obs.shape == (48, 64, 3)
        assert obs.dtype == np.uint8

    def test_body_frame_forward_motion(self):
        """v_x>0 facing +x moves +x, not sideways (body-frame kinematics)."""
        env = SimpleNavEnv(_cfg())
        env._obstacles = np.zeros((0, 2), dtype=np.float32)
        env.reset(seed=0)
        env.set_difficulty(0.0)  # no wind → deterministic motion
        env._theta = 0.0  # face +x
        start = env._pos.copy()
        env.step(np.array([2.0, 0.0], dtype=np.float32))
        assert env._pos[0] > start[0] + 0.1
        assert abs(env._pos[1] - start[1]) < 1e-3

    def test_yaw_changes_heading(self):
        env = SimpleNavEnv(_cfg())
        env.reset(seed=0)
        env._theta = 0.0
        env.step(np.array([0.0, 1.0], dtype=np.float32))
        assert abs(env._theta - 0.1) < 1e-4  # omega*dt = 1.0*0.1

    def test_greedy_reaches_goal_obstacle_free(self):
        env = SimpleNavEnv(_cfg(max_steps=600))
        env._obstacles = np.zeros((0, 2), dtype=np.float32)
        obs, _ = env.reset(seed=0)
        done = False
        info = {}
        while not done:
            to_goal = env.goal_pos - env._pos
            desired = math.atan2(to_goal[1], to_goal[0])
            err = (desired - env._theta + math.pi) % (2 * math.pi) - math.pi
            action = np.array(
                [env.max_speed, float(np.clip(2.0 * err, -env.max_yaw, env.max_yaw))],
                dtype=np.float32,
            )
            obs, r, done, trunc, info = env.step(action)
        assert info["success"] is True

    def test_collision_detected(self):
        env = SimpleNavEnv(_cfg())
        env.reset(seed=0)
        # Single obstacle directly ahead; drive into it.
        env._theta = 0.0
        env._active_obstacles = np.array(
            [[env._pos[0] + 1.0, env._pos[1]]], dtype=np.float32
        )
        collided = False
        for _ in range(20):
            obs, r, done, trunc, info = env.step(np.array([2.0, 0.0], np.float32))
            if info["collision"]:
                collided = True
                break
        assert collided

    def test_progress_reward_positive_toward_goal(self):
        env = SimpleNavEnv(_cfg())
        env._obstacles = np.zeros((0, 2), dtype=np.float32)
        env.reset(seed=0)
        env.set_difficulty(0.0)  # no wind → deterministic motion
        to_goal = env.goal_pos - env._pos
        env._theta = math.atan2(to_goal[1], to_goal[0])
        obs, r, done, trunc, info = env.step(np.array([env.max_speed, 0.0], np.float32))
        assert info["progress"] > 0

    def test_set_difficulty_clamped(self):
        env = SimpleNavEnv(_cfg())
        env.set_difficulty(5.0)
        assert env._kappa == 1.0
        env.set_difficulty(-1.0)
        assert env._kappa == 0.0


class TestSimpleNavEnvPipeline:
    def test_perception_policy_on_rendered_obs(self):
        from perception.cnn_encoder import CNNEncoder
        from perception.haauq import HAAUQ
        from perception.lstm_belief import LSTMBelief
        from perception.picmdr import PICMDR
        from policy.actor import Actor

        class _DepthNet(torch.nn.Module):
            def forward(self, x):
                b, _, h, w = x.shape
                return torch.ones(b, 1, h, w)

        env = SimpleNavEnv(_cfg())
        cnn = CNNEncoder("resnet18", pretrained=False, embed_dim=256, num_scales=3).eval()
        haauq = HAAUQ(embed_dim=256, num_heads=8, num_layers=2, num_scales=3).eval()
        lstm = LSTMBelief(embed_dim=256, depth_dim=64, latent_dim=256, lstm_hidden=256).eval()
        picmdr = PICMDR(depth_net=_DepthNet(), width=64, height=48).eval()
        actor = Actor(256).eval()

        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

        obs, _ = env.reset(seed=0)
        hidden = None
        with torch.no_grad():
            for _ in range(3):
                x = torch.from_numpy(obs).permute(2, 0, 1).float() / 255.0
                x = ((x - mean) / std).unsqueeze(0)
                feats = cnn(x)
                Z_t, sigma_t, _ = haauq(feats)
                _, _, _, _, d_t, _ = picmdr(x)
                s_t, hidden, delta_h = lstm(Z_t, d_t, sigma_t, hidden)
                action, log_prob, _ = actor.get_action(s_t, deterministic=True)
                obs, r, done, trunc, info = env.step(action.squeeze(0).numpy())

        assert s_t.shape == (1, 256)
        assert torch.isfinite(s_t).all()
        assert action.shape == (1, 2)
        assert torch.isfinite(action).all()
