"""
Integration tests — full pipeline with a mocked AirSim environment.
These tests run WITHOUT a live UE4.27 connection.
Mark: not requires_airsim (default).
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch


# ──────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────
def make_mock_airsim_env():
    """Return a mock that behaves like a gym-style AirSimEnv."""
    env = MagicMock()
    H, W = 480, 640

    # reset() → (obs, info)
    obs = np.random.randint(0, 255, (H, W, 3), dtype=np.uint8)
    env.reset.return_value = (obs, {})

    # step(action) → (obs, reward, terminated, truncated, info)
    env.step.return_value = (
        np.random.randint(0, 255, (H, W, 3), dtype=np.uint8),
        0.5,
        False,
        False,
        {"distance_to_goal": 8.0, "min_obstacle_dist": 3.0},
    )
    env.observation_space = MagicMock()
    env.action_space = MagicMock()
    env.action_space.shape = (2,)
    return env


# ──────────────────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────────────────
class TestFullPerceptionPipeline:
    """CNN → HAA-UQ → LSTM → PI-CMDR → state tensor."""

    @pytest.fixture(autouse=True)
    def setup(self, device):
        from perception.cnn_encoder import CNNEncoder
        from perception.haauq import HAAUQ
        from perception.lstm_belief import LSTMBelief
        from perception.picmdr import PICMDR

        self.device = device
        self.cnn = CNNEncoder().to(device).eval()
        self.haauq = HAAUQ(embed_dim=256, num_heads=8).to(device).eval()
        self.lstm = LSTMBelief(input_dim=256, hidden_dim=512).to(device).eval()
        self.picmdr = PICMDR().to(device).eval()

    def _frame_tensor(self):
        return torch.rand(1, 3, 480, 640, device=self.device)

    def test_pipeline_outputs_state(self):
        """Full forward pass should produce a valid state tensor."""
        frame = self._frame_tensor()
        depth = torch.rand(1, 1, 480, 640, device=self.device) * 10.0
        action = torch.zeros(1, 2, device=self.device)
        frame_prev = self._frame_tensor()

        with torch.no_grad():
            # Stage 1: CNN
            tokens = self.cnn.extract_tokens(frame)  # (1, N, 256)
            # Stage 2: HAA-UQ
            Z, sigma = self.haauq(tokens)  # (1, N, 256), (1, N)
            # Stage 3: LSTM (use mean-pooled Z as sequence step)
            z_pooled = Z.mean(dim=1, keepdim=True)  # (1, 1, 256)
            h, _ = self.lstm(z_pooled)  # (1, 512)
            # Stage 4: PI-CMDR
            d_ref, C, c_bar, amb = self.picmdr(
                frame, frame_prev, action, depth)

        # Final state = [h, c_bar, amb] concatenated
        state = torch.cat([h, c_bar.view(1, 1), amb.view(1, 1)], dim=-1)
        assert state.ndim == 2
        assert not torch.isnan(state).any(), "Pipeline produced NaN state"

    def test_pipeline_batch_consistent(self):
        """Single and batched frames should produce consistent shapes."""
        f1 = self._frame_tensor()
        f2 = self._frame_tensor()
        d = torch.rand(1, 1, 480, 640, device=self.device) * 5.0
        a = torch.zeros(1, 2, device=self.device)

        with torch.no_grad():
            for frame in [f1, f2]:
                t = self.cnn.extract_tokens(frame)
                Z, sigma = self.haauq(t)
                assert Z.shape[0] == 1
                assert sigma.shape[0] == 1


class TestPPOWithMockEnv:
    """PPO agent + mocked env: rollout collection and one update step."""

    @pytest.fixture(autouse=True)
    def setup(self):
        from policy.ppo_agent import PPOAgent

        self.agent = PPOAgent(state_dim=512, action_dim=2)
        self.env = make_mock_airsim_env()

    def test_rollout_collection(self):
        """Collect 32 steps from mock env without error."""
        state = torch.rand(1, 512)
        transitions = []
        for _ in range(32):
            action, log_prob, value = self.agent.select_action(state)
            # Simulate env step
            obs, reward, terminated, truncated, info = self.env.step(
                action.squeeze().detach().numpy()
            )
            next_state = torch.rand(1, 512)
            transitions.append(
                (state, action, log_prob, reward, value, terminated or truncated)
            )
            state = next_state if not (
                terminated or truncated) else torch.rand(1, 512)

        assert len(transitions) == 32

    def test_update_after_rollout(self):
        """Agent update should run without error after a rollout."""
        T = 64
        states = torch.rand(T, 512)
        actions = torch.rand(T, 2)
        rewards = torch.rand(T)
        dones = torch.zeros(T).bool()
        log_probs = torch.rand(T) - 1.0
        values = torch.rand(T)

        next_value = torch.tensor([0.0])
        advantages = self.agent.compute_gae(rewards, values, dones, next_value)
        returns = advantages + values

        info = self.agent.update(
            states, actions, log_probs, returns, advantages)
        assert "actor_loss" in info
        assert "critic_loss" in info


class TestLPCAndPGETIntegration:
    """LPC + PGET running together in a simulated training loop."""

    def test_curriculum_adapts_over_episodes(self):
        from training.curriculum import LPCScheduler
        from training.pget import PGETController

        lpc = LPCScheduler(tau_low=0.3, tau_high=0.7,
                           alpha=0.05, kappa_init=0.5)
        pget = PGETController(
            truncation_thresh=0.8, belief_drift_weight=0.1, consecutive_K=5
        )

        kappas = []
        for ep in range(20):
            pget.reset()
            ep_ambiguities = []
            truncated = False

            for step in range(100):
                # Simulate increasing ambiguity over episode
                amb = min(0.1 + ep * 0.03 + step * 0.002, 1.0)
                drift = abs(np.random.randn() * 0.1)
                ep_ambiguities.append(amb)

                truncated = pget.step(ambiguity=amb, belief_drift=drift)
                if truncated:
                    break

            a_bar = lpc.aggregate_rollout(ep_ambiguities)
            lpc.update(a_bar)
            kappas.append(lpc.kappa)

        # Kappa should have changed over 20 episodes
        assert (
            len(set(round(k, 3) for k in kappas)) > 1
        ), "LPC kappa never changed over 20 episodes"
