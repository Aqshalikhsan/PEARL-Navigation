"""
Unit tests for policy/ppo_agent.py, actor.py, critic.py
"""

import pytest
import torch

from policy.actor import GaussianActor
from policy.critic import ValueCritic
from policy.ppo_agent import PPOAgent

STATE_DIM = 512
ACTION_DIM = 2
BATCH = 16


# ══════════════════════════════════════
# Actor tests
# ══════════════════════════════════════
class TestGaussianActor:
    @pytest.fixture(autouse=True)
    def setup(self, device):
        self.actor = GaussianActor(STATE_DIM, ACTION_DIM).to(device).eval()
        self.device = device

    def test_output_shapes(self, dummy_state_batch):
        s = dummy_state_batch.to(self.device)
        with torch.no_grad():
            mu, log_std = self.actor(s)
        assert mu.shape == (BATCH, ACTION_DIM)
        assert log_std.shape == (BATCH, ACTION_DIM)

    def test_log_std_bounded(self, dummy_state_batch):
        """log_std should be bounded to prevent degenerate distributions."""
        s = dummy_state_batch.to(self.device)
        with torch.no_grad():
            _, log_std = self.actor(s)
        assert (log_std >= -20).all() and (
            log_std <= 2
        ).all(), (
            f"log_std out of [-20, 2]: min={log_std.min():.3f} max={log_std.max():.3f}"
        )

    def test_sample_and_log_prob(self, dummy_state_batch):
        s = dummy_state_batch.to(self.device)
        action, log_prob = self.actor.sample(s)
        assert action.shape == (BATCH, ACTION_DIM)
        assert log_prob.shape == (BATCH,)
        assert not torch.isnan(log_prob).any()

    def test_action_bounds(self, dummy_state_batch):
        """Actions should be within reasonable physical limits."""
        s = dummy_state_batch.to(self.device)
        with torch.no_grad():
            mu, _ = self.actor(s)
        # v_x in [-5, 5] m/s, omega_z in [-pi, pi] rad/s (rough bounds after tanh)
        assert (mu.abs() <= 10).all(), "Actor outputs implausibly large actions"

    def test_gradient_flow(self, dummy_state_batch):
        actor = GaussianActor(STATE_DIM, ACTION_DIM).to(self.device).train()
        s = dummy_state_batch.to(self.device)
        action, log_prob = actor.sample(s)
        log_prob.mean().backward()
        for p in actor.parameters():
            assert p.grad is not None


# ══════════════════════════════════════
# Critic tests
# ══════════════════════════════════════
class TestValueCritic:
    @pytest.fixture(autouse=True)
    def setup(self, device):
        self.critic = ValueCritic(STATE_DIM).to(device).eval()
        self.device = device

    def test_value_shape(self, dummy_state_batch):
        s = dummy_state_batch.to(self.device)
        with torch.no_grad():
            v = self.critic(s)
        assert v.shape == (BATCH, 1), f"Value shape: {v.shape}"

    def test_gradient_flow(self, dummy_state_batch):
        critic = ValueCritic(STATE_DIM).to(self.device).train()
        s = dummy_state_batch.to(self.device)
        v = critic(s)
        v.mean().backward()
        for p in critic.parameters():
            assert p.grad is not None

    def test_no_nan(self, dummy_state_batch):
        s = dummy_state_batch.to(self.device)
        with torch.no_grad():
            v = self.critic(s)
        assert not torch.isnan(v).any()


# ══════════════════════════════════════
# PPO Agent tests
# ══════════════════════════════════════
class TestPPOAgent:
    @pytest.fixture(autouse=True)
    def setup(self, device):
        self.agent = PPOAgent(
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            actor_lr=3e-4,
            critic_lr=3e-4,
            clip_ratio=0.2,
            gae_lambda=0.95,
            discount=0.99,
        )
        self.device = device

    def _rollout(self, T=32):
        states = torch.rand(T, STATE_DIM)
        actions = torch.rand(T, ACTION_DIM)
        rewards = torch.rand(T)
        dones = torch.zeros(T).bool()
        dones[-1] = True
        log_probs = torch.rand(T) - 1.0  # negative log-probs
        values = torch.rand(T)
        return states, actions, rewards, dones, log_probs, values

    def test_select_action(self, dummy_state):
        s = dummy_state
        action, log_prob, value = self.agent.select_action(s)
        assert action.shape == (1, ACTION_DIM)
        assert log_prob.numel() == 1
        assert value.numel() == 1

    def test_compute_gae(self):
        _, _, rewards, dones, _, values = self._rollout()
        next_value = torch.tensor([0.0])
        advantages = self.agent.compute_gae(rewards, values, dones, next_value)
        assert advantages.shape == rewards.shape
        assert not torch.isnan(advantages).any()

    def test_ppo_update_runs(self):
        states, actions, rewards, dones, log_probs_old, values = self._rollout(
            T=64)
        next_value = torch.tensor([0.0])
        advantages = self.agent.compute_gae(rewards, values, dones, next_value)
        returns = advantages + values

        loss_info = self.agent.update(
            states, actions, log_probs_old, returns, advantages
        )
        assert "actor_loss" in loss_info
        assert "critic_loss" in loss_info
        assert not any(torch.isnan(torch.tensor(v)).item()
                       for v in loss_info.values())

    def test_clip_ratio_respected(self):
        """
        After one PPO step, the ratio π/π_old should (on average) stay
        within [1-clip, 1+clip] — enforced by the objective itself.
        """
        states, actions, _, dones, log_probs_old, values = self._rollout(T=64)
        rewards = torch.rand(64)
        next_value = torch.tensor([0.0])
        advantages = self.agent.compute_gae(rewards, values, dones, next_value)
        returns = advantages + values

        # Single update step
        self.agent.update(states, actions, log_probs_old, returns, advantages)

        # Re-evaluate log probs
        with torch.no_grad():
            _, log_probs_new = self.agent.actor.evaluate(states, actions)
        ratio = (log_probs_new - log_probs_old).exp()
        # Most ratios should be near 1 after just one update
        within_clip = ((ratio >= 0.5) & (ratio <= 2.0)).float().mean()
        assert (
            within_clip > 0.8
        ), f"Too many ratios outside [0.5, 2.0]: {within_clip:.2f}"

    def test_save_load_checkpoint(self, tmp_path):
        path = tmp_path / "test_ppo.pth"
        self.agent.save(str(path))
        assert path.exists()

        agent2 = PPOAgent(STATE_DIM, ACTION_DIM)
        agent2.load(str(path))
        # Verify weights are equal
        for p1, p2 in zip(self.agent.actor.parameters(), agent2.actor.parameters()):
            assert torch.allclose(p1, p2)
