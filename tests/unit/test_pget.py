"""
Unit tests for training/pget.py (Perception-Guided Episode Truncation)
Tests: Psi_t computation, truncation trigger, K-step streak, reset.
"""

import pytest
import torch

from training.pget import PGETController


class TestPGETController:
    TAU_CUT = 0.8
    BETA_H = 0.1
    K = 5

    @pytest.fixture(autouse=True)
    def setup(self):
        self.pget = PGETController(
            truncation_thresh=self.TAU_CUT,
            belief_drift_weight=self.BETA_H,
            consecutive_K=self.K,
        )

    # ── Psi_t formula ─────────────────────────────────────────
    def test_psi_formula(self):
        """Psi_t = A_t + beta_h * delta_h_t."""
        A_t = torch.tensor(0.6)
        dh_t = torch.tensor(0.5)
        psi = self.pget.compute_psi(A_t, dh_t)
        expected = 0.6 + self.BETA_H * 0.5
        assert psi.item() == pytest.approx(expected, abs=1e-5)

    def test_psi_nonnegative(self):
        A_t = torch.tensor(0.0)
        dh_t = torch.tensor(0.0)
        psi = self.pget.compute_psi(A_t, dh_t)
        assert psi.item() >= 0.0

    # ── Truncation trigger ────────────────────────────────────
    def test_no_truncation_below_threshold(self):
        """K steps of low Psi should never trigger truncation."""
        for _ in range(self.K + 2):
            should_cut = self.pget.step(ambiguity=0.1, belief_drift=0.0)
        assert not should_cut

    def test_truncation_triggers_after_K_steps(self):
        """K consecutive steps with Psi > tau_cut must trigger truncation."""
        # Psi = 0.85 > 0.8 with zero drift
        for i in range(self.K):
            result = self.pget.step(ambiguity=0.85, belief_drift=0.0)
            if i < self.K - 1:
                assert not result, f"Truncation fired too early at step {i}"
        assert result, "Truncation did not fire after K consecutive high-Psi steps"

    def test_streak_resets_on_low_psi(self):
        """Streak counter should reset when Psi drops below threshold."""
        # Build up K-1 high steps
        for _ in range(self.K - 1):
            self.pget.step(ambiguity=0.85, belief_drift=0.0)
        # One low step — should reset streak
        self.pget.step(ambiguity=0.1, belief_drift=0.0)
        # Now K-1 more high steps → should NOT truncate (counter reset)
        results = [
            self.pget.step(ambiguity=0.85, belief_drift=0.0) for _ in range(self.K - 1)
        ]
        assert not any(results), "Truncation fired despite streak reset"

    # ── Reset ─────────────────────────────────────────────────
    def test_reset_clears_counter(self):
        for _ in range(self.K):
            self.pget.step(ambiguity=0.85, belief_drift=0.0)
        self.pget.reset()
        assert self.pget.streak == 0, "reset() did not clear streak counter"

    def test_reset_allows_new_episode(self):
        """After reset, truncation should only fire after another K steps."""
        for _ in range(self.K):
            self.pget.step(ambiguity=0.85, belief_drift=0.0)
        self.pget.reset()
        for i in range(self.K):
            result = self.pget.step(ambiguity=0.85, belief_drift=0.0)
        assert result, "Truncation did not fire after full K steps in new episode"

    # ── Belief drift contribution ─────────────────────────────
    def test_belief_drift_increases_psi(self):
        psi_no_drift = self.pget.compute_psi(
            torch.tensor(0.5), torch.tensor(0.0))
        psi_with_drift = self.pget.compute_psi(
            torch.tensor(0.5), torch.tensor(2.0))
        assert psi_with_drift > psi_no_drift
