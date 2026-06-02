"""
Unit tests for training/curriculum.py (LPC — Latent-Perception Curriculum)
Tests: kappa update direction, tau_low/tau_high bounds, alpha step size,
       kappa clamping, rollout aggregation.
"""

import numpy as np
import pytest

from training.curriculum import LPCScheduler


class TestLPCScheduler:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.lpc = LPCScheduler(
            tau_low=0.3,
            tau_high=0.7,
            alpha=0.05,
            kappa_min=0.0,
            kappa_max=1.0,
            kappa_init=0.5,
        )

    # ── Kappa update direction ────────────────────────────────
    def test_low_ambiguity_increases_difficulty(self):
        """A_bar < tau_low → drone is coping well → increase kappa."""
        kappa_before = self.lpc.kappa
        self.lpc.update(mean_ambiguity=0.1)  # well below tau_low
        assert (
            self.lpc.kappa > kappa_before
        ), "Low ambiguity should increase difficulty (kappa up)"

    def test_high_ambiguity_decreases_difficulty(self):
        """A_bar > tau_high → drone is confused → decrease kappa."""
        kappa_before = self.lpc.kappa
        self.lpc.update(mean_ambiguity=0.9)  # well above tau_high
        assert (
            self.lpc.kappa < kappa_before
        ), "High ambiguity should decrease difficulty (kappa down)"

    def test_mid_ambiguity_stable(self):
        """tau_low <= A_bar <= tau_high → kappa should not change."""
        kappa_before = self.lpc.kappa
        self.lpc.update(mean_ambiguity=0.5)  # inside band
        assert self.lpc.kappa == pytest.approx(kappa_before, abs=1e-6)

    # ── Clamping ──────────────────────────────────────────────
    def test_kappa_never_exceeds_max(self):
        lpc = LPCScheduler(kappa_init=0.99, alpha=0.1,
                           tau_low=0.3, tau_high=0.7)
        for _ in range(20):
            lpc.update(mean_ambiguity=0.0)  # always push kappa up
        assert lpc.kappa <= 1.0

    def test_kappa_never_below_min(self):
        lpc = LPCScheduler(kappa_init=0.01, alpha=0.1,
                           tau_low=0.3, tau_high=0.7)
        for _ in range(20):
            lpc.update(mean_ambiguity=1.0)  # always push kappa down
        assert lpc.kappa >= 0.0

    # ── Step size ─────────────────────────────────────────────
    def test_alpha_controls_step(self):
        lpc_fast = LPCScheduler(alpha=0.2, kappa_init=0.5,
                                tau_low=0.3, tau_high=0.7)
        lpc_slow = LPCScheduler(
            alpha=0.01, kappa_init=0.5, tau_low=0.3, tau_high=0.7)
        lpc_fast.update(0.1)
        lpc_slow.update(0.1)
        assert abs(lpc_fast.kappa - 0.5) > abs(lpc_slow.kappa - 0.5)

    # ── Aggregation ───────────────────────────────────────────
    def test_rollout_ambiguity_aggregation(self):
        """aggregate_rollout should correctly compute mean across episode."""
        sigma_list = [0.2, 0.4, 0.6, 0.8]  # per-step ambiguities
        a_bar = self.lpc.aggregate_rollout(sigma_list)
        assert a_bar == pytest.approx(np.mean(sigma_list), abs=1e-6)

    def test_empty_rollout_returns_zero(self):
        a_bar = self.lpc.aggregate_rollout([])
        assert a_bar == 0.0

    # ── State ─────────────────────────────────────────────────
    def test_get_set_kappa(self):
        self.lpc.kappa = 0.75
        assert self.lpc.kappa == pytest.approx(0.75)

    def test_repr_contains_kappa(self):
        assert "kappa" in repr(self.lpc).lower()
