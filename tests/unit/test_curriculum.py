"""
Unit tests for training/curriculum.py
Compatible with current PEARL-Nav implementation.
"""

import numpy as np

from training.curriculum import LPCScheduler


class TestLPCScheduler:

    def setup_method(self):

        self.cfg = {
            "lpc": {
                "enabled": True,
                "tau_low": 0.3,
                "tau_high": 0.7,
                "alpha": 0.05,
                "kappa_min": 0.0,
                "kappa_max": 1.0,
                "kappa_init": 0.5,
                "lambda_d": 0.5,
            }
        }

        self.lpc = LPCScheduler(
            self.cfg
        )

    # --------------------------------------------------
    # Ambiguity
    # --------------------------------------------------

    def test_compute_ambiguity(self):

        A_t = self.lpc.compute_ambiguity(
            sigma_t_mean=0.4,
            C_bar=0.8,
        )

        expected = (
            0.4
            + 0.5 * (1.0 - 0.8)
        )

        assert np.isclose(
            A_t,
            expected,
        )

    # --------------------------------------------------
    # Record
    # --------------------------------------------------

    def test_record(self):

        self.lpc.record(0.3)

        assert len(
            self.lpc._history
        ) == 1

    # --------------------------------------------------
    # Increase Difficulty
    # --------------------------------------------------

    def test_low_ambiguity_increases_kappa(self):

        kappa_before = (
            self.lpc.kappa
        )

        self.lpc.record(0.1)
        self.lpc.record(0.2)

        self.lpc.step()

        assert (
            self.lpc.kappa
            > kappa_before
        )

    # --------------------------------------------------
    # Decrease Difficulty
    # --------------------------------------------------

    def test_high_ambiguity_decreases_kappa(self):

        kappa_before = (
            self.lpc.kappa
        )

        self.lpc.record(0.9)
        self.lpc.record(1.0)

        self.lpc.step()

        assert (
            self.lpc.kappa
            < kappa_before
        )

    # --------------------------------------------------
    # Stable Region
    # --------------------------------------------------

    def test_mid_ambiguity_keeps_kappa(self):

        kappa_before = (
            self.lpc.kappa
        )

        self.lpc.record(0.5)

        self.lpc.step()

        assert np.isclose(
            self.lpc.kappa,
            kappa_before,
        )

    # --------------------------------------------------
    # Kappa Max Clamp
    # --------------------------------------------------

    def test_kappa_max_clamp(self):

        cfg = {
            "lpc": {
                "kappa_init": 0.99,
                "alpha": 0.1,
                "tau_low": 0.3,
                "tau_high": 0.7,
                "kappa_max": 1.0,
            }
        }

        lpc = LPCScheduler(cfg)

        for _ in range(20):

            lpc.record(0.0)

            lpc.step()

        assert lpc.kappa <= 1.0

    # --------------------------------------------------
    # Kappa Min Clamp
    # --------------------------------------------------

    def test_kappa_min_clamp(self):

        cfg = {
            "lpc": {
                "kappa_init": 0.01,
                "alpha": 0.1,
                "tau_low": 0.3,
                "tau_high": 0.7,
                "kappa_min": 0.0,
            }
        }

        lpc = LPCScheduler(cfg)

        for _ in range(20):

            lpc.record(1.0)

            lpc.step()

        assert lpc.kappa >= 0.0

    # --------------------------------------------------
    # Empty History
    # --------------------------------------------------

    def test_empty_history(self):

        kappa_before = (
            self.lpc.kappa
        )

        kappa_after = (
            self.lpc.step()
        )

        assert (
            kappa_before
            == kappa_after
        )

    # --------------------------------------------------
    # Disabled Mode
    # --------------------------------------------------

    def test_disabled_scheduler(self):

        cfg = {
            "lpc": {
                "enabled": False
            }
        }

        lpc = LPCScheduler(cfg)

        lpc.record(1.0)

        kappa_before = (
            lpc.kappa
        )

        lpc.step()

        assert (
            lpc.kappa
            == kappa_before
        )

    # --------------------------------------------------
    # History Cleared
    # --------------------------------------------------

    def test_history_cleared_after_step(self):

        self.lpc.record(0.2)

        self.lpc.step()

        assert len(
            self.lpc._history
        ) == 0

    # --------------------------------------------------
    # Getter
    # --------------------------------------------------

    def test_get_kappa(self):

        assert np.isclose(
            self.lpc.get_kappa(),
            self.lpc.kappa,
        )

    # --------------------------------------------------
    # State Dict
    # --------------------------------------------------

    def test_state_dict(self):

        state = (
            self.lpc.state_dict()
        )

        assert "kappa" in state

    # --------------------------------------------------
    # Load State Dict
    # --------------------------------------------------

    def test_load_state_dict(self):

        self.lpc.load_state_dict(
            {"kappa": 0.8}
        )

        assert np.isclose(
            self.lpc.kappa,
            0.8,
        )

    # --------------------------------------------------
    # Multiple Rollouts
    # --------------------------------------------------

    def test_multiple_rollouts(self):

        for _ in range(10):

            self.lpc.record(0.2)

            kappa = self.lpc.step()

            assert np.isfinite(
                kappa
            )