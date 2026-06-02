"""
Unit tests for envs/reward.py
Compatible with current PEARL-Nav implementation.
"""

import numpy as np

from envs.reward import RewardCalculator


class TestRewardCalculator:

    def setup_method(self):

        self.cfg = {
            "reward": {
                "lambda_p": 1.0,
                "lambda_c": 5.0,
                "lambda_s": 0.5,
                "lambda_a": 0.3,
                "lambda_omega": 0.1,
                "lambda_u": 0.2,
                "d_collision": 0.5,
                "d_safety": 1.5,
                "sigma_s": 0.5,
                "goal_radius": 1.0,
            }
        }

        self.reward = RewardCalculator(
            self.cfg
        )

    # --------------------------------------------------
    # Progress
    # --------------------------------------------------

    def test_progress_positive(self):

        r = self.reward.progress(
            d_prev=10.0,
            d_curr=8.0,
        )

        assert r > 0

    def test_progress_negative(self):

        r = self.reward.progress(
            d_prev=8.0,
            d_curr=10.0,
        )

        assert r < 0

    # --------------------------------------------------
    # Collision
    # --------------------------------------------------

    def test_collision_penalty(self):

        r = self.reward.collision(
            d_min=0.2
        )

        assert r == -5.0

    def test_no_collision_penalty(self):

        r = self.reward.collision(
            d_min=2.0
        )

        assert r == 0.0

    # --------------------------------------------------
    # Safety
    # --------------------------------------------------

    def test_safety_output(self):

        r = self.reward.safety(
            d_min=2.0
        )

        assert np.isfinite(r)

    # --------------------------------------------------
    # Alignment
    # --------------------------------------------------

    def test_alignment_perfect(self):

        r = self.reward.alignment(
            heading=0.0,
            row_dir=0.0,
        )

        assert np.isclose(
            r,
            self.reward.lambda_a,
            atol=1e-4,
        )

    def test_alignment_opposite(self):

        r = self.reward.alignment(
            heading=0.0,
            row_dir=np.pi,
        )

        assert r < 0

    # --------------------------------------------------
    # Smoothness
    # --------------------------------------------------

    def test_smoothness_zero(self):

        r = self.reward.smoothness(
            omega_t=0.5,
            omega_prev=0.5,
        )

        assert np.isclose(
            r,
            0.0,
            atol=1e-6,
        )

    def test_smoothness_penalty(self):

        r = self.reward.smoothness(
            omega_t=1.0,
            omega_prev=0.0,
        )

        assert r < 0

    # --------------------------------------------------
    # Uncertainty
    # --------------------------------------------------

    def test_uncertainty_penalty(self):

        r = self.reward.uncertainty_reg(
            A_t=0.8,
            action_norm=2.0,
        )

        assert r < 0

    # --------------------------------------------------
    # Composite Reward
    # --------------------------------------------------

    def test_compute_returns_dict(self):

        result = self.reward.compute(
            d_prev=10.0,
            d_curr=9.0,
            d_min=2.0,
            heading=0.0,
            row_dir=0.0,
            omega_t=0.0,
            omega_prev=0.0,
            A_t=0.2,
            action_norm=1.0,
        )

        assert isinstance(
            result,
            dict,
        )

    def test_compute_contains_keys(self):

        result = self.reward.compute(
            d_prev=10.0,
            d_curr=9.0,
            d_min=2.0,
            heading=0.0,
            row_dir=0.0,
            omega_t=0.0,
            omega_prev=0.0,
            A_t=0.2,
            action_norm=1.0,
        )

        expected = {
            "total",
            "progress",
            "collision",
            "safety",
            "align",
            "smooth",
            "uncertainty",
        }

        assert expected.issubset(
            result.keys()
        )

    def test_compute_values_finite(self):

        result = self.reward.compute(
            d_prev=10.0,
            d_curr=9.0,
            d_min=2.0,
            heading=0.0,
            row_dir=0.0,
            omega_t=0.0,
            omega_prev=0.0,
            A_t=0.2,
            action_norm=1.0,
        )

        for value in result.values():

            assert np.isfinite(value)

    # --------------------------------------------------
    # Success / Collision Flags
    # --------------------------------------------------

    def test_success_true(self):

        assert self.reward.is_success(
            0.5
        )

    def test_success_false(self):

        assert not self.reward.is_success(
            2.0
        )

    def test_collision_true(self):

        assert self.reward.is_collision(
            0.3
        )

    def test_collision_false(self):

        assert not self.reward.is_collision(
            2.0
        )

    # --------------------------------------------------
    # Stress Test
    # --------------------------------------------------

    def test_multiple_calls(self):

        for _ in range(20):

            result = self.reward.compute(
                d_prev=np.random.rand() * 10,
                d_curr=np.random.rand() * 10,
                d_min=np.random.rand() * 5,
                heading=np.random.rand(),
                row_dir=np.random.rand(),
                omega_t=np.random.rand(),
                omega_prev=np.random.rand(),
                A_t=np.random.rand(),
                action_norm=np.random.rand(),
            )

            assert np.isfinite(
                result["total"]
            )