"""
Unit tests for envs/reward.py
R_t = progress + safety + align + smooth + uncertainty + collision
"""

import numpy as np
import pytest

from envs.reward import RewardFunction


class TestRewardFunction:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.rf = RewardFunction()

    def _base_kwargs(self, **overrides):
        defaults = dict(
            prev_dist=10.0,  # m to goal before step
            curr_dist=9.5,  # m to goal after step (progress)
            min_obstacle_dist=3.0,  # m to nearest obstacle
            heading_error=0.0,  # rad misalignment
            prev_action=np.array([1.0, 0.0]),
            curr_action=np.array([1.0, 0.0]),
            uncertainty=0.1,
            collision=False,
        )
        defaults.update(overrides)
        return defaults

    # ── Scalar output ─────────────────────────────────────────
    def test_returns_scalar(self):
        r = self.rf.compute(**self._base_kwargs())
        assert isinstance(r, float)

    # ── Component signs ───────────────────────────────────────
    def test_progress_positive(self):
        r_progress = self.rf.compute(
            **self._base_kwargs(prev_dist=10.0, curr_dist=9.0))
        r_no_progress = self.rf.compute(
            **self._base_kwargs(prev_dist=10.0, curr_dist=10.0)
        )
        assert (
            r_progress > r_no_progress
        ), "Moving closer to goal should increase reward"

    def test_collision_heavily_penalised(self):
        r_safe = self.rf.compute(**self._base_kwargs(collision=False))
        r_crash = self.rf.compute(**self._base_kwargs(collision=True))
        assert r_crash < r_safe, "Collision should reduce reward"
        assert r_crash < -1.0, "Collision penalty should be substantial"

    def test_obstacle_proximity_penalised(self):
        r_far = self.rf.compute(**self._base_kwargs(min_obstacle_dist=5.0))
        r_near = self.rf.compute(**self._base_kwargs(min_obstacle_dist=0.3))
        assert r_far > r_near, "Being near obstacles should decrease reward"

    def test_heading_misalignment_penalised(self):
        r_aligned = self.rf.compute(**self._base_kwargs(heading_error=0.0))
        r_misaligned = self.rf.compute(
            **self._base_kwargs(heading_error=np.pi / 2))
        assert r_aligned >= r_misaligned

    def test_smooth_actions_rewarded(self):
        r_smooth = self.rf.compute(
            **self._base_kwargs(
                prev_action=np.array([1.0, 0.0]),
                curr_action=np.array([1.0, 0.0]),  # same → smooth
            )
        )
        r_jerky = self.rf.compute(
            **self._base_kwargs(
                prev_action=np.array([1.0, 0.0]),
                curr_action=np.array([-1.0, 2.0]),  # large change → jerky
            )
        )
        assert r_smooth >= r_jerky

    def test_high_uncertainty_penalised(self):
        r_certain = self.rf.compute(**self._base_kwargs(uncertainty=0.01))
        r_uncertain = self.rf.compute(**self._base_kwargs(uncertainty=0.99))
        assert r_certain >= r_uncertain

    # ── Numerical health ──────────────────────────────────────
    def test_no_nan(self):
        r = self.rf.compute(**self._base_kwargs())
        assert not np.isnan(r), "Reward is NaN"

    def test_finite(self):
        r = self.rf.compute(**self._base_kwargs())
        assert np.isfinite(r), "Reward is non-finite"

    # ── Edge cases ────────────────────────────────────────────
    def test_goal_reached(self):
        r = self.rf.compute(**self._base_kwargs(prev_dist=0.4, curr_dist=0.0))
        assert r > 0, "Reaching goal should yield positive reward"

    def test_moving_away_penalised(self):
        r_fwd = self.rf.compute(
            **self._base_kwargs(prev_dist=10.0, curr_dist=9.0))
        r_back = self.rf.compute(
            **self._base_kwargs(prev_dist=10.0, curr_dist=11.0))
        assert r_fwd > r_back, "Moving away from goal should be penalised"
