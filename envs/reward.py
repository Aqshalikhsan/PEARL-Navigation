"""
Reward Function — implements the full R_t from the paper (Eq. 65-78).

R_t = R_progress + R_safety + R_align + R_smooth + R_uncertainty + R_collision
"""

import numpy as np
import torch


class RewardCalculator:
    """
    Computes the PEARL-Nav composite reward signal.
    All inputs are numpy scalars/arrays (from AirSim env).
    """

    def __init__(self, cfg: dict):
        r = cfg.get("reward", {})
        self.lambda_p     = r.get("lambda_p",     1.0)   # progress weight
        self.lambda_c     = r.get("lambda_c",     5.0)   # collision penalty
        self.lambda_s     = r.get("lambda_s",     0.5)   # safety shaping
        self.lambda_a     = r.get("lambda_a",     0.3)   # alignment
        self.lambda_omega = r.get("lambda_omega",  0.1)  # smoothness
        self.lambda_u     = r.get("lambda_u",      0.2)  # uncertainty reg.
        self.d_c          = r.get("d_collision",   0.5)  # critical dist (m)
        self.d_s          = r.get("d_safety",      1.5)  # desired clearance (m)
        self.sigma_s      = r.get("sigma_s",       0.5)  # shaping softness
        self.goal_radius  = r.get("goal_radius",   1.0)

    # ── Individual components ────────────────────────────────────────────

    def progress(self, d_prev: float, d_curr: float) -> float:
        """R_progress = lambda_p * (d_{t-1} - d_t)  (Eq. 66)"""
        return self.lambda_p * (d_prev - d_curr)

    def collision(self, d_min: float) -> float:
        """R_collision = -lambda_c if d_min <= d_c else 0  (Eq. 67)"""
        return -self.lambda_c if d_min <= self.d_c else 0.0

    def safety(self, d_min: float) -> float:
        """R_safety = lambda_s * tanh((d_min - d_s) / sigma_s)  (Eq. 68)"""
        return self.lambda_s * np.tanh((d_min - self.d_s) / self.sigma_s)

    def alignment(self, heading: float, row_dir: float) -> float:
        """R_align = lambda_a * cos(theta_t - theta_r)  (Eq. 74)"""
        return self.lambda_a * np.cos(heading - row_dir)

    def smoothness(self, omega_t: float, omega_prev: float) -> float:
        """R_smooth = -lambda_omega * (omega_t - omega_{t-1})^2  (Eq. 75)"""
        return -self.lambda_omega * (omega_t - omega_prev) ** 2

    def uncertainty_reg(self, A_t: float, action_norm: float) -> float:
        """R_uncertainty = -lambda_u * A_t * ||a_t||  (Eq. 77)"""
        return -self.lambda_u * A_t * action_norm

    # ── Composite reward ─────────────────────────────────────────────────

    def compute(self,
                d_prev:       float,
                d_curr:       float,
                d_min:        float,
                heading:      float,
                row_dir:      float,
                omega_t:      float,
                omega_prev:   float,
                A_t:          float,
                action_norm:  float) -> dict:
        """
        Compute full R_t and return breakdown dict.

        Returns:
            dict with 'total' and each component
        """
        r_progress    = self.progress(d_prev, d_curr)
        r_collision   = self.collision(d_min)
        r_safety      = self.safety(d_min)
        r_align       = self.alignment(heading, row_dir)
        r_smooth      = self.smoothness(omega_t, omega_prev)
        r_uncertainty = self.uncertainty_reg(A_t, action_norm)

        total = (r_progress + r_collision + r_safety +
                 r_align + r_smooth + r_uncertainty)

        return {
            "total":       total,
            "progress":    r_progress,
            "collision":   r_collision,
            "safety":      r_safety,
            "align":       r_align,
            "smooth":      r_smooth,
            "uncertainty": r_uncertainty,
        }

    def is_success(self, d_curr: float) -> bool:
        return d_curr < self.goal_radius

    def is_collision(self, d_min: float) -> bool:
        return d_min <= self.d_c
