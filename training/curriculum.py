"""
LPC — Learned Perceptual Curriculum.

Implements Eqs. 47-51 from the paper:
  A_t   = E[sigma_t] + lambda_d * (1 - C-bar_t)
  A-bar = (1/T) * sum_t A_t
  kappa_{k+1} = kappa_k + alpha  if A-bar < tau_low
              = kappa_k - alpha  if A-bar > tau_high
"""

import numpy as np


class LPCScheduler:
    """
    Adapts environment difficulty (kappa) based on
    per-rollout mean perceptual ambiguity A-bar.
    """

    def __init__(self, cfg: dict):
        lpc = cfg.get("lpc", {})
        self.enabled    = lpc.get("enabled",     True)
        self.tau_low    = lpc.get("tau_low",      0.3)
        self.tau_high   = lpc.get("tau_high",     0.7)
        self.alpha      = lpc.get("alpha",        0.05)
        self.kappa_min  = lpc.get("kappa_min",    0.1)
        self.kappa_max  = lpc.get("kappa_max",    1.0)
        self.kappa      = lpc.get("kappa_init",   0.2)
        self.lambda_d   = lpc.get("lambda_d",     0.5)

        self._history   = []   # A_t values within current rollout

    def compute_ambiguity(self, sigma_t_mean: float, C_bar: float) -> float:
        """
        Compute instantaneous ambiguity A_t  (Eq. 47).
        Args:
            sigma_t_mean: scalar — mean of sigma_t vector (aliasing uncertainty)
            C_bar:        scalar — global depth confidence in [0,1]
        Returns:
            A_t: float
        """
        return float(sigma_t_mean) + self.lambda_d * (1.0 - float(C_bar))

    def record(self, A_t: float):
        """Record A_t for current rollout."""
        self._history.append(A_t)

    def step(self) -> float:
        """
        Called once per rollout end.
        Updates kappa based on A-bar and returns new kappa.
        """
        if not self.enabled or len(self._history) == 0:
            return self.kappa

        A_bar = float(np.mean(self._history))   # Eq. 48
        self._history.clear()

        if A_bar < self.tau_low:
            self.kappa = min(self.kappa + self.alpha, self.kappa_max)
        elif A_bar > self.tau_high:
            self.kappa = max(self.kappa - self.alpha, self.kappa_min)
        # else: kappa unchanged

        return self.kappa

    def get_kappa(self) -> float:
        return self.kappa

    def state_dict(self) -> dict:
        return {"kappa": self.kappa}

    def load_state_dict(self, d: dict):
        self.kappa = d.get("kappa", self.kappa)
