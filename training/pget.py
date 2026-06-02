"""
PGET — Perception-Guided Episode Truncation.

Implements Algorithm 5 from the paper:
  Psi_t = A_t + beta_h * delta_h_t
  if Psi_t > tau_cut for K consecutive steps → terminate episode
"""


class PGETMonitor:
    """
    Monitors perceptual reliability during rollout.
    Triggers early episode termination when perception is persistently unreliable.
    """

    def __init__(self, cfg: dict):
        pget = cfg.get("pget", {})
        self.enabled   = pget.get("enabled",              True)
        self.tau_cut   = pget.get("truncation_threshold",  0.8)
        self.beta_h    = pget.get("belief_drift_weight",   0.1)
        self.K         = pget.get("consecutive_k",            5)

        self._counter  = 0
        self._truncated= False

    def reset(self):
        """Call at the start of every episode."""
        self._counter  = 0
        self._truncated= False

    def step(self, A_t: float, delta_h: float) -> bool:
        """
        Check truncation criterion at time step t.

        Args:
            A_t:     instantaneous ambiguity score
            delta_h: belief drift ||h_t - h_{t-1}||_2
        Returns:
            truncate: bool — True if episode should be terminated now
        """
        if not self.enabled:
            return False

        Psi_t = A_t + self.beta_h * float(delta_h)   # Eq. 87

        if Psi_t > self.tau_cut:
            self._counter += 1
        else:
            self._counter = 0

        if self._counter >= self.K:
            self._truncated = True
            return True

        return False

    def was_truncated(self) -> bool:
        return self._truncated

    def get_counter(self) -> int:
        return self._counter
