"""
Inference Engine — real-time perception → latent state → action pipeline.

Handles:
  - Frame preprocessing (numpy → normalized tensor)
  - LSTM hidden state management across timesteps
  - Ambiguity monitoring (A_t) for safety awareness
  - Optional ONNX runtime for faster CPU inference
"""

import time

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms


class InferenceEngine:
    """
    Wraps PEARLNavAgent for low-latency real-world inference.

    Manages frame-to-frame state continuity (LSTM hidden state)
    and provides telemetry-ready perception signals.
    """

    def __init__(self, agent, cfg: dict, device: str = "cpu"):
        self.agent = agent
        self.cfg = cfg
        self.device = torch.device(device)
        self.agent.to(self.device)
        self.agent.eval()

        ctrl_cfg = cfg.get("control", {})
        self.max_speed = ctrl_cfg.get("max_forward_speed", 2.5)
        self.max_yaw_deg = ctrl_cfg.get("max_yaw_rate", 120.0)
        self.alpha = ctrl_cfg.get("action_smoothing", 0.7)
        self.inf_hz = ctrl_cfg.get("inference_hz", 30)

        lpc_cfg = cfg.get("lpc", {})
        self.lambda_d = lpc_cfg.get("lambda_d", 0.5)

        # State
        self._hidden = None
        self._prev_action = torch.zeros(1, 2, device=self.device)
        self._prev_action_np = np.zeros(2)
        self._step_count = 0
        # Previous frame, kept so that PI-CMDR receives a genuine second view at
        # deployment. Without it the module falls back to its no-refinement branch
        # and the confidence map degenerates to C_t = 1 everywhere, which disables
        # the confidence-aware depth pathway described in the paper.
        self._prev_obs = None

        # Pre-build image transform
        self._transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

        # Timing tracker
        self._inf_times = []
        self._target_dt = 1.0 / self.inf_hz

        print(f"[InferenceEngine] Device={device} | Target Hz={self.inf_hz}")

    # ── Frame preprocessing ───────────────────────────────────────────────

    def preprocess(self, frame: np.ndarray) -> torch.Tensor:
        """
        Convert H×W×3 uint8 numpy frame to (1,3,H,W) normalized tensor.
        """
        from PIL import Image

        pil = Image.fromarray(frame.astype(np.uint8))
        t = self._transform(pil)
        return t.unsqueeze(0).to(self.device)

    # ── Main inference step ───────────────────────────────────────────────

    @torch.no_grad()
    def step(self, frame: np.ndarray, deterministic: bool = True) -> dict:
        """
        Run one inference step.

        Args:
            frame:         (H, W, 3) uint8 RGB frame
            deterministic: use mean action (True for deployment)
        Returns:
            dict with:
              action_np   : (2,) [v_x m/s, omega_z deg/s]
              A_t         : float — ambiguity score
              C_bar       : float — depth confidence
              sigma_mean  : float — aliasing uncertainty
              inference_ms: float — inference latency
        """
        t0 = time.perf_counter()
        obs_t = self.preprocess(frame)

        # PI-CMDR needs a second view of the scene to form the reprojection
        # residual. At deployment the future frame does not exist, so the causally
        # available pair is (current, previous). The reprojection therefore has to
        # map the current camera back onto the previous one, which is the inverse
        # of the motion that was just commanded — approximated here by negating the
        # previous action over one control interval.
        obs_prev = self._prev_obs
        action_to_prev = (
            -self._prev_action if obs_prev is not None else self._prev_action
        )

        # Full perception → latent state → action
        action_t, log_prob, value, hidden_new, extras = self.agent.act(
            obs_t,
            obs_next=obs_prev,
            action_prev=action_to_prev,
            hidden=self._hidden,
            deterministic=deterministic,
        )

        # Update state
        self._hidden = hidden_new
        self._prev_action = action_t.detach()
        self._prev_obs = obs_t
        self._step_count += 1

        # Extract perception signals
        sigma_mean = extras["sigma_t"].abs().mean().item()
        C_bar = extras["C_bar"].mean().item()
        amb_ratio = extras["amb_ratio"].mean().item()
        delta_h = extras["delta_h"].mean().item()

        # Ambiguity A_t = E[sigma_t] + lambda_d * (1 - C_bar)
        A_t = sigma_mean + self.lambda_d * (1.0 - C_bar)

        # Action: convert to numpy + apply EMA smoothing
        action_raw = action_t.squeeze(0).cpu().numpy()  # [v_x, omega_z_rad]
        action_np = self.alpha * action_raw + (1.0 - self.alpha) * self._prev_action_np
        self._prev_action_np = action_np.copy()

        # Convert omega from rad/s → deg/s for flight controller
        action_out = np.array(
            [
                float(np.clip(action_np[0], -self.max_speed, self.max_speed)),
                float(
                    np.clip(
                        np.degrees(action_np[1]), -self.max_yaw_deg, self.max_yaw_deg
                    )
                ),
            ]
        )

        t1 = time.perf_counter()
        inf_ms = (t1 - t0) * 1000.0
        self._inf_times.append(inf_ms)

        return {
            "action_np": action_out,
            "A_t": A_t,
            "C_bar": C_bar,
            "sigma_mean": sigma_mean,
            "amb_ratio": amb_ratio,
            "delta_h": delta_h,
            "value": value.item(),
            "inference_ms": inf_ms,
            "step": self._step_count,
        }

    # ── State management ──────────────────────────────────────────────────

    def reset(self):
        """Reset LSTM hidden state (call between missions)."""
        self._hidden = None
        self._prev_action = torch.zeros(1, 2, device=self.device)
        self._prev_action_np = np.zeros(2)
        self._step_count = 0
        print("[InferenceEngine] State reset.")

    # ── Performance stats ─────────────────────────────────────────────────

    def get_stats(self) -> dict:
        if not self._inf_times:
            return {}
        arr = np.array(self._inf_times[-100:])
        return {
            "inf_mean_ms": float(arr.mean()),
            "inf_max_ms": float(arr.max()),
            "inf_min_ms": float(arr.min()),
            "actual_hz": float(1000.0 / arr.mean()) if arr.mean() > 0 else 0.0,
        }

    def print_stats(self):
        s = self.get_stats()
        if s:
            print(
                f"[InferenceEngine] Inference: mean={s['inf_mean_ms']:.1f}ms "
                f"max={s['inf_max_ms']:.1f}ms "
                f"actual_hz={s['actual_hz']:.1f}"
            )

    # ── Timing control ────────────────────────────────────────────────────

    def sleep_to_target_hz(self, step_start: float):
        """Call at end of each inference loop to maintain target frequency."""
        elapsed = time.perf_counter() - step_start
        remaining = self._target_dt - elapsed
        if remaining > 0:
            time.sleep(remaining)
