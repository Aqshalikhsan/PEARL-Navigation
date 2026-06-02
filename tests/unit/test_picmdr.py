"""
Unit tests for perception/picmdr.py
Tests: depth refinement output, confidence map range, reprojection loss,
       physics-informed correction direction.
"""

import pytest
import torch

from perception.picmdr import PICMDR


class TestPICMDR:
    H, W = 480, 640

    @pytest.fixture(autouse=True)
    def setup(self, device):
        self.model = (
            PICMDR(
                refinement_step=0.01,
                confidence_beta=5.0,
                confidence_thresh=0.5,
            )
            .to(device)
            .eval()
        )
        self.device = device

    def _frames(self, B=1):
        """Return frame_t, frame_t1, action, initial_depth."""
        frame_t = torch.rand(B, 3, self.H, self.W, device=self.device)
        frame_t1 = torch.rand(B, 3, self.H, self.W, device=self.device)
        action = torch.tensor(
            [[1.0, 0.0]] * B, device=self.device)  # [vx, omega_z]
        depth_init = torch.rand(B, 1, self.H, self.W,
                                device=self.device) * 10.0
        return frame_t, frame_t1, action, depth_init

    # ── Shape & range ─────────────────────────────────────────
    def test_refined_depth_shape(self):
        ft, ft1, a, d = self._frames()
        with torch.no_grad():
            d_refined, C, c_bar, amb_ratio = self.model(ft, ft1, a, d)
        assert d_refined.shape == d.shape, f"Depth shape mismatch: {d_refined.shape}"

    def test_confidence_map_range(self):
        ft, ft1, a, d = self._frames()
        with torch.no_grad():
            _, C, _, _ = self.model(ft, ft1, a, d)
        assert (C >= 0).all() and (C <= 1).all(
        ), "Confidence C_t must be in [0, 1]"

    def test_global_confidence_scalar(self):
        ft, ft1, a, d = self._frames()
        with torch.no_grad():
            _, _, c_bar, amb_ratio = self.model(ft, ft1, a, d)
        assert c_bar.ndim == 0 or c_bar.numel() == 1, "c_bar must be a scalar"
        assert amb_ratio.ndim == 0 or amb_ratio.numel() == 1

    def test_depth_positive(self):
        """Refined depth should remain positive (distances are positive)."""
        ft, ft1, a, d = self._frames()
        with torch.no_grad():
            d_refined, *_ = self.model(ft, ft1, a, d)
        assert (d_refined > 0).all(), "Refined depth has non-positive values"

    # ── Physics-informed correction direction ─────────────────
    def test_correction_reduces_reprojection_error(self):
        """
        After PI correction, reprojection error should not increase
        relative to the initial depth on average.
        """
        ft, ft1, a, d = self._frames()
        with torch.no_grad():
            d_refined, _, _, _ = self.model(ft, ft1, a, d)
            err_init = self.model.reprojection_error(ft, ft1, a, d).mean()
            err_refined = self.model.reprojection_error(
                ft, ft1, a, d_refined).mean()
        assert (
            err_refined <= err_init + 1e-3
        ), f"PI correction increased reprojection error: {err_init:.4f} -> {err_refined:.4f}"

    # ── Numerical health ──────────────────────────────────────
    def test_no_nan(self):
        ft, ft1, a, d = self._frames(B=2)
        with torch.no_grad():
            d_ref, C, c_bar, amb = self.model(ft, ft1, a, d)
        for name, t in [("d_ref", d_ref), ("C", C), ("c_bar", c_bar), ("amb", amb)]:
            assert not torch.isnan(t).any(), f"NaN in PI-CMDR output: {name}"

    def test_gradient_flow(self):
        model = PICMDR().to(self.device).train()
        ft, ft1, a, d = self._frames()
        d.requires_grad_(True)
        d_ref, _, _, _ = model(ft, ft1, a, d)
        d_ref.mean().backward()
        assert d.grad is not None, "No gradient through PI-CMDR"
