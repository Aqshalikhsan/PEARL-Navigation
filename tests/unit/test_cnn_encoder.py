"""
Unit tests for perception/cnn_encoder.py
Tests: output shape, feature pyramid, gradient flow.
"""

import pytest
import torch
from perception.cnn_encoder import CNNEncoder


class TestCNNEncoder:
    @pytest.fixture(autouse=True)
    def setup(self, device):
        self.model = CNNEncoder().to(device).eval()

    def test_output_shape_single(self, single_rgb, device):
        """Forward pass on a single frame returns expected feature dim."""
        x = single_rgb.to(device)
        with torch.no_grad():
            feat = self.model(x)
        # Feature should be 2-D: (B, embed_dim)
        assert feat.ndim == 2
        assert feat.shape[0] == 1

    def test_output_shape_batch(self, batch_rgb, device):
        """Batch dimension is preserved."""
        x = batch_rgb.to(device)
        with torch.no_grad():
            feat = self.model(x)
        assert feat.shape[0] == 2

    def test_embed_dim_256(self, single_rgb, device):
        """Default embed_dim must be 256 to match HAA-UQ input."""
        x = single_rgb.to(device)
        with torch.no_grad():
            feat = self.model(x)
        assert feat.shape[-1] == 256, (
            f"Expected embed_dim=256, got {feat.shape[-1]}"
        )

    def test_gradient_flows(self, single_rgb, device):
        """Gradients must flow back through the encoder."""
        model = CNNEncoder().to(device).train()
        x = single_rgb.to(device).requires_grad_(True)
        feat = model(x)
        loss = feat.mean()
        loss.backward()
        assert x.grad is not None

    def test_no_nan_output(self, batch_rgb, device):
        """Output must not contain NaN or Inf."""
        x = batch_rgb.to(device)
        with torch.no_grad():
            feat = self.model(x)
        assert not torch.isnan(feat).any(), "NaN in CNN encoder output"
        assert not torch.isinf(feat).any(), "Inf in CNN encoder output"

    def test_deterministic_eval(self, single_rgb, device):
        """Eval mode must be deterministic across two calls."""
        x = single_rgb.to(device)
        with torch.no_grad():
            out1 = self.model(x)
            out2 = self.model(x)
        assert torch.allclose(out1, out2), "CNN encoder is non-deterministic in eval mode"
