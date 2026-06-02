"""
Unit tests for perception/haauq.py
Compatible with current PEARL-Nav implementation.
"""

import torch

from perception.haauq import HAAUQ


class TestHAAUQ:

    def setup_method(self):

        self.model = HAAUQ(
            embed_dim=256,
            num_heads=8,
            num_layers=2,
            num_scales=3,
            num_classes=2,
        )

        self.B = 2

        self.features = [
            torch.randn(self.B, 256, 56, 56),
            torch.randn(self.B, 256, 28, 28),
            torch.randn(self.B, 256, 14, 14),
        ]

    def test_forward_shapes(self):

        Z_t, sigma_t, logits = self.model(
            self.features
        )

        assert Z_t.shape == (
            self.B,
            256,
        )

        assert sigma_t.shape == (
            self.B,
            256,
        )

        assert logits.shape == (
            self.B,
            2,
        )

    def test_embedding_dimension(self):

        Z_t, _, _ = self.model(
            self.features
        )

        assert Z_t.shape[-1] == 256

    def test_uncertainty_dimension(self):

        _, sigma_t, _ = self.model(
            self.features
        )

        assert sigma_t.shape[-1] == 256

    def test_classifier_output(self):

        _, _, logits = self.model(
            self.features
        )

        assert logits.shape[1] == 2

    def test_no_nan(self):

        Z_t, sigma_t, logits = self.model(
            self.features
        )

        assert torch.isfinite(Z_t).all()

        assert torch.isfinite(sigma_t).all()

        assert torch.isfinite(logits).all()

    def test_batch_consistency(self):

        Z_t, sigma_t, logits = self.model(
            self.features
        )

        assert Z_t.shape[0] == self.B

        assert sigma_t.shape[0] == self.B

        assert logits.shape[0] == self.B

    def test_scale_weight_normalization(self):

        alpha = torch.softmax(
            self.model.scale_weights,
            dim=0,
        )

        assert torch.isclose(
            alpha.sum(),
            torch.tensor(
                1.0,
                device=alpha.device,
            ),
            atol=1e-5,
        )

    def test_gradient_flow(self):

        model = self.model.train()

        Z_t, sigma_t, logits = model(
            self.features
        )

        loss = (
            Z_t.mean()
            + sigma_t.mean()
            + logits.mean()
        )

        loss.backward()

        has_grad = False

        for p in model.parameters():

            if p.grad is not None:
                has_grad = True
                break

        assert has_grad

    def test_different_inputs_change_output(self):

        Z1, _, _ = self.model(
            self.features
        )

        features2 = [
            torch.randn(self.B, 256, 56, 56),
            torch.randn(self.B, 256, 28, 28),
            torch.randn(self.B, 256, 14, 14),
        ]

        Z2, _, _ = self.model(
            features2
        )

        assert not torch.allclose(
            Z1,
            Z2,
        )

    def test_single_forward_cpu(self):

        Z_t, sigma_t, logits = self.model(
            self.features
        )

        assert isinstance(
            Z_t,
            torch.Tensor,
        )

        assert isinstance(
            sigma_t,
            torch.Tensor,
        )

        assert isinstance(
            logits,
            torch.Tensor,
        )

    def test_scale_weights_trainable(self):

        assert (
            self.model.scale_weights.requires_grad
        )

    def test_uncertainty_output_not_empty(self):

        _, sigma_t, _ = self.model(
            self.features
        )

        assert sigma_t.numel() > 0

    def test_logits_not_empty(self):

        _, _, logits = self.model(
            self.features
        )

        assert logits.numel() > 0

    def test_forward_multiple_times(self):

        for _ in range(3):

            Z_t, sigma_t, logits = self.model(
                self.features
            )

            assert torch.isfinite(
                Z_t
            ).all()

            assert torch.isfinite(
                sigma_t
            ).all()

            assert torch.isfinite(
                logits
            ).all()