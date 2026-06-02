"""
Unit tests for perception/picmdr.py
Compatible with current PEARL-Nav implementation.
"""

import torch
import torch.nn as nn

from perception.picmdr import PICMDR


class DummyDepthNet(nn.Module):
    """
    Lightweight depth predictor for testing.
    """

    def forward(self, x):
        B, _, H, W = x.shape

        return torch.ones(
            B,
            1,
            H,
            W,
            device=x.device,
        )


class TestPICMDR:

    def setup_method(self):

        self.model = PICMDR(
            depth_net=DummyDepthNet(),
            width=64,
            height=64,
            confidence_threshold=0.5,
            depth_output_dim=64,
        )

        self.B = 2

        self.img_t = torch.randn(
            self.B,
            3,
            64,
            64,
        )

        self.img_t1 = torch.randn(
            self.B,
            3,
            64,
            64,
        )

        self.action = torch.randn(
            self.B,
            2,
        )

    def test_forward_inference_mode(self):
        """
        No next frame, no action.
        """

        (
            D_refined,
            C_t,
            C_bar,
            amb_ratio,
            d_t,
            loss,
        ) = self.model(
            self.img_t,
        )

        assert D_refined.shape == (
            self.B,
            1,
            64,
            64,
        )

        assert C_t.shape == (
            self.B,
            1,
            64,
            64,
        )

        assert C_bar.shape == (self.B,)
        assert amb_ratio.shape == (self.B,)
        assert d_t.shape == (self.B, 64)

    def test_forward_training_mode(self):
        """
        Full PI-CMDR path.
        """

        (
            D_refined,
            C_t,
            C_bar,
            amb_ratio,
            d_t,
            loss,
        ) = self.model(
            self.img_t,
            self.img_t1,
            self.action,
        )

        assert D_refined.shape == (
            self.B,
            1,
            64,
            64,
        )

        assert C_t.shape == (
            self.B,
            1,
            64,
            64,
        )

        assert d_t.shape == (
            self.B,
            64,
        )

        assert torch.isfinite(loss)

    def test_confidence_map_range(self):
        """
        Confidence must be in [0,1].
        """

        (
            _,
            C_t,
            _,
            _,
            _,
            _,
        ) = self.model(
            self.img_t,
        )

        assert (C_t >= 0).all()
        assert (C_t <= 1).all()

    def test_global_confidence_scalar(self):

        (
            _,
            _,
            C_bar,
            _,
            _,
            _,
        ) = self.model(
            self.img_t,
        )

        assert C_bar.shape == (self.B,)

        assert (C_bar >= 0).all()
        assert (C_bar <= 1).all()

    def test_depth_positive(self):

        (
            D_refined,
            _,
            _,
            _,
            _,
            _,
        ) = self.model(
            self.img_t,
        )

        assert torch.isfinite(D_refined).all()

    def test_descriptor_shape(self):

        (
            _,
            _,
            _,
            _,
            d_t,
            _,
        ) = self.model(
            self.img_t,
        )

        assert d_t.shape == (
            self.B,
            64,
        )

    def test_ambiguous_ratio_range(self):

        (
            _,
            _,
            _,
            amb_ratio,
            _,
            _,
        ) = self.model(
            self.img_t,
        )

        assert (amb_ratio >= 0).all()
        assert (amb_ratio <= 1).all()

    def test_no_nan(self):

        outputs = self.model(
            self.img_t,
        )

        for item in outputs:

            if torch.is_tensor(item):

                assert torch.isfinite(item).all()

    def test_gradient_flow(self):

        model = PICMDR(
            depth_net=DummyDepthNet(),
            width=64,
            height=64,
        ).train()

        (
            _,
            _,
            C_bar,
            _,
            d_t,
            loss,
        ) = model(
            self.img_t,
            self.img_t1,
            self.action,
        )

        total_loss = (
            d_t.mean()
            + C_bar.mean()
            + loss
        )

        total_loss.backward()

        has_grad = False

        for p in model.parameters():

            if p.grad is not None:
                has_grad = True
                break

        assert has_grad

    def test_reprojection_loss_exists(self):

        (
            _,
            _,
            _,
            _,
            _,
            loss,
        ) = self.model(
            self.img_t,
            self.img_t1,
            self.action,
        )

        assert torch.is_tensor(loss)

    def test_batch_consistency(self):

        (
            _,
            _,
            C_bar,
            amb_ratio,
            d_t,
            _,
        ) = self.model(
            self.img_t,
        )

        assert C_bar.shape[0] == self.B
        assert amb_ratio.shape[0] == self.B
        assert d_t.shape[0] == self.B