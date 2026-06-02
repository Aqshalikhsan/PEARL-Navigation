"""
Unit tests for perception/lstm_belief.py
Compatible with current PEARL-Nav implementation.
"""

import torch

from perception.lstm_belief import LSTMBelief


class TestLSTMBelief:

    def setup_method(self):
        self.model = LSTMBelief(
            embed_dim=256,
            depth_dim=64,
            latent_dim=256,
            lstm_hidden=256,
        )

        self.batch_size = 4

        self.Z_t = torch.randn(self.batch_size, 256)
        self.d_t = torch.randn(self.batch_size, 64)
        self.sigma_t = torch.randn(self.batch_size, 256)

    def test_forward_shapes(self):
        """
        Verify output tensor dimensions.
        """

        s_t, hidden, delta_h = self.model(
            self.Z_t,
            self.d_t,
            self.sigma_t,
        )

        assert s_t.shape == (self.batch_size, 256)

        assert isinstance(hidden, tuple)
        assert len(hidden) == 2

        h, c = hidden

        assert h.shape == (1, self.batch_size, 256)
        assert c.shape == (1, self.batch_size, 256)

        assert delta_h.shape == (self.batch_size,)

    def test_hidden_state_batch(self):
        """
        Hidden state batch dimension should match input batch.
        """

        _, hidden, _ = self.model(
            self.Z_t,
            self.d_t,
            self.sigma_t,
        )

        h, c = hidden

        assert h.shape[1] == self.batch_size
        assert c.shape[1] == self.batch_size

    def test_hidden_changes_with_input(self):
        """
        Different inputs should produce different hidden states.
        """

        _, hidden1, _ = self.model(
            self.Z_t,
            self.d_t,
            self.sigma_t,
        )

        Z2 = torch.randn_like(self.Z_t)

        _, hidden2, _ = self.model(
            Z2,
            self.d_t,
            self.sigma_t,
        )

        h1 = hidden1[0]
        h2 = hidden2[0]

        assert not torch.allclose(h1, h2)

    def test_carry_hidden_state(self):
        """
        Hidden state should evolve when reused.
        """

        _, hidden1, _ = self.model(
            self.Z_t,
            self.d_t,
            self.sigma_t,
        )

        s_t2, hidden2, delta_h2 = self.model(
            self.Z_t,
            self.d_t,
            self.sigma_t,
            hidden=hidden1,
        )

        assert s_t2.shape == (self.batch_size, 256)

        assert not torch.allclose(
            hidden1[0],
            hidden2[0],
        )

        assert torch.isfinite(delta_h2).all()

    def test_init_hidden(self):
        """
        Verify hidden initialization.
        """

        h0, c0 = self.model.init_hidden(
            batch_size=self.batch_size,
            device=torch.device("cpu"),
        )

        assert h0.shape == (1, self.batch_size, 256)
        assert c0.shape == (1, self.batch_size, 256)

        assert torch.allclose(h0, torch.zeros_like(h0))
        assert torch.allclose(c0, torch.zeros_like(c0))

    def test_no_nan(self):
        """
        Outputs must be finite.
        """

        s_t, hidden, delta_h = self.model(
            self.Z_t,
            self.d_t,
            self.sigma_t,
        )

        assert torch.isfinite(s_t).all()

        assert torch.isfinite(hidden[0]).all()
        assert torch.isfinite(hidden[1]).all()

        assert torch.isfinite(delta_h).all()

    def test_gradient_flow(self):
        """
        Ensure gradients propagate.
        """

        model = self.model.train()

        s_t, _, _ = model(
            self.Z_t,
            self.d_t,
            self.sigma_t,
        )

        loss = s_t.mean()

        loss.backward()

        has_grad = False

        for p in model.parameters():
            if p.grad is not None:
                has_grad = True
                break

        assert has_grad

    def test_delta_h_non_negative(self):
        """
        Norm-based belief drift must be >= 0.
        """

        _, _, delta_h = self.model(
            self.Z_t,
            self.d_t,
            self.sigma_t,
        )

        assert (delta_h >= 0).all()

    def test_multiple_steps_sequence(self):
        """
        Simulate recurrent execution across timesteps.
        """

        hidden = None

        for _ in range(5):
            s_t, hidden, delta_h = self.model(
                self.Z_t,
                self.d_t,
                self.sigma_t,
                hidden,
            )

            assert s_t.shape == (self.batch_size, 256)
            assert torch.isfinite(delta_h).all()