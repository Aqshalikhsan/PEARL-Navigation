"""
Unit tests for perception/lstm_belief.py
Tests: hidden state shape, temporal update, stateful vs stateless runs.
"""

import pytest
import torch

from perception.lstm_belief import LSTMBelief


class TestLSTMBelief:
    INPUT_DIM = 256  # HAA-UQ output per-frame embedding
    HIDDEN_DIM = 512
    SEQ_LEN = 8

    @pytest.fixture(autouse=True)
    def setup(self, device):
        self.model = (
            LSTMBelief(
                input_dim=self.INPUT_DIM,
                hidden_dim=self.HIDDEN_DIM,
            )
            .to(device)
            .eval()
        )
        self.device = device

    def _make_seq(self, B=1):
        return torch.rand(B, self.SEQ_LEN, self.INPUT_DIM, device=self.device)

    # ── Output shape ──────────────────────────────────────────
    def test_hidden_state_shape(self):
        seq = self._make_seq()
        with torch.no_grad():
            h, _ = self.model(seq)
        # h should be (B, HIDDEN_DIM)
        assert h.shape == (
            1, self.HIDDEN_DIM), f"Unexpected h shape: {h.shape}"

    def test_hidden_state_batch(self):
        seq = self._make_seq(B=4)
        with torch.no_grad():
            h, _ = self.model(seq)
        assert h.shape == (4, self.HIDDEN_DIM)

    # ── Stateful update ───────────────────────────────────────
    def test_hidden_changes_with_input(self):
        """Two different inputs should yield different hidden states."""
        seq_a = self._make_seq()
        seq_b = torch.rand_like(seq_a) * 10  # very different values

        with torch.no_grad():
            h_a, _ = self.model(seq_a)
            h_b, _ = self.model(seq_b)

        assert not torch.allclose(
            h_a, h_b), "LSTM hidden state insensitive to input"

    def test_carry_hidden_state(self):
        """
        Running two half-sequences with carried hidden state should match
        running the full sequence end-to-end.
        """
        seq = self._make_seq()
        half = self.SEQ_LEN // 2

        with torch.no_grad():
            h_full, _ = self.model(seq)

            h_mid, state_mid = self.model(seq[:, :half, :])
            h_end, _ = self.model(seq[:, half:, :], hx=state_mid)

        assert not torch.allclose(
            h_full, h_mid
        ), "Mid-sequence output should differ from full"
        assert torch.allclose(
            h_full, h_end, atol=1e-5
        ), "Carried hidden state does not match full-sequence result"

    # ── Numerical health ──────────────────────────────────────
    def test_no_nan(self):
        seq = self._make_seq(B=2)
        with torch.no_grad():
            h, (hx, cx) = self.model(seq)
        assert not torch.isnan(h).any()
        assert not torch.isnan(hx).any()
        assert not torch.isnan(cx).any()

    def test_gradient_flow(self):
        model = LSTMBelief(self.INPUT_DIM, self.HIDDEN_DIM).to(
            self.device).train()
        seq = self._make_seq().requires_grad_(True)
        h, _ = model(seq)
        h.mean().backward()
        assert seq.grad is not None
