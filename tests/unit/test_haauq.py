"""
Unit tests for perception/haauq.py
Tests: uncertainty output, aliasing penalty, attention modification,
       sigma shape, boundary values.
"""

import pytest
import torch
import torch.nn.functional as F

from perception.haauq import HAAUQ


class TestHAAUQ:
    @pytest.fixture(autouse=True)
    def setup(self, device):
        # HAA-UQ takes CNN feature tokens (B, N_tokens, embed_dim)
        self.embed_dim = 256
        self.n_tokens = 196  # e.g. ViT 14×14 patch grid on 224-resized input
        self.model = (
            HAAUQ(
                embed_dim=self.embed_dim,
                num_heads=8,
                similarity_threshold=0.85,
                uncertainty_influence=0.3,
            )
            .to(device)
            .eval()
        )

    def _make_tokens(self, B=2, device="cpu"):
        return torch.rand(B, self.n_tokens, self.embed_dim, device=device)

    # ── Shape tests ──────────────────────────────────────────
    def test_embedding_shape(self, device):
        tokens = self._make_tokens(device=device)
        with torch.no_grad():
            Z, sigma = self.model(tokens)
        assert Z.shape == tokens.shape, f"Z shape mismatch: {Z.shape}"

    def test_sigma_shape(self, device):
        tokens = self._make_tokens(device=device)
        with torch.no_grad():
            _, sigma = self.model(tokens)
        # sigma must be per-token: (B, N_tokens)
        assert sigma.shape == (2, self.n_tokens), f"sigma shape: {sigma.shape}"

    def test_sigma_nonnegative(self, device):
        tokens = self._make_tokens(device=device)
        with torch.no_grad():
            _, sigma = self.model(tokens)
        assert (sigma >= 0).all(), "Uncertainty sigma must be non-negative"

    # ── Aliasing penalty test ─────────────────────────────────
    def test_high_similarity_raises_uncertainty(self, device):
        """
        When all tokens are identical (maximum aliasing), mean sigma
        should be strictly higher than for random (low-aliasing) tokens.
        """
        identical = torch.ones(1, self.n_tokens, self.embed_dim, device=device)
        identical = F.normalize(identical, dim=-1)
        random = torch.rand(1, self.n_tokens, self.embed_dim, device=device)
        random = F.normalize(random, dim=-1)

        with torch.no_grad():
            _, sigma_high = self.model(identical)
            _, sigma_low = self.model(random)

        assert (
            sigma_high.mean() > sigma_low.mean()
        ), "Identical (aliased) tokens should yield higher uncertainty than random tokens"

    # ── Numerical stability ───────────────────────────────────
    def test_no_nan(self, device):
        tokens = self._make_tokens(B=4, device=device)
        with torch.no_grad():
            Z, sigma = self.model(tokens)
        assert not torch.isnan(Z).any(), "NaN in HAA-UQ embedding Z"
        assert not torch.isnan(sigma).any(), "NaN in HAA-UQ sigma"

    def test_gradient_flow(self, device):
        model = HAAUQ(embed_dim=self.embed_dim, num_heads=8).to(device).train()
        tokens = self._make_tokens(B=2, device=device).requires_grad_(True)
        Z, sigma = model(tokens)
        loss = Z.mean() + sigma.mean()
        loss.backward()
        assert tokens.grad is not None, "No gradient through HAA-UQ"

    # ── Config validation ─────────────────────────────────────
    def test_invalid_num_heads_raises(self):
        """embed_dim must be divisible by num_heads."""
        with pytest.raises((ValueError, AssertionError)):
            HAAUQ(embed_dim=256, num_heads=7)  # 256 % 7 != 0
