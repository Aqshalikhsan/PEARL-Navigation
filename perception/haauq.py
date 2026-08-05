"""
HAA-UQ — Hierarchical Aliasing-Aware Attention with Uncertainty Quantification.

Implements Algorithm 1 from the paper:
  - Token similarity:   S_ij = (x_i . x_j)/(||x_i|| ||x_j||)          Eq. (13)
  - Aliasing intensity: U_i  = 1/(N-1) * sum_{j != i} I(S_ij > tau)   Eq. (14)
    counted over the N non-class tokens only, per Algorithm 1.
  - Modified attention: A~_ij = Softmax_j(Q_i K_j^T/sqrt(d_h)
                                          - mu*(U_i + U_j))          Eq. (15)
    The scale is sqrt(d_h) with d_h = d/H, since the score is formed
    per head. Note that the query term -mu*U_i is constant across j and
    therefore cancels under the row-wise Softmax (Eq. 16): attention-level
    modulation is governed by key-token ambiguity U_j. U_i is not redundant,
    it is what the uncertainty head aggregates into sigma_t.
  - Scale fusion:       Z_t = sum_l alpha_l * Z^(l), sum_l alpha_l = 1  Eq. (19)
  - Uncertainty output: sigma_t = MLP(U),
                        U = [U-bar^1, ..., U-bar^L]^T                  Eq. (20)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


# ─────────────────────────────────────────────────────────────────────────────
class AliasingAwareAttention(nn.Module):
    """
    Single-scale aliasing-aware multi-head self-attention.
    Implements Eq. (15): A~_ij = Softmax_j(Q_i K_j^T/sqrt(d_h) - mu*(U_i + U_j))
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        similarity_threshold: float = 0.85,
        uncertainty_influence: float = 0.3,
        dropout: float = 0.0,
        has_cls_token: bool = True,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        # d_h = d / H, so this is 1/sqrt(d_h) as in Eq. (15)
        self.scale = self.head_dim**-0.5
        self.tau = similarity_threshold
        self.mu = uncertainty_influence
        self.has_cls_token = has_cls_token

        self.to_qkv = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def _compute_aliasing_intensity(self, x: torch.Tensor) -> torch.Tensor:
        """
        Per-token aliasing intensity U_i, Eqs. (13)-(14).

        Algorithm 1 counts similar tokens among the N *non-class* tokens and
        normalises by (N-1). The class token is a learned summary slot, not a
        patch of the scene, so it is excluded from both the count and the
        normaliser and is assigned U = 0; it still receives attention through
        the key term of the other tokens.

        Args:
            x: (B, N_total, D) token embeddings; index 0 is the class token
               when has_cls_token is set.
        Returns:
            U: (B, N_total) aliasing intensity in [0,1]
        """
        patches = x[:, 1:] if self.has_cls_token else x  # (B, N, D)
        N = patches.size(1)

        # Cosine similarity S_ij = (x_i · x_j) / (||x_i|| ||x_j||)   Eq. (13)
        x_norm = F.normalize(patches, dim=-1)
        S = torch.bmm(x_norm, x_norm.transpose(1, 2))  # (B, N, N)

        # Drop the diagonal: Eq. (14) sums over j != i
        mask = torch.eye(N, device=x.device, dtype=torch.bool).unsqueeze(0)
        S = S.masked_fill(mask, 0.0)

        # U_i = n_i / (N - 1)                                        Eq. (14)
        U = (S > self.tau).float().sum(dim=-1) / max(N - 1, 1)  # (B, N)

        if self.has_cls_token:
            cls_u = U.new_zeros(U.size(0), 1)
            U = torch.cat([cls_u, U], dim=1)  # (B, N+1)
        return U

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, N, D)
        Returns:
            out: (B, N, D)
            U:   (B, N)  aliasing intensity per token
        """
        B, N, D = x.shape

        # Compute aliasing intensity
        U = self._compute_aliasing_intensity(x)  # (B, N)

        # Standard QKV projection
        qkv = self.to_qkv(x).chunk(3, dim=-1)  # 3 x (B, N, D)
        q, k, v = map(
            lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.num_heads), qkv
        )

        # Raw attention scores
        attn = torch.einsum("bhid,bhjd->bhij", q, k) * self.scale  # (B,H,N,N)

        # Aliasing penalty: subtract mu*(U_i + U_j) for each head
        U_exp = U.unsqueeze(1).unsqueeze(-1)  # (B, 1, N, 1)
        U_exp_T = U.unsqueeze(1).unsqueeze(-2)  # (B, 1, 1, N)
        attn = attn - self.mu * (U_exp + U_exp_T)

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Weighted sum
        out = torch.einsum("bhij,bhjd->bhid", attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.proj(out)

        return out, U


# ─────────────────────────────────────────────────────────────────────────────
class TransformerBlock(nn.Module):
    """Standard transformer block with aliasing-aware attention."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        similarity_threshold: float = 0.85,
        uncertainty_influence: float = 0.3,
        dropout: float = 0.1,
        has_cls_token: bool = True,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = AliasingAwareAttention(
            embed_dim,
            num_heads,
            similarity_threshold,
            uncertainty_influence,
            dropout,
            has_cls_token=has_cls_token,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        attn_out, U = self.attn(self.norm1(x))
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, U


# ─────────────────────────────────────────────────────────────────────────────
class SingleScaleHAAUQ(nn.Module):
    """
    HAA-UQ applied to a single scale feature map.
    Converts spatial feature map → token sequence → transformer → embedding.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        mlp_ratio: float = 4.0,
        similarity_threshold: float = 0.85,
        uncertainty_influence: float = 0.3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim

        # Positional encoding (learned)
        # Max spatial size after CNN = 14x14 for 224x224 input at 1/16
        self.max_tokens = 14 * 14
        self.pos_embed = nn.Parameter(torch.zeros(1, self.max_tokens + 1, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim,
                    num_heads,
                    mlp_ratio,
                    similarity_threshold,
                    uncertainty_influence,
                    dropout,
                    has_cls_token=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, feat: torch.Tensor):
        """
        Args:
            feat: (B, D, H, W) — CNN feature map at one scale
        Returns:
            Z:   (B, D)  — CLS token embedding
            U:   (B, N)  — aliasing intensity from last block
        """
        B, D, H, W = feat.shape
        N = H * W

        # Flatten spatial dims → token sequence
        x = rearrange(feat, "b d h w -> b (h w) d")  # (B, N, D)

        # Prepend CLS token
        cls = repeat(self.cls_token, "1 1 d -> b 1 d", b=B)
        x = torch.cat([cls, x], dim=1)  # (B, N+1, D)

        # Add positional encoding (interpolate if needed)
        if N + 1 <= self.pos_embed.size(1):
            x = x + self.pos_embed[:, : N + 1, :]
        else:
            pe = F.interpolate(
                self.pos_embed.transpose(1, 2),
                size=N + 1,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)
            x = x + pe

        # Transformer blocks
        U_last = None
        for block in self.blocks:
            x, U_last = block(x)

        x = self.norm(x)
        Z = x[:, 0]  # CLS token as scale embedding

        # U_last corresponds to non-CLS tokens
        U_tokens = U_last[:, 1:]  # (B, N)

        return Z, U_tokens


# ─────────────────────────────────────────────────────────────────────────────
class HAAUQ(nn.Module):
    """
    Full HAA-UQ module (Algorithm 1, Fig. 2 in paper).

    Hierarchical multi-scale attention with:
      - Per-scale aliasing-aware attention
      - Learned scale weights alpha_l
      - Uncertainty head: sigma_t = MLP(U)
      - Classification head for perception training
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        num_scales: int = 3,
        mlp_ratio: float = 4.0,
        similarity_threshold: float = 0.85,
        uncertainty_influence: float = 0.3,
        uncertainty_head_hidden: int = 128,
        num_classes: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_scales = num_scales
        self.embed_dim = embed_dim

        # One transformer stack per scale
        self.scale_transformers = nn.ModuleList(
            [
                SingleScaleHAAUQ(
                    embed_dim,
                    num_heads,
                    num_layers,
                    mlp_ratio,
                    similarity_threshold,
                    uncertainty_influence,
                    dropout,
                )
                for _ in range(num_scales)
            ]
        )

        # Learned scale fusion weights alpha_l, softmaxed so sum_l alpha_l = 1
        # as required by Eq. (19).
        self.scale_weights = nn.Parameter(torch.ones(num_scales) / num_scales)

        # Uncertainty head: sigma_t = MLP(U)  (Eq. 20).
        # Input is the per-scale aliasing-intensity vector U (one entry per
        # scale), so sigma_t preserves the hierarchical aliasing structure
        # rather than being driven by a single collapsed scalar.
        self.uncertainty_head = nn.Sequential(
            nn.Linear(num_scales, uncertainty_head_hidden),
            nn.GELU(),
            nn.Linear(uncertainty_head_hidden, embed_dim),
        )

        # Classification head for supervised training
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, features: list):
        """
        Args:
            features: list of (B, D, H_l, W_l)  — from CNNEncoder
        Returns:
            Z_t:     (B, D)   — fused aliasing-aware embedding
            sigma_t: (B, D)   — uncertainty vector
            logits:  (B, C)   — classification logits (for training)
        """
        alpha = F.softmax(self.scale_weights, dim=0)  # ensure sum=1

        Z_fused = None
        U_scale_list = []

        for l, (transformer, feat) in enumerate(
            zip(self.scale_transformers, features[: self.num_scales])
        ):
            Z_l, U_l = transformer(feat)  # (B,D), (B,N_l)
            U_scale_list.append(U_l.mean(dim=-1, keepdim=True))  # (B,1) per scale

            if Z_fused is None:
                Z_fused = alpha[l] * Z_l
            else:
                Z_fused = Z_fused + alpha[l] * Z_l

        # Per-scale mean aliasing intensities form U = [U-bar^1..U-bar^L]^T,
        # the fixed-width input of the uncertainty head (Eq. 20).  Downstream
        # consumers take the mean magnitude sigma-bar_t of Eq. (21).
        U_feat = torch.cat(U_scale_list, dim=-1)  # (B, num_scales_used)
        if U_feat.size(-1) < self.num_scales:
            pad = U_feat.new_zeros(U_feat.size(0), self.num_scales - U_feat.size(-1))
            U_feat = torch.cat([U_feat, pad], dim=-1)

        sigma_t = self.uncertainty_head(U_feat)  # (B, D)
        logits = self.classifier(Z_fused)  # (B, C)

        return Z_fused, sigma_t, logits
