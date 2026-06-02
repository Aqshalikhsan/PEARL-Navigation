"""
LSTM Belief Aggregator — temporal belief under partial observability.

Implements Algorithm 3 (Spatio-Temporal pipeline) from the paper:
  h_t, c_t = LSTM(Z_t, h_{t-1}, c_{t-1})
  d_t = Pool(D~_t ⊙ C_t)
  s_t = Phi(h_t ⊕ d_t ⊕ sigma_t)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTMBelief(nn.Module):
    """
    LSTM-based temporal belief aggregator.

    Combines:
      - Z_t  (B, embed_dim) : aliasing-aware spatial embedding from HAA-UQ
      - d_t  (B, depth_dim) : confidence-weighted depth descriptor from PI-CMDR
      - sigma_t (B, embed_dim): uncertainty vector from HAA-UQ
    → s_t (B, latent_dim): unified latent state
    """

    def __init__(self,
                 embed_dim: int = 256,
                 depth_dim: int = 64,
                 latent_dim: int = 256,
                 lstm_hidden: int = 256,
                 lstm_layers: int = 1,
                 dropout: float = 0.0):
        super().__init__()
        self.lstm_hidden = lstm_hidden
        self.lstm_layers = lstm_layers

        # LSTM takes Z_t as input
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0
        )

        # Projection: Phi(h_t ⊕ d_t ⊕ sigma_t) → s_t
        fusion_dim = lstm_hidden + depth_dim + embed_dim
        self.phi = nn.Sequential(
            nn.Linear(fusion_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )

    def init_hidden(self, batch_size: int, device: torch.device):
        """Initialize hidden and cell states to zeros."""
        h0 = torch.zeros(self.lstm_layers, batch_size, self.lstm_hidden, device=device)
        c0 = torch.zeros(self.lstm_layers, batch_size, self.lstm_hidden, device=device)
        return h0, c0

    def forward(self,
                Z_t: torch.Tensor,
                d_t: torch.Tensor,
                sigma_t: torch.Tensor,
                hidden: tuple = None):
        """
        Args:
            Z_t:    (B, embed_dim)  — HAA-UQ spatial embedding
            d_t:    (B, depth_dim)  — confidence-weighted depth descriptor
            sigma_t:(B, embed_dim)  — uncertainty vector
            hidden: (h, c) or None  — previous LSTM state
        Returns:
            s_t:    (B, latent_dim) — unified latent state
            hidden: (h_t, c_t)     — new LSTM state
            delta_h:(B,)           — belief drift ||h_t - h_{t-1}||_2
        """
        B = Z_t.size(0)
        if hidden is None:
            hidden = self.init_hidden(B, Z_t.device)

        h_prev = hidden[0][-1]  # (B, lstm_hidden) — last layer hidden

        # LSTM step: (B, 1, embed_dim) → (B, 1, lstm_hidden)
        Z_in = Z_t.unsqueeze(1)                           # add seq dim
        lstm_out, hidden = self.lstm(Z_in, hidden)
        h_t = lstm_out.squeeze(1)                         # (B, lstm_hidden)

        # Belief drift: ||h_t - h_{t-1}||_2  (for PGET)
        delta_h = torch.norm(h_t - h_prev, p=2, dim=-1)  # (B,)

        # Fuse: s_t = Phi(h_t ⊕ d_t ⊕ sigma_t)
        fused = torch.cat([h_t, d_t, sigma_t], dim=-1)   # (B, H+depth+embed)
        s_t   = self.phi(fused)                           # (B, latent_dim)

        return s_t, hidden, delta_h
