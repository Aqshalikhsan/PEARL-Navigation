"""
Critic Network — state-value function V_phi(s_t).
Used for advantage estimation in PPO.
"""

import torch
import torch.nn as nn


class Critic(nn.Module):
    """
    State-value critic V_psi(s_t) for PPO advantage estimation.
    """

    def __init__(self, latent_dim: int = 256, hidden_sizes: list = None):
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = [256, 256]

        layers = []
        in_dim = latent_dim
        for h in hidden_sizes:
            layers += [nn.Linear(in_dim, h), nn.LayerNorm(h), nn.Tanh()]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

        # Small init for output layer
        nn.init.uniform_(self.net[-1].weight, -3e-3, 3e-3)
        nn.init.uniform_(self.net[-1].bias,   -3e-3, 3e-3)

    def forward(self, s_t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            s_t: (B, latent_dim)
        Returns:
            value: (B,) — scalar value estimate
        """
        return self.net(s_t).squeeze(-1)
