"""
Actor Network — Gaussian policy pi_theta(a_t | s_t).
Implements Eq. 60-61: a_t ~ N(mu_theta(s_t), Sigma_theta)
"""

import torch
import torch.nn as nn
import numpy as np


LOG_STD_MIN = -5.0
LOG_STD_MAX =  2.0


class Actor(nn.Module):
    """
    Gaussian actor for continuous UAV control.
    Output: [v_x (forward speed), omega_z (yaw rate)]
    """

    def __init__(self,
                 latent_dim: int  = 256,
                 action_dim: int  = 2,
                 hidden_sizes: list = None,
                 action_scale: list = None):
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = [256, 256]
        if action_scale is None:
            action_scale = [2.5, 2.094]   # max v_x (m/s), max omega_z (rad/s)

        # Register action scale as buffer
        self.register_buffer('action_scale',
                             torch.tensor(action_scale, dtype=torch.float32))

        # Shared MLP backbone
        layers = []
        in_dim = latent_dim
        for h in hidden_sizes:
            layers += [nn.Linear(in_dim, h), nn.LayerNorm(h), nn.Tanh()]
            in_dim = h
        self.net = nn.Sequential(*layers)

        # Mean and log-std heads
        self.mean_head    = nn.Linear(in_dim, action_dim)
        self.log_std_head = nn.Linear(in_dim, action_dim)

        # Initialize output layer with small weights for stable early training
        nn.init.uniform_(self.mean_head.weight,    -3e-3, 3e-3)
        nn.init.uniform_(self.mean_head.bias,      -3e-3, 3e-3)
        nn.init.uniform_(self.log_std_head.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.log_std_head.bias,   -3e-3, 3e-3)

    def forward(self, s_t: torch.Tensor):
        """
        Args:
            s_t: (B, latent_dim) — unified latent state
        Returns:
            mean:    (B, action_dim) — scaled action mean
            log_std: (B, action_dim) — clamped log std
        """
        feat    = self.net(s_t)
        mean    = torch.tanh(self.mean_head(feat)) * self.action_scale
        log_std = self.log_std_head(feat).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def get_action(self, s_t: torch.Tensor, deterministic: bool = False):
        """
        Sample action and compute log probability.
        Returns:
            action:   (B, action_dim)
            log_prob: (B,)
            mean:     (B, action_dim)
        """
        mean, log_std = self.forward(s_t)
        std = log_std.exp()
        dist = torch.distributions.Normal(mean, std)

        if deterministic:
            action = mean
        else:
            action = dist.rsample()                          # reparameterized sample

        # Clamp to action bounds
        action = action.clamp(-self.action_scale, self.action_scale)

        log_prob = dist.log_prob(action).sum(dim=-1)         # (B,)
        return action, log_prob, mean
