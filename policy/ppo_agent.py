"""
PPO Agent — integrates CNN + HAA-UQ + LSTM + PI-CMDR + Actor + Critic.

Implements the full PEARL-Nav forward pass:
  o_t → CNN → HAA-UQ → LSTM → PI-CMDR Fusion → s_t → pi_PPO(a_t | s_t)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from perception.cnn_encoder import CNNEncoder
from perception.haauq import HAAUQ
from perception.lstm_belief import LSTMBelief
from perception.picmdr import PICMDR
from policy.actor import Actor
from policy.critic import Critic


class PEARLNavAgent(nn.Module):
    """
    Full PEARL-Nav agent.
    Encapsulates the complete perception → latent state → policy pipeline.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        p_cfg = cfg.get("policy", {})
        ppo_cfg = cfg.get("ppo", {})

        embed_dim = p_cfg.get("lstm_hidden_dim", 256)
        latent_dim = p_cfg.get("latent_dim", 256)
        action_dim = p_cfg.get("action_dim", 2)
        action_scale = p_cfg.get("action_scale", [2.5, 2.094])
        depth_dim = 64  # output dim of PI-CMDR descriptor head

        # ── Perception backbone ──────────────────────────────────────────
        self.cnn = CNNEncoder(
            backbone=p_cfg.get("cnn_backbone", "resnet50"),
            pretrained=p_cfg.get("cnn_pretrained", True),
            embed_dim=embed_dim,
            num_scales=3,
        )
        self.haauq = HAAUQ(
            embed_dim=embed_dim,
            num_heads=8,
            num_layers=4,
            num_scales=3,
            similarity_threshold=0.85,
            uncertainty_influence=0.3,
            num_classes=2,
        )
        self.lstm_belief = LSTMBelief(
            embed_dim=embed_dim,
            depth_dim=depth_dim,
            latent_dim=latent_dim,
            lstm_hidden=embed_dim,
        )

        # ── Depth refinement (PI-CMDR) ───────────────────────────────────
        # DepthNet is injected externally (set via set_depth_net)
        self.picmdr = None

        # ── Optional spatial obstacle features (left/center/right min-depth) ──
        # Appended directly to the policy input so the actor gets clean WHERE-is-
        # the-obstacle info for dodging (the global pooled descriptor loses it).
        # Default 0 = paper-faithful (latent only). Vision-only (from PI-CMDR).
        self.n_sectors = p_cfg.get("spatial_sectors", 0)
        self.sector_norm = p_cfg.get("sector_norm", 8.0)

        # ── Policy ──────────────────────────────────────────────────────
        policy_in = latent_dim + self.n_sectors
        self.actor = Actor(
            policy_in, action_dim, p_cfg.get("actor_hidden", [256, 256]), action_scale
        )
        self.critic = Critic(policy_in, p_cfg.get("critic_hidden", [256, 256]))

    def set_depth_net(self, picmdr_module: PICMDR):
        """Attach PI-CMDR module (allows flexible depth backbone choice)."""
        self.picmdr = picmdr_module

    def encode(
        self,
        obs: torch.Tensor,
        obs_next: torch.Tensor = None,
        action_prev: torch.Tensor = None,
        hidden: tuple = None,
    ):
        """
        Full perception → latent state encoding.

        Args:
            obs:         (B, 3, H, W)  — current frame
            obs_next:    (B, 3, H, W)  — next frame (for PI-CMDR, None ok)
            action_prev: (B, 2)        — previous action (for PI-CMDR)
            hidden:      (h, c) LSTM state
        Returns:
            s_t:       (B, latent_dim)
            hidden:    updated LSTM state
            extras:    dict with sigma_t, C_bar, amb_ratio, delta_h
        """
        # Step 1: CNN multi-scale features
        features = self.cnn(obs)  # list[(B,D,Hl,Wl)]

        # Step 2: HAA-UQ
        Z_t, sigma_t, _ = self.haauq(features)  # (B,D), (B,D)

        # Step 3: PI-CMDR depth refinement
        D_refined = None
        if self.picmdr is not None:
            D_refined, C_t, C_bar, amb_ratio, d_t, _ = self.picmdr(
                obs, obs_next, action_prev
            )
        else:
            # Fallback: zero depth descriptor
            B = obs.size(0)
            d_t = torch.zeros(B, 64, device=obs.device)
            C_bar = torch.ones(B, device=obs.device)
            amb_ratio = torch.zeros(B, device=obs.device)

        # Step 4: LSTM temporal belief
        s_t, hidden, delta_h = self.lstm_belief(Z_t, d_t, sigma_t, hidden)

        # Step 5: append spatial obstacle sectors to the policy input (if enabled)
        sectors = None
        if self.n_sectors > 0 and D_refined is not None:
            sectors = self._sector_depth(D_refined)  # (B, n_sectors), ~[0,1]
            s_t = torch.cat([s_t, sectors], dim=-1)

        extras = dict(
            sigma_t=sigma_t, C_bar=C_bar, amb_ratio=amb_ratio, delta_h=delta_h,
            sectors=sectors,
        )
        return s_t, hidden, extras

    def _sector_depth(self, depth: torch.Tensor) -> torch.Tensor:
        """
        Left/center/right (n_sectors) obstacle closeness from the depth map.
        Splits the frame into vertical columns, takes the nearest depth in each,
        and returns closeness in [0,1] (≈1 = obstacle very near in that sector).
        """
        B, _, H, W = depth.shape
        band = depth[:, :, int(H * 0.30):int(H * 0.88), :]  # rows where trunks sit
        cols = torch.chunk(band, self.n_sectors, dim=3)
        near = torch.stack([c.amin(dim=(1, 2, 3)) for c in cols], dim=1)  # (B,n)
        return torch.clamp(1.0 - near / self.sector_norm, 0.0, 1.0)

    def act(
        self,
        obs: torch.Tensor,
        obs_next=None,
        action_prev=None,
        hidden=None,
        deterministic=False,
    ):
        """
        Full forward pass: obs → action.
        Returns:
            action:   (B, action_dim)
            log_prob: (B,)
            value:    (B,)
            hidden:   updated LSTM state
            extras:   perception signals for LPC/PGET
        """
        s_t, hidden, extras = self.encode(obs, obs_next, action_prev, hidden)
        action, log_prob, _ = self.actor.get_action(s_t, deterministic)
        value = self.critic(s_t)
        # Expose the latent state so the rollout buffer can store the *same*
        # s_t that produced this action/log_prob/value (avoids a costly and
        # incorrect re-encode with an already-advanced LSTM hidden state).
        extras["s_t"] = s_t
        return action, log_prob, value, hidden, extras

    def evaluate(
        self, obs_batch, obs_next_batch=None, action_prev_batch=None, hidden_batch=None
    ):
        """
        Evaluate stored actions for PPO update.
        Returns: values, log_probs, entropy
        """
        s_t, _, extras = self.encode(
            obs_batch, obs_next_batch, action_prev_batch, hidden_batch
        )
        mean, log_std = self.actor(s_t)
        std = log_std.exp()
        dist = torch.distributions.Normal(mean, std)

        # Will be called with stored actions from rollout buffer
        value = self.critic(s_t)
        entropy = dist.entropy().sum(dim=-1)
        return value, dist, entropy, extras
