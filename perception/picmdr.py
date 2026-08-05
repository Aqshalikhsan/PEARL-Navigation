"""
PI-CMDR — Physics-Informed Cross-Modal Depth Refinement.

Implements Algorithm 2 from the paper:
  1. D_t = DepthNet(o_t)                                          Eq. (23)
  2. Photometric residual, formed WITHOUT explicit correspondence:
     frame t+1 is warped into the frame of t by sampling it at the
     predicted locations p^_{t+1}, and the discrepancy is measured on
     image intensities,
        epsilon_t(p) = || I_t(p) - I_{t+1}(p^_{t+1}(p)) ||_1       Eq. (27)
  3. Reprojection loss over the valid-pixel set V_t:
        L_reproj(D) = sum_{p in V_t} epsilon_t(p)^2                Eq. (30)
  4. Physics-informed correction, fixed-budget gradient descent:
        D^(n+1) = D^(n) - gamma_d * grad_D L_reproj(D^(n))         Eq. (31)
  5. Confidence: C_t(p) = exp(-beta * epsilon_t(p))                Eq. (32)
  6. Depth descriptor: z^D_t = GlobalAvgPool(D~_t ⊙ C_t)           Eq. (38)

Note on step 2: the residual is photometric, not geometric. No optical flow
or feature matching runs at inference, so there is no measured p_{t+1} to
difference against; depth enters only through where the warp samples.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
class DepthProjector(nn.Module):
    """
    Handles 3D projection / reprojection geometry.
    Implements Eqs. (24)-(26) from the paper.
    """

    def __init__(
        self,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        width: int = 640,
        height: int = 480,
    ):
        super().__init__()
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.W = width
        self.H = height

        # Build pixel coordinate grids (fixed)
        u = torch.arange(width, dtype=torch.float32)
        v = torch.arange(height, dtype=torch.float32)
        grid_v, grid_u = torch.meshgrid(v, u, indexing="ij")  # (H,W)
        # .contiguous(): meshgrid returns non-contiguous (broadcast) views whose
        # elements share memory, which makes load_state_dict's in-place copy_
        # fail. Storing contiguous buffers keeps checkpoints loadable.
        self.register_buffer("grid_u", grid_u.contiguous())
        self.register_buffer("grid_v", grid_v.contiguous())

    def depth_to_3d(self, depth: torch.Tensor) -> torch.Tensor:
        """
        Back-project depth map to 3D points.
        X_t = D_t(p) * K^{-1} * p~   (Eq. 24)
        Args:
            depth: (B, 1, H, W)
        Returns:
            pts3d: (B, 3, H, W)
        """
        B = depth.size(0)
        X = (self.grid_u - self.cx) / self.fx * depth.squeeze(1)  # (B,H,W)
        Y = (self.grid_v - self.cy) / self.fy * depth.squeeze(1)
        Z = depth.squeeze(1)
        return torch.stack([X, Y, Z], dim=1)  # (B, 3, H, W)

    def project_3d_to_2d(self, pts3d: torch.Tensor) -> torch.Tensor:
        """
        Project 3D points to image plane.
        p^_{t+1} = pi(K * X^_{t+1})   (Eq. 26)
        Args:
            pts3d: (B, 3, H, W)
        Returns:
            uv: (B, H, W, 2)  — pixel coords in [-1,1] for grid_sample
        """
        X, Y, Z = pts3d[:, 0], pts3d[:, 1], pts3d[:, 2]
        Z_safe = Z.clamp(min=1e-3)
        u = self.fx * X / Z_safe + self.cx
        v = self.fy * Y / Z_safe + self.cy
        # Normalize to [-1, 1] for F.grid_sample
        u_norm = 2.0 * u / (self.W - 1) - 1.0
        v_norm = 2.0 * v / (self.H - 1) - 1.0
        return torch.stack([u_norm, v_norm], dim=-1)  # (B, H, W, 2)

    def transform_3d(self, pts3d: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        """
        Apply rigid transformation T to 3D points.
        X~_{t+1} = T_{t→t+1} * X~_t   (Eq. 25)
        Args:
            pts3d: (B, 3, H, W)
            T:     (B, 4, 4)  — SE3 transformation
        Returns:
            pts3d_transformed: (B, 3, H, W)
        """
        B, _, H, W = pts3d.shape
        pts_flat = pts3d.view(B, 3, -1)  # (B, 3, HW)
        ones = torch.ones(B, 1, H * W, device=pts3d.device)
        pts_hom = torch.cat([pts_flat, ones], dim=1)  # (B, 4, HW)
        pts_t = torch.bmm(T[:, :3, :], pts_hom)  # (B, 3, HW)
        return pts_t.view(B, 3, H, W)


# ─────────────────────────────────────────────────────────────────────────────
class DepthConfidenceHead(nn.Module):
    """
    Lightweight MLP to produce a confidence-weighted global depth descriptor.
    Maps D~_t ⊙ C_t → z^D_t  (Eq. 38)
    """

    def __init__(self, output_dim: int = 64):
        super().__init__()
        self.output_dim = output_dim
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, output_dim))

    def forward(self, depth_conf: torch.Tensor) -> torch.Tensor:
        """
        Args:
            depth_conf: (B, 1, H, W) — D~_t ⊙ C_t confidence-weighted depth
        Returns:
            d_t: (B, output_dim)
        """
        pooled = self.pool(depth_conf).squeeze(-1).squeeze(-1)  # (B, 1)
        d_t = self.mlp(pooled)  # (B, output_dim)
        return d_t


# ─────────────────────────────────────────────────────────────────────────────
class PICMDR(nn.Module):
    """
    Physics-Informed Cross-Modal Depth Refinement module.
    Wraps any DepthNet and adds motion-consistent refinement.
    """

    def __init__(
        self,
        depth_net: nn.Module,
        fx: float = 320.0,
        fy: float = 320.0,
        cx: float = 320.0,
        cy: float = 240.0,
        width: int = 640,
        height: int = 480,
        refinement_step: float = 0.01,
        confidence_beta: float = 5.0,
        confidence_threshold: float = 0.5,
        refinement_iterations: int = 3,
        depth_output_dim: int = 64,
    ):
        super().__init__()
        self.depth_net = depth_net
        self.projector = DepthProjector(fx, fy, cx, cy, width, height)
        self.gamma = refinement_step
        self.beta = confidence_beta
        self.tau_c = confidence_threshold
        self.n_iter = refinement_iterations
        self.desc_head = DepthConfidenceHead(output_dim=depth_output_dim)
        # Auxiliary scale-prediction head: gives the descriptor head a training
        # signal in Stage-2 (predict mean scene depth from d_t), so the learned
        # confidence-weighted descriptor is optimized instead of left random.
        self.aux_scale_head = nn.Linear(depth_output_dim, 1)

    def _pose_from_action(self, action: torch.Tensor, dt: float = 0.1) -> torch.Tensor:
        """
        Approximate SE3 transformation from planar drone action.
        action: (B, 2) — [v_x, omega_z]
        Returns T: (B, 4, 4)
        """
        B = action.size(0)
        vx, wz = action[:, 0], action[:, 1]  # forward speed, yaw rate (rad/s)

        T = torch.eye(4, device=action.device).unsqueeze(0).repeat(B, 1, 1)
        T[:, 0, 3] = vx * dt  # forward translation
        cos_w = torch.cos(wz * dt)
        sin_w = torch.sin(wz * dt)
        T[:, 0, 0] = cos_w
        T[:, 0, 1] = -sin_w
        T[:, 1, 0] = sin_w
        T[:, 1, 1] = cos_w
        return T

    def _reprojection_loss(
        self,
        depth: torch.Tensor,
        img_t: torch.Tensor,
        img_t1: torch.Tensor,
        T: torch.Tensor,
    ) -> tuple:
        """
        Photometric reprojection loss and the per-pixel residual it is built
        from.

        The residual is measured on image intensities after warping, not
        between pixel coordinates, so no correspondence has to be established:

            epsilon_t(p) = || I_t(p) - I_{t+1}(p^_{t+1}(p)) ||_1     Eq. (27)

        and the loss is the squared residual summed over the valid-pixel set,

            L_reproj(D) = sum_{p in V_t} epsilon_t(p)^2              Eq. (30)

        Returns the loss together with the per-pixel residual, which the
        confidence map of Eq. (32) consumes directly.
        """
        # Back-project
        pts3d = self.projector.depth_to_3d(depth)  # (B,3,H,W)
        pts3d_t = self.projector.transform_3d(pts3d, T)  # (B,3,H,W)
        uv_proj = self.projector.project_3d_to_2d(pts3d_t)  # (B,H,W,2)

        # Sample img_{t+1} at projected locations
        img_sampled = F.grid_sample(
            img_t1, uv_proj, mode="bilinear", padding_mode="border", align_corners=True
        )  # (B, C, H, W)

        # Valid-pixel set V_t. A pixel contributes to the residual only if its
        # reprojection lands inside the image and in front of the camera. Border
        # padding otherwise silently substitutes edge pixels for out-of-view
        # content, which produces a residual that carries no depth information.
        in_bounds = (uv_proj.abs() <= 1.0).all(dim=-1)  # (B,H,W)
        in_front = pts3d_t[:, 2] > 0.0  # (B,H,W)
        valid = (in_bounds & in_front).unsqueeze(1).float()  # (B,1,H,W)

        # Per-pixel photometric residual: the L1 norm over colour channels of
        # Eq. (27), zeroed outside V_t so excluded pixels contribute nothing.
        err = (img_t - img_sampled).abs().mean(dim=1, keepdim=True)  # (B,1,H,W)
        err = err * valid

        # L_reproj is the SUM of SQUARED residuals over V_t, per Eq. (30).
        # The sum is taken per sample and averaged over the batch so that the
        # loss does not scale with batch size; within a sample it is the
        # unnormalised sum the paper specifies. Because each pixel's depth
        # affects only its own residual, this leaves the per-pixel gradient
        # local: dL/dD(p) = 2*eps(p)*d eps(p)/dD(p).
        L_repr = (err**2).sum(dim=[1, 2, 3]).mean()
        return L_repr, err

    def forward(
        self,
        img_t: torch.Tensor,
        img_t1: torch.Tensor = None,
        action: torch.Tensor = None,
        dt: float = 0.1,
    ):
        """
        Args:
            img_t:   (B, 3, H, W) — current frame
            img_t1:  (B, 3, H, W) — next frame (None during eval/deploy)
            action:  (B, 2)       — [v_x, omega_z] current action
            dt:      float        — time step
        Returns:
            D_refined:   (B, 1, H, W)  — physics-refined depth D~_t
            C_t:         (B, 1, H, W)  — pixel-wise confidence map
            C_bar:       (B,)          — global confidence scalar
            amb_ratio:   (B,)          — ambiguous pixel ratio
            d_t:         (B, depth_dim)— confidence-weighted descriptor
            L_reproj:    scalar or 0   — reprojection loss (for training)
        """
        # Step 1: Initial depth estimate
        D_t = self.depth_net(img_t)  # (B, 1, H, W)
        if D_t.dim() == 3:
            D_t = D_t.unsqueeze(1)

        L_reproj = torch.tensor(0.0, device=img_t.device)

        # Gradients flow into the DepthNet only when we are in train mode, inside
        # a grad-enabled context (i.e. Stage-2 train_picmdr), AND the DepthNet
        # actually produced a grad-bearing output. During PPO rollouts the module
        # runs under torch.no_grad(), and a frozen / parameter-free depth net has
        # no gradient to receive; both cases fall back to the inference-style
        # refinement that optimizes depth *values* only.
        differentiable = (
            self.training and torch.is_grad_enabled() and D_t.requires_grad
        )

        if img_t1 is not None and action is not None:
            T = self._pose_from_action(action, dt)  # (B, 4, 4)

            # enable_grad lets torch.autograd.grad work even when forward is
            # called under no_grad (the inner refinement always needs a graph).
            with torch.enable_grad():
                if differentiable:
                    # Differentiable unrolled refinement: start from the
                    # *attached* D_t and keep every gradient-descent step in the
                    # autograd graph (create_graph=True). The refined depth then
                    # depends on the DepthNet parameters, so L_reproj / L_gt /
                    # L_smooth in train_picmdr actually update the network.
                    # (Previously D_t was detached here, silently blocking ALL
                    # gradient to the depth network — training was a no-op.)
                    D_refined = D_t
                    for _ in range(self.n_iter):
                        L_repr_iter, eps = self._reprojection_loss(
                            D_refined, img_t, img_t1, T
                        )
                        grad_D = torch.autograd.grad(
                            L_repr_iter, D_refined, create_graph=True
                        )[0]
                        D_refined = D_refined - self.gamma * grad_D
                    L_reproj, eps = self._reprojection_loss(
                        D_refined, img_t, img_t1, T
                    )
                else:
                    # Inference-time refinement (Eq. 31): optimize the depth map
                    # values only, no gradient to network parameters.
                    D_refined = D_t.detach().clone().requires_grad_(True)
                    for _ in range(self.n_iter):
                        L_repr_iter, eps = self._reprojection_loss(
                            D_refined, img_t, img_t1, T
                        )
                        grad_D = torch.autograd.grad(L_repr_iter, D_refined)[0]
                        D_refined = (
                            (D_refined - self.gamma * grad_D)
                            .detach()
                            .requires_grad_(True)
                        )
                    L_reproj, eps = self._reprojection_loss(
                        D_refined, img_t, img_t1, T
                    )

            if not differentiable:
                D_refined = D_refined.detach()
                eps = eps.detach()
                L_reproj = L_reproj.detach()
        else:
            # No motion pair available: skip refinement entirely.
            D_refined = D_t if differentiable else D_t.detach()
            eps = torch.zeros_like(D_t)

        # Step 2: Pixel-wise confidence  C_t(p) = exp(-beta * epsilon_t(p))  (Eq. 32)
        C_t = torch.exp(-self.beta * eps)  # (B, 1, H, W)

        # Step 3: Global confidence C-bar_t  (Eq. 33)
        C_bar = C_t.mean(dim=[1, 2, 3])  # (B,)

        # Step 4: Ambiguous ratio  (Eq. 34)
        amb_ratio = (C_t < self.tau_c).float().mean(dim=[1, 2, 3])  # (B,)

        # Step 5: Confidence-weighted depth descriptor  z^D_t = Pool(D~_t ⊙ C_t)  (Eq. 38)
        depth_conf = D_refined * C_t  # (B, 1, H, W)
        d_t = self.desc_head(depth_conf)  # (B, depth_dim)

        return D_refined, C_t, C_bar, amb_ratio, d_t, L_reproj
