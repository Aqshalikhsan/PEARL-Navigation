"""MiDaS depth network wrapper for PI-CMDR."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MiDaSWrapper(nn.Module):
    """
    Wraps MiDaS (via torch.hub) to produce (B,1,H,W) depth maps
    compatible with PI-CMDR.
    """

    def __init__(self, model_type: str = "DPT_Large", pretrained: bool = True):
        super().__init__()
        self.midas = torch.hub.load(
            "intel-isl/MiDaS", model_type, pretrained=pretrained, trust_repo=True
        )
        self.target_h = 480
        self.target_w = 640

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) normalized RGB
        Returns:
            depth: (B, 1, H, W)
        """
        # MiDaS expects specific input size
        x_resized = F.interpolate(
            x, size=(384, 384), mode="bilinear", align_corners=False
        )
        with torch.set_grad_enabled(self.training):
            depth = self.midas(x_resized)  # (B, 384, 384) or (B, H, W)

        if depth.dim() == 3:
            depth = depth.unsqueeze(1)  # (B,1,H,W)

        # Resize back to original resolution
        depth = F.interpolate(
            depth,
            size=(self.target_h, self.target_w),
            mode="bilinear",
            align_corners=False,
        )
        # Normalize to positive
        depth = depth.clamp(min=1e-3)
        return depth
