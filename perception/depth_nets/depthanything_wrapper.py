"""DepthAnything depth network wrapper for PI-CMDR."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthAnythingWrapper(nn.Module):
    """
    Wraps DepthAnything (via torch.hub) to produce (B,1,H,W) depth maps.
    Falls back to a lightweight CNN if hub unavailable.
    """

    def __init__(
        self, pretrained: bool = True, target_h: int = 480, target_w: int = 640
    ):
        super().__init__()
        self.target_h = target_h
        self.target_w = target_w
        self._loaded = False
        if pretrained:
            try:
                self.model = torch.hub.load(
                    "LiheYoung/Depth-Anything",
                    "DepthAnything_vitl14",
                    pretrained=True,
                    trust_repo=True,
                )
                self._loaded = True
            except Exception:
                print("[DepthAnythingWrapper] Hub load failed — using fallback CNN.")
                self.model = self._build_fallback()
        else:
            self.model = self._build_fallback()

    def _build_fallback(self):
        """Lightweight encoder-decoder depth fallback."""
        return nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear"),
            nn.Conv2d(64, 1, 3, padding=1),
            nn.Softplus(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) normalized RGB
        Returns:
            depth: (B, 1, H, W)
        """
        with torch.set_grad_enabled(self.training):
            depth = self.model(x)

        if depth.dim() == 3:
            depth = depth.unsqueeze(1)

        depth = F.interpolate(
            depth,
            size=(self.target_h, self.target_w),
            mode="bilinear",
            align_corners=False,
        )
        depth = depth.clamp(min=1e-3)
        return depth
