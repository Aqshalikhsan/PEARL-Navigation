"""
CNN Encoder — local spatial feature extractor with multi-scale pyramid.
Backbone: ResNet-50 pretrained, outputs features at 3 spatial scales.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from einops import rearrange


class CNNEncoder(nn.Module):
    """
    Multi-scale CNN feature extractor based on ResNet-50.

    Outputs feature maps at 3 scales for hierarchical processing in HAA-UQ.
    F_t = CNN(o_t)  — per paper Section IV.B
    """

    def __init__(
        self,
        backbone: str = "resnet50",
        pretrained: bool = True,
        embed_dim: int = 256,
        num_scales: int = 3,
    ):
        super().__init__()
        self.num_scales = num_scales
        self.embed_dim = embed_dim

        # ── Build backbone ──────────────────────────────────────────────
        if backbone == "resnet50":
            base = models.resnet50(
                weights="IMAGENET1K_V1" if pretrained else None)
            layer_channels = [256, 512, 1024]  # layer1/2/3 output channels
        elif backbone == "resnet18":
            base = models.resnet18(
                weights="IMAGENET1K_V1" if pretrained else None)
            layer_channels = [64, 128, 256]
        elif backbone == "resnet101":
            base = models.resnet101(
                weights="IMAGENET1K_V1" if pretrained else None)
            layer_channels = [256, 512, 1024]
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.stem = nn.Sequential(
            base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1  # 1/4 resolution
        self.layer2 = base.layer2  # 1/8
        self.layer3 = base.layer3  # 1/16

        # ── Project each scale to embed_dim ─────────────────────────────
        self.proj_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(c, embed_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(embed_dim),
                    nn.GELU(),
                )
                for c in layer_channels[:num_scales]
            ]
        )

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, 3, H, W)  — monocular RGB frame
        Returns:
            features: list of (B, embed_dim, H_l, W_l) at each scale l
        """
        x = self.stem(x)
        scales = []

        x = self.layer1(x)
        if self.num_scales >= 1:
            scales.append(self.proj_layers[0](x))

        x = self.layer2(x)
        if self.num_scales >= 2:
            scales.append(self.proj_layers[1](x))

        x = self.layer3(x)
        if self.num_scales >= 3:
            scales.append(self.proj_layers[2](x))

        return scales  # list[ (B, D, H_l, W_l) ]
