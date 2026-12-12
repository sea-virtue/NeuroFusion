"""SpatialSoftmax RGB visual encoders for Diffusion Policy slow tracking.

Following Chi et al. (Diffusion Policy, RSS 2023), uses GroupNorm + SpatialSoftmax
instead of Global Average Pooling so the 128-dim visual token preserves precise
2D spatial coordinates of moving targets for SlowContactMemory.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SpatialSoftmax(nn.Module):
    """Differentiable 2D Spatial Softmax mapping [B, C, H, W] -> expected (x, y) [+ optional 2nd moments].

    When include_second_moments=True, also outputs (var_xx - var_yy, 2 * cov_xy) per channel,
    which analytically encode 180-degree symmetric orientation (cos 2*yaw, sin 2*yaw) of elongated targets.
    """

    def __init__(self, temperature: float = 1.0, include_second_moments: bool = False):
        super().__init__()
        self.temperature = float(temperature)
        self.include_second_moments = bool(include_second_moments)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        B, C, H, W = feat.shape
        device, dtype = feat.device, feat.dtype
        pos_y, pos_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype),
            torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype),
            indexing="ij",
        )
        px = pos_x.reshape(1, 1, H * W)
        py = pos_y.reshape(1, 1, H * W)
        attn = F.softmax(feat.reshape(B, C, H * W) / self.temperature, dim=-1)
        exp_x = torch.sum(attn * px, dim=-1)
        exp_y = torch.sum(attn * py, dim=-1)
        if not self.include_second_moments:
            return torch.cat((exp_x, exp_y), dim=-1)
        dx = px - exp_x.unsqueeze(-1)
        dy = py - exp_y.unsqueeze(-1)
        v_xx = torch.sum(attn * (dx * dx), dim=-1)
        v_yy = torch.sum(attn * (dy * dy), dim=-1)
        v_xy = torch.sum(attn * (dx * dy), dim=-1)
        # Scale 2nd moments (~0.01-0.25) to O(1) alongside exp_x, exp_y
        cos2_m = 4.0 * (v_xx - v_yy)
        sin2_m = 8.0 * v_xy
        return torch.cat((exp_x, exp_y, cos2_m, sin2_m), dim=-1)


class _SingleCameraSpatialConv(nn.Module):
    """Compact GroupNorm ConvNet + SpatialSoftmax for a single RGB view [B, 3, 96, 128]."""

    def __init__(self, num_keypoints: int = 32, include_second_moments: bool = False):
        super().__init__()
        layers = [
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, num_keypoints, kernel_size=3, stride=1, padding=1, bias=include_second_moments),
        ]
        if not include_second_moments:
            layers.extend([nn.GroupNorm(8, num_keypoints), nn.SiLU()])
        self.conv = nn.Sequential(*layers)
        self.spatial = SpatialSoftmax(include_second_moments=include_second_moments)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.conv(img))


class DualRGBSpatialEncoder(nn.Module):
    """Dual RealSense (fixed + wrist) SpatialSoftmax encoder outputting rgb_dim features."""

    def __init__(self, output_dim: int = 128, num_keypoints: int = 32, include_second_moments: bool = False):
        super().__init__()
        self.output_dim = output_dim
        self.include_second_moments = bool(include_second_moments)
        self.tp_enc = _SingleCameraSpatialConv(num_keypoints, include_second_moments=include_second_moments)
        self.ih_enc = _SingleCameraSpatialConv(num_keypoints, include_second_moments=include_second_moments)
        in_dim = num_keypoints * (8 if include_second_moments else 4)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.SiLU(),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, tp_rgb: torch.Tensor, ih_rgb: torch.Tensor) -> torch.Tensor:
        """Encode float [B, 3, H, W] images in [0, 1] -> [B, output_dim]."""
        f_tp = self.tp_enc(tp_rgb)
        f_ih = self.ih_enc(ih_rgb)
        return self.proj(torch.cat((f_tp, f_ih), dim=-1))
