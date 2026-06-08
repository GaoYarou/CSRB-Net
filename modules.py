"""Core neural modules for CSRB-Net.

The file contains two manuscript-driven components:
1. Classroom Structure Rectification Module (CSRM).
2. Behavior Evidence Reassembly Module (BERM).
"""
from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    """A lightweight convolution block with batch normalization and SiLU."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class ClassroomStructureRectificationModule(nn.Module):
    """Rectify classroom features using layout-aware deformable resampling.

    The module predicts horizontal and vertical offsets separately from local
    appearance, global context, and normalized spatial coordinates. The rectified
    feature is fused with the original feature through a gated residual path.
    """

    def __init__(self, in_channels: int = 256, hidden_channels: int = 256):
        super().__init__()
        self.proj = ConvBNAct(in_channels, hidden_channels, kernel_size=1)
        condition_channels = hidden_channels * 2 + 2
        self.offset_x = nn.Sequential(
            ConvBNAct(condition_channels, hidden_channels, kernel_size=3),
            nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1),
            nn.Tanh(),
        )
        self.offset_y = nn.Sequential(
            ConvBNAct(condition_channels, hidden_channels, kernel_size=3),
            nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1),
            nn.Tanh(),
        )
        self.fusion = ConvBNAct(hidden_channels * 2, hidden_channels, kernel_size=1)
        self.gate = nn.Sequential(nn.Conv2d(hidden_channels * 2, hidden_channels, kernel_size=1), nn.Sigmoid())
        self.residual = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1)

    @staticmethod
    def _coordinate_grid(batch: int, height: int, width: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        """Create normalized coordinate maps in the range [-1, 1]."""
        ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
        xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([xx, yy], dim=0).unsqueeze(0).repeat(batch, 1, 1, 1)
        return coords

    def forward(self, feature: Tensor) -> Tensor:
        b, _, h, w = feature.shape
        x = self.proj(feature)
        global_context = F.adaptive_avg_pool2d(x, 1).expand(-1, -1, h, w)
        coords = self._coordinate_grid(b, h, w, feature.device, feature.dtype)
        condition = torch.cat([x, global_context, coords], dim=1)

        # Axis-decomposed offsets are scaled to keep early training stable.
        dx = 0.20 * self.offset_x(condition)
        dy = 0.20 * self.offset_y(condition)
        base_grid = coords.permute(0, 2, 3, 1)
        offset_grid = torch.cat([dx, dy], dim=1).permute(0, 2, 3, 1)
        sample_grid = (base_grid + offset_grid).clamp(-1.0, 1.0)
        rectified = F.grid_sample(x, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)

        merged = torch.cat([x, rectified], dim=1)
        fused = self.fusion(merged)
        gate = self.gate(merged)
        return gate * fused + (1.0 - gate) * x + self.residual(rectified)


class BehaviorEvidenceReassemblyModule(nn.Module):
    """Reassemble local behavior evidence inside each candidate region.

    The module receives aligned RoI features, dynamically samples multiple local
    evidence vectors, combines them with global region semantics, and organizes
    them through cross-evidence interaction.
    """

    def __init__(self, channels: int = 256, roi_size: int = 7, num_evidence: int = 4, dropout: float = 0.1):
        super().__init__()
        self.channels = channels
        self.roi_size = roi_size
        self.num_evidence = num_evidence
        self.anchor_offsets = nn.Linear(channels, num_evidence * 2)
        self.local_fusion = nn.Sequential(
            nn.Linear(channels * 3, channels),
            nn.LayerNorm(channels),
            nn.SiLU(),
        )
        self.q_proj = nn.Linear(channels, channels)
        self.k_proj = nn.Linear(channels, channels)
        self.v_proj = nn.Linear(channels, channels)
        self.out_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(channels * 2, channels), nn.SiLU())

    def _anchors(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        """Create evenly distributed normalized evidence anchors."""
        if self.num_evidence == 1:
            anchors = torch.tensor([[0.0, 0.0]], device=device, dtype=dtype)
        else:
            xs = torch.linspace(-0.65, 0.65, self.num_evidence, device=device, dtype=dtype)
            ys = torch.sin(torch.linspace(-1.0, 1.0, self.num_evidence, device=device, dtype=dtype) * 1.5708) * 0.35
            anchors = torch.stack([xs, ys], dim=-1)
        return anchors

    def forward(self, roi_feature: Tensor) -> Tensor:
        n, c, _, _ = roi_feature.shape
        global_vec = F.adaptive_avg_pool2d(roi_feature, 1).flatten(1)
        offsets = torch.tanh(self.anchor_offsets(global_vec)).view(n, self.num_evidence, 2) * 0.35
        anchors = self._anchors(roi_feature.device, roi_feature.dtype).unsqueeze(0)
        positions = (anchors + offsets).clamp(-1.0, 1.0)

        grid = positions.view(n, self.num_evidence, 1, 2)
        sampled = F.grid_sample(roi_feature, grid, mode="bilinear", padding_mode="border", align_corners=True)
        local = sampled.squeeze(-1).permute(0, 2, 1).contiguous()
        global_expand = global_vec.unsqueeze(1).expand(-1, self.num_evidence, -1)
        deviation = local - global_expand
        local = self.local_fusion(torch.cat([local, global_expand, deviation], dim=-1))

        q = self.q_proj(local)
        k = self.k_proj(local)
        v = self.v_proj(local)
        affinity = torch.softmax(torch.matmul(q, k.transpose(1, 2)) / (c ** 0.5), dim=-1)
        interacted = torch.matmul(affinity, v) + local
        evidence_vec = interacted.mean(dim=1)
        return self.out_proj(torch.cat([evidence_vec, global_vec], dim=-1))


class SimpleBackboneFPN(nn.Module):
    """A dependency-free CNN-FPN backbone used when torchvision is unavailable.

    This implementation keeps the repository executable in clean environments.
    Users may replace it with ResNet-50-FPN without changing CSRM or BERM.
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 64, out_channels: int = 256):
        super().__init__()
        self.stage1 = nn.Sequential(ConvBNAct(in_channels, base_channels, 3, 2), ConvBNAct(base_channels, base_channels, 3, 1))
        self.stage2 = nn.Sequential(ConvBNAct(base_channels, base_channels * 2, 3, 2), ConvBNAct(base_channels * 2, base_channels * 2, 3, 1))
        self.stage3 = nn.Sequential(ConvBNAct(base_channels * 2, base_channels * 4, 3, 2), ConvBNAct(base_channels * 4, base_channels * 4, 3, 1))
        self.stage4 = nn.Sequential(ConvBNAct(base_channels * 4, base_channels * 8, 3, 2), ConvBNAct(base_channels * 8, base_channels * 8, 3, 1))
        self.lat2 = nn.Conv2d(base_channels * 2, out_channels, 1)
        self.lat3 = nn.Conv2d(base_channels * 4, out_channels, 1)
        self.lat4 = nn.Conv2d(base_channels * 8, out_channels, 1)
        self.smooth = ConvBNAct(out_channels, out_channels, 3, 1)

    def forward(self, x: Tensor) -> Tensor:
        c1 = self.stage1(x)
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)
        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest")
        return self.smooth(p2)
