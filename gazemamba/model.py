"""GazeMamba model: gaze-conditioned deformable routing over VMamba features."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import DeformConv2d

from .vmamba import VMambaBackbone


class DeformableRoutingRefiner(nn.Module):
    """Post-SSM local deformable refiner with optional gaze conditioning."""

    def __init__(
        self,
        channels: int,
        refiner_dim: int,
        use_gaze: bool,
        gaze_channel: int = 0,
        kernel_size: int = 3,
        init_gamma: float = 0.1,
    ):
        super().__init__()
        self.use_gaze = bool(use_gaze)
        self.gaze_channel = int(gaze_channel)
        self.kernel_size = int(kernel_size)
        offset_channels = 2 * self.kernel_size * self.kernel_size
        mask_channels = self.kernel_size * self.kernel_size
        padding = self.kernel_size // 2

        self.pre = nn.Sequential(
            nn.Conv2d(channels, refiner_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(refiner_dim),
            nn.GELU(),
        )
        guide_channels = refiner_dim + (1 if self.use_gaze else 0)
        self.offset_head = nn.Sequential(
            nn.Conv2d(guide_channels, refiner_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(refiner_dim, offset_channels, kernel_size=3, padding=1),
        )
        self.mask_head = nn.Sequential(
            nn.Conv2d(guide_channels, refiner_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(refiner_dim, mask_channels, kernel_size=3, padding=1),
        )
        self.deform = DeformConv2d(refiner_dim, refiner_dim, kernel_size=self.kernel_size, padding=padding)
        self.global_branch = nn.Sequential(
            nn.Conv2d(refiner_dim, refiner_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(refiner_dim),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(refiner_dim * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )
        self.gamma = nn.Parameter(torch.tensor(float(init_gamma)))
        self.last_offsets: torch.Tensor | None = None
        self.last_masks: torch.Tensor | None = None
        self.last_offset_magnitude: torch.Tensor | None = None
        nn.init.zeros_(self.offset_head[-1].weight)
        nn.init.zeros_(self.offset_head[-1].bias)
        nn.init.zeros_(self.mask_head[-1].weight)
        nn.init.zeros_(self.mask_head[-1].bias)

    def _select_gaze(self, gaze: torch.Tensor, target_size: tuple[int, int], dtype: torch.dtype) -> torch.Tensor:
        if gaze.dim() == 3:
            gaze = gaze.unsqueeze(1)
        if gaze.dim() != 4:
            raise ValueError(f"Expected gaze tensor with 3 or 4 dims, got {tuple(gaze.shape)}")
        if self.gaze_channel >= gaze.shape[1]:
            raise ValueError(f"gaze_channel={self.gaze_channel} but gaze has {gaze.shape[1]} channels")
        gaze = gaze[:, self.gaze_channel : self.gaze_channel + 1].to(dtype=dtype)
        return F.interpolate(gaze, size=target_size, mode="bilinear", align_corners=False)

    def forward(self, features: torch.Tensor, gaze: torch.Tensor | None = None) -> torch.Tensor:
        x = self.pre(features)
        guide = x
        if self.use_gaze:
            if gaze is None:
                raise ValueError("Gaze-conditioned routing requires a gaze tensor.")
            guide = torch.cat([x, self._select_gaze(gaze, x.shape[-2:], x.dtype)], dim=1)
        offsets = self.offset_head(guide)
        masks = torch.sigmoid(self.mask_head(guide))
        self.last_offsets = offsets.detach()
        self.last_masks = masks.detach()
        b, _, h, w = offsets.shape
        self.last_offset_magnitude = offsets.detach().view(
            b, self.kernel_size * self.kernel_size, 2, h, w
        ).norm(dim=2).mean(dim=1, keepdim=True)
        local = self.deform(x, offsets, masks)
        global_context = self.global_branch(x)
        refined = self.fuse(torch.cat([global_context, local], dim=1))
        return features + self.gamma * refined


class GazeMambaClassifier(nn.Module):
    """VMamba classifier with image-only or gaze-conditioned deformable routing."""

    def __init__(self, backbone: VMambaBackbone, cfg: dict[str, Any]):
        super().__init__()
        model_cfg = cfg.get("model", {})
        self.backbone = backbone
        self.use_gaze = str(model_cfg.get("routing", "gaze")) == "gaze"
        self.refiner = DeformableRoutingRefiner(
            channels=backbone.embed_dim,
            refiner_dim=int(model_cfg.get("refiner_dim", 128)),
            use_gaze=self.use_gaze,
            gaze_channel=int(model_cfg.get("gaze_channel", 0)),
            kernel_size=int(model_cfg.get("kernel_size", 3)),
            init_gamma=float(model_cfg.get("init_gamma", 0.1)),
        )
        self.norm = nn.LayerNorm(backbone.embed_dim)
        self.dropout = nn.Dropout(float(model_cfg.get("dropout", 0.25)))
        self.head = nn.Linear(backbone.embed_dim, int(cfg.get("num_classes", 3)))

    def forward_features(self, images: torch.Tensor, gaze: torch.Tensor | None = None) -> torch.Tensor:
        features = self.backbone.forward_features(images)
        refined = self.refiner(features, gaze if self.use_gaze else None)
        return F.adaptive_avg_pool2d(refined, 1).flatten(1)

    def forward(self, images: torch.Tensor, gaze: torch.Tensor | None = None) -> torch.Tensor:
        features = self.forward_features(images, gaze)
        return self.head(self.dropout(self.norm(features)))


def build_model(cfg: dict[str, Any]) -> GazeMambaClassifier:
    backbone = VMambaBackbone(cfg["backbone"])
    return GazeMambaClassifier(backbone, cfg)

