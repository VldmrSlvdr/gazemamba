"""Strict wrapper around the official VMamba implementation."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import resolve_path


VMAMBA_SPECS = {
    "tiny": {"depths": [2, 2, 8, 2], "dims": 96, "embed_dim": 768},
    "small": {"depths": [2, 2, 20, 2], "dims": 96, "embed_dim": 768},
    "base": {"depths": [2, 2, 20, 2], "dims": 128, "embed_dim": 1024},
}


class VMambaBackbone(nn.Module):
    """Feature extractor using official ``Backbone_VSSM``.

    This release intentionally has no fallback path. Anonymous reviewers should
    provide the official VMamba repository path and pretrained checkpoint path
    in the YAML config.
    """

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        variant = str(cfg.get("variant", "tiny"))
        if variant not in VMAMBA_SPECS:
            raise ValueError(f"Unsupported VMamba variant: {variant}. Expected one of {sorted(VMAMBA_SPECS)}")
        repo_path = cfg.get("repo_path")
        if repo_path is None:
            raise ValueError("backbone.repo_path must point to the official VMamba repository.")
        repo_path = resolve_path(repo_path)
        if not repo_path.exists():
            raise FileNotFoundError(f"VMamba repository not found: {repo_path}")
        checkpoint_path = cfg.get("pretrained_path")
        if checkpoint_path is None:
            raise ValueError("backbone.pretrained_path must point to VMamba pretrained weights.")
        checkpoint_path = resolve_path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"VMamba checkpoint not found: {checkpoint_path}")

        sys.path.insert(0, str(repo_path))
        try:
            module = importlib.import_module("vmamba")
            backbone_cls = getattr(module, "Backbone_VSSM")
        finally:
            try:
                sys.path.remove(str(repo_path))
            except ValueError:
                pass

        spec = VMAMBA_SPECS[variant]
        self.embed_dim = int(spec["embed_dim"])
        self.variant = variant
        torch.backends.cudnn.enabled = bool(cfg.get("cudnn_enabled", False))

        self.model = backbone_cls(
            patch_size=4,
            in_chans=3,
            depths=spec["depths"],
            dims=spec["dims"],
            drop_path_rate=float(cfg.get("drop_path_rate", 0.0)),
            out_indices=(3,),
            norm_layer=cfg.get("norm_layer", "ln"),
            ssm_d_state=int(cfg.get("ssm_d_state", 1)),
            ssm_ratio=float(cfg.get("ssm_ratio", 2.0 if variant != "small" else 1.0)),
            ssm_dt_rank=cfg.get("ssm_dt_rank", "auto"),
            ssm_act_layer=cfg.get("ssm_act_layer", "silu"),
            ssm_conv=int(cfg.get("ssm_conv", 3)),
            ssm_conv_bias=bool(cfg.get("ssm_conv_bias", False)),
            ssm_drop_rate=float(cfg.get("ssm_drop_rate", 0.0)),
            ssm_init=cfg.get("ssm_init", "v2"),
            forward_type=cfg.get("forward_type", "v02"),
            mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
            mlp_act_layer=cfg.get("mlp_act_layer", "gelu"),
            mlp_drop_rate=float(cfg.get("mlp_drop_rate", 0.0)),
            gmlp=bool(cfg.get("gmlp", False)),
            patch_norm=bool(cfg.get("patch_norm", True)),
            patchembed_version=cfg.get("patchembed_version", "v1"),
            downsample_version=cfg.get("downsample_version", "v2"),
            use_checkpoint=bool(cfg.get("use_checkpoint", False)),
        )
        self.model.load_pretrained(str(checkpoint_path), key=cfg.get("checkpoint_key", "model"))
        if bool(cfg.get("frozen", False)):
            for parameter in self.model.parameters():
                parameter.requires_grad = False

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        features = self.model.forward_features(images)
        if isinstance(features, list):
            features = features[0]
        if isinstance(features, dict):
            features = features.get("x_norm", features.get("x"))
        if not torch.is_tensor(features):
            raise RuntimeError("VMamba forward_features did not return a tensor/list/dict containing a tensor.")
        if features.dim() != 4:
            raise RuntimeError(f"Expected 4D VMamba feature map, got shape {tuple(features.shape)}")
        if features.shape[1] == self.embed_dim:
            return features
        if features.shape[-1] == self.embed_dim:
            return features.permute(0, 3, 1, 2).contiguous()
        raise RuntimeError(f"Cannot infer feature layout from shape {tuple(features.shape)}")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(images)
        return F.adaptive_avg_pool2d(features, 1).flatten(1)

