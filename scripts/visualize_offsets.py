#!/usr/bin/env python
"""Save a simple offset-magnitude visualization for one batch."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from gazemamba.config import load_config, resolve_path
from gazemamba.data import build_dataloaders
from gazemamba.model import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(cfg).to(device).eval()
    checkpoint = torch.load(resolve_path(args.checkpoint), map_location=device)
    model.load_state_dict(checkpoint["model"] if "model" in checkpoint else checkpoint)
    loader = build_dataloaders(cfg, require_gaze=model.use_gaze)[args.split]
    batch = next(iter(loader))
    images = batch["image"].to(device)
    gaze = batch["gaze"].to(device)
    with torch.no_grad():
        _ = model(images, gaze if model.use_gaze else None)
    offset = model.refiner.last_offset_magnitude
    if offset is None:
        raise RuntimeError("No offset magnitude was recorded.")
    image = images[0].detach().cpu().permute(1, 2, 0).numpy()
    image = (image * 0.299 + 0.476).clip(0, 1)
    gaze_map = gaze[0, 0].detach().cpu().numpy()
    offset_map = offset[0, 0].detach().cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("CXR")
    axes[1].imshow(gaze_map, cmap="hot")
    axes[1].set_title("Gaze")
    axes[2].imshow(offset_map, cmap="viridis")
    axes[2].set_title("Offset magnitude")
    for ax in axes:
        ax.axis("off")
    out = resolve_path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


if __name__ == "__main__":
    main()

