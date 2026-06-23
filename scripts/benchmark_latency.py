#!/usr/bin/env python
"""Benchmark model-only inference latency."""

from __future__ import annotations

import argparse
import time

import torch

from gazemamba.config import load_config
from gazemamba.model import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(cfg).to(device).eval()
    image_size = int(cfg["data"].get("image_size", 224))
    gaze_size = int(cfg["data"].get("gaze_grid_size", 56))
    images = torch.randn(1, 3, image_size, image_size, device=device)
    gaze = torch.randn(1, 1, gaze_size, gaze_size, device=device)
    with torch.no_grad():
        for _ in range(args.warmup):
            _ = model(images, gaze if model.use_gaze else None)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(args.iters):
            _ = model(images, gaze if model.use_gaze else None)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    ms = 1000.0 * elapsed / float(args.iters)
    print(f"{ms:.3f} ms/case")


if __name__ == "__main__":
    main()

