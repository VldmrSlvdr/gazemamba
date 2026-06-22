#!/usr/bin/env python
"""Evaluate a trained GazeMamba checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from gazemamba.config import load_config, resolve_path
from gazemamba.data import build_dataloaders
from gazemamba.engine import run_epoch
from gazemamba.model import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(cfg).to(device)
    checkpoint = torch.load(resolve_path(args.checkpoint), map_location=device)
    model.load_state_dict(checkpoint["model"] if "model" in checkpoint else checkpoint)
    loaders = build_dataloaders(cfg, require_gaze=model.use_gaze)
    criterion = nn.CrossEntropyLoss()
    metrics = run_epoch(model, loaders[args.split], criterion, optimizer=None, device=device, use_gaze=model.use_gaze, train=False)
    print(json.dumps(metrics, indent=2))
    if args.output_json:
        out = resolve_path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2)


if __name__ == "__main__":
    main()

