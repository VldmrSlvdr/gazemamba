#!/usr/bin/env python
"""Train GazeMamba from a YAML config."""

from __future__ import annotations

import argparse
from pathlib import Path

from gazemamba.config import load_config, resolve_path
from gazemamba.data import build_dataloaders
from gazemamba.engine import set_seed, train_model
from gazemamba.model import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--output-dir", default=None, help="Override output directory.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    model = build_model(cfg)
    loaders = build_dataloaders(cfg, require_gaze=model.use_gaze)
    output_dir = args.output_dir or cfg.get("output_dir")
    if output_dir is None:
        raise ValueError("Set output_dir in the config or pass --output-dir.")
    summary = train_model(cfg, model, loaders, resolve_path(output_dir))
    print(summary["test"] if summary.get("test") else summary["best_value"])


if __name__ == "__main__":
    main()

