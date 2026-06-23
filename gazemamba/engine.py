"""Training and evaluation loops."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from .metrics import multiclass_metrics


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def batch_to_device(batch: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return batch["image"].to(device), batch["target"].to(device), batch["gaze"].to(device)


def run_epoch(model, loader, criterion, optimizer, device, use_gaze: bool, train: bool) -> dict[str, float]:
    model.train(train)
    if train and optimizer is None:
        raise ValueError("optimizer is required when train=True")
    total_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    iterator = tqdm(loader, desc="train" if train else "eval", leave=False)
    for batch in iterator:
        images, targets, gaze = batch_to_device(batch, device)
        batch_size = int(targets.size(0))
        with torch.set_grad_enabled(train):
            logits = model(images, gaze if use_gaze else None)
            loss = criterion(logits, targets)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total_loss += float(loss.detach().cpu()) * batch_size
        total_samples += batch_size
        all_targets.append(targets.detach().cpu().numpy())
        all_probs.append(torch.softmax(logits.detach(), dim=1).cpu().numpy())
    targets_np = np.concatenate(all_targets)
    probs_np = np.concatenate(all_probs)
    metrics = multiclass_metrics(targets_np, probs_np)
    metrics["loss"] = total_loss / max(total_samples, 1)
    metrics["num_samples"] = float(total_samples)
    return metrics


def train_model(cfg, model, loaders, output_dir: str | Path) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    use_gaze = getattr(model, "use_gaze", False)
    training = cfg.get("training", {})
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training.get("lr", 5e-5)),
        weight_decay=float(training.get("weight_decay", 0.08)),
        betas=(float(training.get("adam_beta1", 0.9)), float(training.get("adam_beta2", 0.99))),
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=float(training.get("label_smoothing", 0.03)))
    epochs = int(training.get("epochs", 100))
    monitor = str(training.get("monitor", "auc_macro_ovr"))
    best_value = -float("inf")
    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, loaders["train"], criterion, optimizer, device, use_gaze, train=True)
        eval_key = "val" if "val" in loaders else "test"
        eval_metrics = run_epoch(model, loaders[eval_key], criterion, optimizer, device, use_gaze, train=False)
        row = {"epoch": epoch, "train": train_metrics, eval_key: eval_metrics}
        history.append(row)
        value = float(eval_metrics.get(monitor, -float("inf")))
        print(f"epoch={epoch:03d} train_acc={train_metrics['accuracy']:.2f} {eval_key}_{monitor}={value:.4f}")
        if value > best_value:
            best_value = value
            torch.save({"model": model.state_dict(), "config": cfg, "metrics": row}, output_dir / "best_model.pth")
    if "test" in loaders:
        checkpoint = torch.load(output_dir / "best_model.pth", map_location=device)
        model.load_state_dict(checkpoint["model"])
        test_metrics = run_epoch(model, loaders["test"], criterion, device=device, optimizer=None, use_gaze=use_gaze, train=False)
    else:
        test_metrics = {}
    summary = {"best_monitor": monitor, "best_value": best_value, "history": history, "test": test_metrics}
    import json

    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary
