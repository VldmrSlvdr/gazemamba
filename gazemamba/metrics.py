"""Classification metrics used by training and evaluation."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def multiclass_metrics(targets: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    preds = probs.argmax(axis=1)
    metrics = {
        "accuracy": float(accuracy_score(targets, preds) * 100.0),
        "precision_macro": float(precision_score(targets, preds, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(targets, preds, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(targets, preds, average="macro", zero_division=0)),
    }
    try:
        metrics["auc_macro_ovr"] = float(roc_auc_score(targets, probs, multi_class="ovr", average="macro"))
    except ValueError:
        metrics["auc_macro_ovr"] = float("nan")
    return metrics

