"""Gaze embedding utilities.

The paper uses a feature-level gaze guidance map. This module converts fixation
CSV rows into dense dwell and optional temporal maps on a configurable grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import torch


@dataclass(frozen=True)
class GazeColumns:
    image_id: str = "DICOM_ID"
    x: str = "X_ORIGINAL"
    y: str = "Y_ORIGINAL"
    duration: str = "Time (in secs)"
    order: str | None = None


def _normalize_map(array: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    max_value = float(np.nanmax(array)) if array.size else 0.0
    if max_value <= eps:
        return np.zeros_like(array, dtype=np.float32)
    return (array / max_value).astype(np.float32)


def points_to_grid(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    image_width: float,
    image_height: float,
    grid_size: int,
) -> np.ndarray:
    """Bin weighted gaze points into a ``grid_size x grid_size`` map."""
    if len(x) == 0:
        return np.zeros((grid_size, grid_size), dtype=np.float32)

    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(weights) & (x >= 0) & (y >= 0)
    if not np.any(valid):
        return np.zeros((grid_size, grid_size), dtype=np.float32)

    x = x[valid].astype(np.float32)
    y = y[valid].astype(np.float32)
    weights = weights[valid].astype(np.float32)
    if float(np.nanmax(x)) <= 1.5 and float(np.nanmax(y)) <= 1.5:
        x_norm = x
        y_norm = y
    else:
        x_norm = x / max(float(image_width), 1.0)
        y_norm = y / max(float(image_height), 1.0)

    xi = np.clip((x_norm * grid_size).astype(np.int64), 0, grid_size - 1)
    yi = np.clip((y_norm * grid_size).astype(np.int64), 0, grid_size - 1)
    grid = np.zeros((grid_size, grid_size), dtype=np.float32)
    np.add.at(grid, (yi, xi), weights)
    return grid


def fixation_dataframe_to_tensor(
    fixations: pd.DataFrame,
    columns: GazeColumns,
    image_size: tuple[int, int],
    grid_size: int = 56,
    mode: str = "dwell",
) -> torch.Tensor:
    """Convert fixations for one image into gaze channels.

    ``mode`` may be:
    - ``dwell``: one channel with duration-weighted fixation density.
    - ``temporal``: one channel with fixation order weighting.
    - ``dwell_temporal_mean``: one channel averaging dwell and temporal maps.
    - ``dwell_temporal_two_channel``: two channels: dwell and temporal.
    """
    if fixations.empty:
        channels = 2 if mode == "dwell_temporal_two_channel" else 1
        return torch.zeros(channels, grid_size, grid_size, dtype=torch.float32)

    missing = [name for name in (columns.x, columns.y) if name not in fixations.columns]
    if missing:
        raise KeyError(f"Missing gaze coordinate columns: {missing}")

    x = pd.to_numeric(fixations[columns.x], errors="coerce").to_numpy(dtype=np.float32)
    y = pd.to_numeric(fixations[columns.y], errors="coerce").to_numpy(dtype=np.float32)
    if columns.duration in fixations.columns:
        duration = pd.to_numeric(fixations[columns.duration], errors="coerce").fillna(1.0).to_numpy(dtype=np.float32)
        duration = np.where(duration > 0, duration, 1.0)
    else:
        duration = np.ones(len(fixations), dtype=np.float32)

    width, height = image_size
    dwell = _normalize_map(points_to_grid(x, y, duration, width, height, grid_size))

    if columns.order is not None and columns.order in fixations.columns:
        order = pd.to_numeric(fixations[columns.order], errors="coerce").to_numpy(dtype=np.float32)
        order = np.nan_to_num(order, nan=0.0)
        order = order - float(order.min()) + 1.0 if order.size else order
    else:
        order = np.arange(1, len(fixations) + 1, dtype=np.float32)
    temporal = _normalize_map(points_to_grid(x, y, order, width, height, grid_size))

    if mode == "dwell":
        output = dwell[None, :, :]
    elif mode == "temporal":
        output = temporal[None, :, :]
    elif mode == "dwell_temporal_mean":
        output = ((dwell + temporal) * 0.5)[None, :, :]
    elif mode == "dwell_temporal_two_channel":
        output = np.stack([dwell, temporal], axis=0)
    else:
        raise ValueError(f"Unsupported gaze mode: {mode}")
    return torch.from_numpy(output.astype(np.float32))


class GazeTable:
    """Lookup table from image identifier to fixation rows."""

    def __init__(self, csv_path: str, columns: GazeColumns):
        self.columns = columns
        self.table = pd.read_csv(csv_path)
        if columns.image_id not in self.table.columns:
            raise KeyError(f"Missing gaze image id column: {columns.image_id}")
        self.table[columns.image_id] = self.table[columns.image_id].astype(str)
        self.groups = {key: value.copy() for key, value in self.table.groupby(columns.image_id)}

    def get(self, image_id: str) -> pd.DataFrame:
        return self.groups.get(str(image_id), self.table.iloc[0:0].copy())

