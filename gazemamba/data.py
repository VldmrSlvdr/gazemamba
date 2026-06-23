"""Config-driven datasets for image and gaze-conditioned classification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import resolve_path
from .gaze import GazeColumns, GazeTable, fixation_dataframe_to_tensor


class FolderSplitDataset(Dataset):
    """Folder layout: ``root/{split}/{class_name}/*.jpg`` plus fixation CSV."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        class_names: list[str],
        image_size: int,
        gaze_csv: str | Path | None = None,
        gaze_columns: dict[str, Any] | None = None,
        gaze_grid_size: int = 56,
        gaze_mode: str = "dwell",
        require_gaze: bool = False,
    ):
        self.root = resolve_path(root)
        self.split = split
        self.class_names = list(class_names)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.image_size = int(image_size)
        self.gaze_grid_size = int(gaze_grid_size)
        self.gaze_mode = str(gaze_mode)
        self.require_gaze = bool(require_gaze)
        self.transform = transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.476, 0.476, 0.476], std=[0.299, 0.299, 0.299]),
            ]
        )

        self.samples: list[tuple[Path, int, str]] = []
        for class_name in self.class_names:
            class_dir = self.root / split / class_name
            if not class_dir.exists():
                raise FileNotFoundError(f"Class directory does not exist: {class_dir}")
            for path in sorted(class_dir.glob("*.jpg")):
                self.samples.append((path, self.class_to_idx[class_name], path.stem))
        if not self.samples:
            raise RuntimeError(f"No .jpg samples found for split={split} under {self.root}")

        self.gaze_table: GazeTable | None = None
        if gaze_csv is not None:
            columns = GazeColumns(**(gaze_columns or {}))
            self.gaze_table = GazeTable(str(resolve_path(gaze_csv)), columns)
        elif self.require_gaze:
            raise ValueError("require_gaze=True but no data.gaze_csv was provided.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label, image_id = self.samples[index]
        with path.open("rb") as handle:
            image_pil = Image.open(handle).convert("RGB")
            original_size = image_pil.size
            image = self.transform(image_pil)

        if self.gaze_table is None:
            gaze = torch.zeros(1, self.gaze_grid_size, self.gaze_grid_size, dtype=torch.float32)
        else:
            rows = self.gaze_table.get(image_id)
            if self.require_gaze and rows.empty:
                raise RuntimeError(f"No gaze rows found for image_id={image_id}")
            gaze = fixation_dataframe_to_tensor(
                rows,
                columns=self.gaze_table.columns,
                image_size=original_size,
                grid_size=self.gaze_grid_size,
                mode=self.gaze_mode,
            )
        return {"image": image, "target": torch.tensor(label, dtype=torch.long), "gaze": gaze, "image_id": image_id}


class CsvIndexDataset(Dataset):
    """CSV index layout for custom train/val/test protocols.

    Required columns: image_path, label, split. Optional columns: image_id.
    """

    def __init__(
        self,
        csv_path: str | Path,
        split: str,
        class_names: list[str],
        image_size: int,
        gaze_csv: str | Path | None = None,
        gaze_columns: dict[str, Any] | None = None,
        gaze_grid_size: int = 56,
        gaze_mode: str = "dwell",
        require_gaze: bool = False,
    ):
        self.csv_path = resolve_path(csv_path)
        self.class_names = list(class_names)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        index = pd.read_csv(self.csv_path)
        required = {"image_path", "label", "split"}
        missing = sorted(required.difference(index.columns))
        if missing:
            raise KeyError(f"CSV index missing required columns: {missing}")
        self.index = index[index["split"].astype(str) == str(split)].reset_index(drop=True)
        if self.index.empty:
            raise RuntimeError(f"No rows with split={split} in {self.csv_path}")
        self.transform = transforms.Compose(
            [
                transforms.Resize((int(image_size), int(image_size))),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.476, 0.476, 0.476], std=[0.299, 0.299, 0.299]),
            ]
        )
        self.gaze_grid_size = int(gaze_grid_size)
        self.gaze_mode = str(gaze_mode)
        self.require_gaze = bool(require_gaze)
        self.gaze_table: GazeTable | None = None
        if gaze_csv is not None:
            columns = GazeColumns(**(gaze_columns or {}))
            self.gaze_table = GazeTable(str(resolve_path(gaze_csv)), columns)
        elif self.require_gaze:
            raise ValueError("require_gaze=True but no data.gaze_csv was provided.")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int):
        row = self.index.iloc[item]
        path = resolve_path(row["image_path"], root=self.csv_path.parent)
        label = row["label"]
        if isinstance(label, str):
            label = self.class_to_idx[label]
        image_id = str(row.get("image_id", path.stem))
        with path.open("rb") as handle:
            image_pil = Image.open(handle).convert("RGB")
            original_size = image_pil.size
            image = self.transform(image_pil)
        if self.gaze_table is None:
            gaze = torch.zeros(1, self.gaze_grid_size, self.gaze_grid_size, dtype=torch.float32)
        else:
            rows = self.gaze_table.get(image_id)
            if self.require_gaze and rows.empty:
                raise RuntimeError(f"No gaze rows found for image_id={image_id}")
            gaze = fixation_dataframe_to_tensor(
                rows,
                columns=self.gaze_table.columns,
                image_size=original_size,
                grid_size=self.gaze_grid_size,
                mode=self.gaze_mode,
            )
        return {"image": image, "target": torch.tensor(int(label), dtype=torch.long), "gaze": gaze, "image_id": image_id}


def build_dataset(cfg: dict[str, Any], split: str, require_gaze: bool) -> Dataset:
    data_cfg = cfg["data"]
    class_names = list(data_cfg["class_names"])
    image_size = int(data_cfg.get("image_size", 224))
    common = {
        "split": split,
        "class_names": class_names,
        "image_size": image_size,
        "gaze_csv": data_cfg.get("gaze_csv"),
        "gaze_columns": data_cfg.get("gaze_columns", {}),
        "gaze_grid_size": int(data_cfg.get("gaze_grid_size", 56)),
        "gaze_mode": data_cfg.get("gaze_mode", "dwell"),
        "require_gaze": require_gaze,
    }
    if data_cfg.get("index_csv"):
        return CsvIndexDataset(csv_path=data_cfg["index_csv"], **common)
    return FolderSplitDataset(root=data_cfg["root"], **common)


def build_dataloaders(cfg: dict[str, Any], require_gaze: bool) -> dict[str, DataLoader]:
    train_cfg = cfg.get("training", {})
    data_cfg = cfg["data"]
    batch_size = int(train_cfg.get("batch_size", 16))
    num_workers = int(data_cfg.get("num_workers", 4))
    splits = data_cfg.get("splits", {"train": "train", "val": "test", "test": "test"})
    loaders: dict[str, DataLoader] = {}
    for name, split in splits.items():
        dataset = build_dataset(cfg, split=split, require_gaze=require_gaze)
        loaders[name] = DataLoader(
            dataset,
            batch_size=batch_size if name == "train" else int(train_cfg.get("eval_batch_size", batch_size)),
            shuffle=(name == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=(name == "train" and bool(train_cfg.get("drop_last", False))),
        )
    return loaders

