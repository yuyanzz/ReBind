"""Data loading and runtime utilities."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from rebind.data import EndoVisDataset, get_train_val_split


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def seed_worker(_: int) -> None:
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def make_loaders(
    *,
    data_root: str,
    image_size: tuple[int, int],
    batch_size: int,
    val_batch_size: int,
    num_workers: int,
    seed: int,
    train: bool,
    fold: int | None = None,
    mask_type: str = "TypeSegmentation",
    copy_paste: bool = True,
    copy_paste_prob: float = 0.35,
) -> tuple[DataLoader | None, DataLoader, list[dict], list[dict]]:
    train_files, val_files = get_train_val_split(
        data_root, mask_type, fold=fold, validation_only=not train,
    )
    generator = torch.Generator().manual_seed(seed)
    loader_kwargs = dict(
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=generator,
    )
    train_loader = None
    if train:
        train_dataset = EndoVisDataset(
            train_files,
            image_size=image_size,
            augment=True,
            copy_paste=copy_paste,
            copy_paste_prob=copy_paste_prob,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            **loader_kwargs,
        )
    validation_dataset = EndoVisDataset(
        val_files,
        image_size=image_size,
        augment=False,
        cache_data=True,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        **loader_kwargs,
    )
    return train_loader, validation_loader, train_files, val_files


def device_from_argument(value: str) -> torch.device:
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(value)


def compact_metrics(metrics: dict) -> dict:
    return {
        "mc_iou": float(metrics["mc_iou"]),
        "global_iou": float(metrics["global_iou"]),
        "image_miou": float(metrics["image_miou"]),
        "ch_iou": float(metrics["ch_iou"]),
        "per_class": {
            str(key): float(value) if np.isfinite(value) else None
            for key, value in metrics["per_class"].items()
        },
    }
