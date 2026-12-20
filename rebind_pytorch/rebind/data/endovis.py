"""EndoVis dataset loading and the augmentation used to train ReBind."""

from __future__ import annotations

import random
import re
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


NUM_CLASSES = 7
IGNORE_INDEX = 255


def label_to_train_ids(label: np.ndarray) -> np.ndarray:
    label = label.astype(np.int64) - 1
    label[label < 0] = IGNORE_INDEX
    label[label >= NUM_CLASSES] = IGNORE_INDEX
    return label


def compute_class_counts(file_list: Iterable[dict], image_size: tuple[int, int] | None = None) -> torch.Tensor:
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for item in file_list:
        label = Image.open(item["label"]).convert("L")
        if image_size is not None:
            label = label.resize(tuple(image_size), Image.NEAREST)
        arr = label_to_train_ids(np.array(label, dtype=np.int64))
        for cls in range(NUM_CLASSES):
            counts[cls] += int((arr == cls).any())
    return torch.tensor(counts, dtype=torch.long)


class RareClassCopyPaste:
    """Foreground patch bank for rare-class copy-paste augmentation."""

    def __init__(
        self,
        file_list: list,
        image_size: tuple[int, int],
        classes: tuple[int, ...] = (3, 4, 5, 6),
        max_patches_per_class: int = 256,
        min_pixels: int = 32,
    ):
        self.patches: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {c: [] for c in classes}
        self.classes = tuple(classes)
        self.image_size = tuple(image_size)
        self.min_pixels = int(min_pixels)
        self.max_patches_per_class = int(max_patches_per_class)
        self._build(file_list)

    def _build(self, file_list: list):
        rng = random.Random(123)
        items = list(file_list)
        rng.shuffle(items)
        for item in items:
            if all(len(v) >= self.max_patches_per_class for v in self.patches.values()):
                break
            img, label = load_image_label(item, self.image_size, remap=False)
            for raw_cls in range(1, NUM_CLASSES + 1):
                cls = raw_cls - 1
                if cls not in self.patches or len(self.patches[cls]) >= self.max_patches_per_class:
                    continue
                mask = label == raw_cls
                if int(mask.sum()) < self.min_pixels:
                    continue
                ys, xs = np.where(mask)
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                patch_img = img[:, y0:y1, x0:x1].copy()
                patch_label = label[y0:y1, x0:x1].copy()
                if patch_img.shape[1] >= 4 and patch_img.shape[2] >= 4:
                    self.patches[cls].append((patch_img, patch_label))
        sizes = {k: len(v) for k, v in self.patches.items()}
        print(f"RareClassCopyPaste: {sizes}")

    def apply(self, img: np.ndarray, label_raw: np.ndarray, prob: float = 0.35, max_tries: int = 20):
        available = [c for c, v in self.patches.items() if v]
        if not available or random.random() >= prob:
            return img, label_raw
        cls = random.choice(available)
        patch_img, patch_label = random.choice(self.patches[cls])
        _, h, w = img.shape
        ph, pw = patch_label.shape
        if ph >= h or pw >= w:
            return img, label_raw
        src_fg = patch_label > 0
        cur_fg = label_raw > 0
        best = None
        best_overlap = 1.0
        for _ in range(max_tries):
            y0 = random.randint(0, h - ph)
            x0 = random.randint(0, w - pw)
            overlap = float((cur_fg[y0 : y0 + ph, x0 : x0 + pw] & src_fg).sum()) / max(float(src_fg.sum()), 1.0)
            if overlap < best_overlap:
                best = (y0, x0)
                best_overlap = overlap
            if overlap < 0.10:
                break
        if best is None or best_overlap > 0.35:
            return img, label_raw
        y0, x0 = best
        out_img = img.copy()
        out_label = label_raw.copy()
        out_img[:, y0 : y0 + ph, x0 : x0 + pw][:, src_fg] = patch_img[:, src_fg]
        out_label[y0 : y0 + ph, x0 : x0 + pw][src_fg] = patch_label[src_fg]
        return out_img, out_label


def load_image_label(item: dict, image_size: tuple[int, int], remap: bool = True):
    image = Image.open(item["image"]).convert("RGB")
    image = image.resize(tuple(image_size), Image.BILINEAR)
    img = np.array(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    label = Image.open(item["label"]).convert("L")
    label = label.resize(tuple(image_size), Image.NEAREST)
    lbl = np.array(label, dtype=np.int64)
    return img, label_to_train_ids(lbl) if remap else lbl


class EndoVisDataset(Dataset):
    """Single-frame EndoVis dataset with clean geometric/color augmentation."""

    def __init__(
        self,
        file_list: list,
        image_size: tuple[int, int] = (512, 512),
        augment: bool = False,
        cache_data: bool = True,
        copy_paste: bool = False,
        copy_paste_prob: float = 0.35,
        temporal: bool = False,
        v1_keys: bool = False,
        **_,
    ):
        self.image_size = tuple(image_size)
        self.augment = bool(augment)
        self.cache_data = bool(cache_data)
        self.copy_paste_prob = float(copy_paste_prob)
        self.v1_keys = bool(v1_keys)
        self.samples = self._ordered_samples(file_list)
        self._cache = {} if cache_data else None
        self.copy_paste_bank = RareClassCopyPaste(self.samples, self.image_size) if copy_paste and augment else None

    @staticmethod
    def _ordered_samples(file_list: list) -> list:
        def key(item):
            path = item["image"]
            ds = re.search(r"instrument_dataset_(\d+)", path)
            fr = re.search(r"frame(\d+)", path)
            return (int(ds.group(1)) if ds else 0, int(fr.group(1)) if fr else 0, path)

        return sorted([dict(x) for x in file_list], key=key)

    def __len__(self):
        return len(self.samples)

    def _load(self, idx):
        return load_image_label(self.samples[idx], self.image_size, remap=False)

    @staticmethod
    def _augment(img: np.ndarray, label: np.ndarray):
        if random.random() < 0.5:
            img = np.flip(img, axis=2).copy()
            label = np.flip(label, axis=1).copy()
        if random.random() < 0.5:
            img = np.flip(img, axis=1).copy()
            label = np.flip(label, axis=0).copy()
        if img.shape[1] == img.shape[2] and random.random() < 0.5:
            k = random.randint(1, 3)
            img = np.rot90(img, k=k, axes=(1, 2)).copy()
            label = np.rot90(label, k=k, axes=(0, 1)).copy()
        if random.random() < 0.2:
            img = np.clip(img + np.random.normal(0, 0.04, img.shape).astype(np.float32), 0.0, 1.0)
        if random.random() < 0.3:
            gamma = random.uniform(0.75, 1.35)
            img = np.clip(img**gamma, 0.0, 1.0)
        return img, label

    def __getitem__(self, idx):
        if self._cache is not None and idx in self._cache:
            img, label_raw = self._cache[idx]
            img, label_raw = img.copy(), label_raw.copy()
        else:
            img, label_raw = self._load(idx)
            if self._cache is not None:
                self._cache[idx] = (img.copy(), label_raw.copy())
        if self.augment:
            img, label_raw = self._augment(img, label_raw)
            if self.copy_paste_bank is not None:
                img, label_raw = self.copy_paste_bank.apply(img, label_raw, prob=self.copy_paste_prob)
        label = label_to_train_ids(label_raw)
        if self.v1_keys:
            return {"pixel_values": torch.from_numpy(img), "labels": torch.from_numpy(label)}
        return {"image": torch.from_numpy(img), "label": torch.from_numpy(label)}
