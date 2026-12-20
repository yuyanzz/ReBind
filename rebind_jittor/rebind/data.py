"""EndoVis2018 files and the shared 512 x 512 preprocessing."""

from pathlib import Path

import numpy as np
from PIL import Image


def image(path):
    with Image.open(path) as src:
        size = (src.height, src.width)
        rgb = src.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
        x = np.asarray(rgb, dtype=np.float32) / 255
    return np.ascontiguousarray(x.transpose(2, 0, 1)), size


def target(path):
    with Image.open(path) as src:
        arr = np.asarray(src.resize((512, 512), Image.Resampling.NEAREST))
    if arr.ndim != 2 or np.any((arr > 7) & (arr != 255)):
        raise ValueError(f"{path}: expected indexed EndoVis2018 type masks (0..7 or 255)")
    return arr


def pairs(root, train=False):
    result = []
    for seq in range(1, 12) if train else range(12, 16):
        folder = Path(root) / f"instrument_dataset_{seq}"
        files = sorted((folder / "images").glob("*.jpg"))
        if len(files) != 149:
            raise ValueError(f"{folder}: expected 149 JPG images, found {len(files)}")
        for path in files:
            label = folder / "TypeSegmentation" / (path.stem + ".png")
            if not label.is_file():
                raise FileNotFoundError(label)
            result.append((path, label))
    return result
