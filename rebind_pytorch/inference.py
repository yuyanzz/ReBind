"""Predict EndoVis2018 tool-class label maps for a frame or a directory."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from rebind import ReBind
from rebind.evaluation import predict_instance_label
from rebind.runtime import device_from_argument

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def input_frames(path: Path) -> list[Path]:
    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
        return [path]
    if path.is_dir():
        return sorted(
            image for image in path.iterdir()
            if image.is_file() and image.suffix.lower() in IMAGE_SUFFIXES
        )
    return []


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    frames = input_frames(args.input)
    if not frames:
        parser.error("Provide a JPG or PNG frame or a directory containing frames.")
    names = [f"{frame.stem}_labels.png" for frame in frames]
    if len({name.casefold() for name in names}) != len(names):
        parser.error("Input frames must have unique filename stems.")

    device = device_from_argument(args.device)
    model = ReBind.from_checkpoint(args.checkpoint).to(device).eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for frame, name in zip(frames, names):
        with Image.open(frame) as source:
            width, height = source.size
            rgb = source.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
        pixels = np.asarray(rgb, dtype=np.float32) / 255.0
        image = torch.from_numpy(pixels).permute(2, 0, 1)[None].to(device)
        out = model(image)
        labels = predict_instance_label(
            out["class_queries_logits"][0], out["masks_queries_logits"][0], (height, width)
        )
        labels = labels.cpu().numpy()
        indexed = np.where(labels == 255, 0, labels + 1).astype(np.uint8)
        Image.fromarray(indexed).save(args.output_dir / name)

    print(f"Wrote {len(frames)} label maps to {args.output_dir}")


if __name__ == "__main__":
    main()
