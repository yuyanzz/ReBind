"""Build the eight EndoVis2017 sequences from the extracted training folders."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


CLASSES = (
    "Bipolar_Forceps", "Prograsp_Forceps", "Large_Needle_Driver",
    "Vessel_Sealer", "Grasping_Retractor", "Monopolar_Curved_Scissors", "Other",
)
CROP = (320, 28, 1600, 1052)


def crop(path, mode):
    with Image.open(path) as image:
        if image.size != (1920, 1080):
            raise ValueError(f"Unexpected size for {path}: {image.size}")
        return image.convert(mode).crop(CROP)


def prepare_sequence(source, output):
    frames = sorted((source / "left_frames").glob("frame*.png"))
    if len(frames) != 225:
        raise ValueError(f"Expected 225 left frames in {source}, found {len(frames)}")
    masks = []
    for folder in sorted((source / "ground_truth").iterdir()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        ids = [i for i, name in enumerate(CLASSES, 1) if name in folder.name]
        if len(ids) != 1:
            raise ValueError(f"Unknown instrument folder: {folder}")
        masks.append((folder, ids[0]))
    if not masks:
        raise ValueError(f"Missing annotations in {source}")
    images, labels = output / "images", output / "TypeSegmentation"
    images.mkdir(parents=True)
    labels.mkdir()
    for frame in frames:
        label = np.zeros((1024, 1280), dtype=np.uint8)
        for folder, class_id in masks:
            label[np.asarray(crop(folder / frame.name, "L")) > 0] = class_id
        crop(frame, "RGB").save(images / f"{frame.stem}.jpg", quality=100, subsampling=2)
        Image.fromarray(label).save(labels / frame.name)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--output", type=Path, default=Path("data/endovis2017"))
    args = cli.parse_args()
    if args.output.exists():
        cli.error(f"Destination already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        root = Path(temp) / "endovis2017"
        for seq in range(1, 9):
            name = f"instrument_dataset_{seq}"
            print(name, flush=True)
            prepare_sequence(args.input / name, root / name)
        root.rename(args.output)


if __name__ == "__main__":
    main()
