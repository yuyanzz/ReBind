"""Convert the official EndoVis2018 train and validation ZIPs to ReBind's layout."""

from __future__ import annotations

from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

FRAME_SIZE = (1280, 1024)
FRAMES_PER_SEQUENCE = 149


def group_frames(archive: ZipFile, split: str, count: int) -> dict[int, dict[str, str]]:
    pattern = re.compile(rf"{split}/images/seq_(\d+)_(frame\d+)\.png")
    grouped: dict[int, dict[str, str]] = defaultdict(dict)
    names = set(archive.namelist())
    for name in sorted(names):
        match = pattern.fullmatch(name)
        if match is None:
            continue
        source, stem = int(match[1]), match[2]
        annotation = name.replace("/images/", "/annotations/")
        if stem in grouped[source] or annotation not in names:
            raise ValueError(f"Duplicate frame or missing mask for {name}")
        grouped[source][stem] = name
    if len(grouped) != count:
        raise ValueError(f"{split} requires {count} sequences, found {len(grouped)}")
    for sequence, frames in grouped.items():
        if len(frames) != FRAMES_PER_SEQUENCE:
            raise ValueError(f"{split} sequence {sequence} has {len(frames)} frames")
    return grouped


def write_sequence(
    archive: ZipFile, records: dict[str, str], destination: Path
) -> None:
    image_dir = destination / "images"
    label_dir = destination / "TypeSegmentation"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)

    for stem, name in records.items():
        annotation = name.replace("/images/", "/annotations/")
        with Image.open(BytesIO(archive.read(name))) as image:
            if image.size != FRAME_SIZE:
                raise ValueError(f"Unexpected image size for {name}: {image.size}")
            image.convert("RGB").save(image_dir / f"{stem}.jpg", quality=100, subsampling=2)

        with Image.open(BytesIO(archive.read(annotation))) as label:
            if label.mode != "L" or label.size != FRAME_SIZE or label.getextrema()[1] > 7:
                raise ValueError(f"Unexpected mask encoding or size for {annotation}")
            label.save(label_dir / f"{stem}.png")


def prepare_endovis2018(train_zip: Path, val_zip: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Destination already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(train_zip) as train, ZipFile(val_zip) as val:
        train_groups = group_frames(train, "train", 11)
        val_groups = group_frames(val, "val", 4)
        if train_groups.keys() & val_groups.keys():
            raise ValueError("Train and validation archives contain overlapping sequence IDs.")

        with TemporaryDirectory(prefix=".endovis2018-", dir=output.parent) as temporary:
            root = Path(temporary) / "dataset"
            mapping = []
            for split, archive, groups, first in (
                ("train", train, train_groups, 1),
                ("val", val, val_groups, 12),
            ):
                for target, sequence in enumerate(sorted(groups), first):
                    write_sequence(archive, groups[sequence], root / f"instrument_dataset_{target}")
                    mapping.append(
                        {"split": split, "source_sequence": sequence, "dataset_id": target}
                    )
                    print(f"{split} sequence {sequence} -> {target}", flush=True)
            manifest = {
                "frames": {"train": 1639, "val": 596},
                "sequence_mapping": mapping,
                "jpeg_quality": 100,
                "jpeg_subsampling": 2,
            }
            (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            root.rename(output)
