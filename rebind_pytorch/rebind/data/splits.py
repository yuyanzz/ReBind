"""Sequence-disjoint EndoVis splits."""

from pathlib import Path


FOLDS_2017 = ((1, 3), (2, 5), (4, 8), (6, 7))


def get_train_val_split(
    data_root: str, mask_type: str = "TypeSegmentation", *,
    fold: int | None = None, validation_only: bool = False,
) -> tuple[list[dict], list[dict]]:
    if fold is None:
        sequences, held_out, frames = range(1, 16), range(12, 16), 149
    elif fold in range(len(FOLDS_2017)):
        sequences, held_out, frames = range(1, 9), FOLDS_2017[fold], 225
    else:
        raise ValueError(f"Invalid EndoVis2017 fold: {fold}")

    train, val = [], []
    for seq in sequences:
        if validation_only and seq not in held_out:
            continue
        path = Path(data_root) / f"instrument_dataset_{seq}"
        images = sorted((path / "images").glob("*.jpg"))
        if len(images) != frames:
            raise ValueError(f"{path}: expected {frames} JPEG frames, found {len(images)}")
        records = val if seq in held_out else train
        for image in images:
            label = path / mask_type / (image.stem + ".png")
            if not label.is_file():
                raise FileNotFoundError(label)
            records.append({"image": str(image), "label": str(label)})
    return train, val
