"""EndoVis 2018 dataset utilities.

Train: instrument_dataset_1..11 (train.zip, 11 sequences, 1639 frames)
Val:   instrument_dataset_12..15 (val.zip, 4 sequences, 596 frames)
"""

from pathlib import Path
from typing import List, Tuple

TRAIN_DATASETS = list(range(1, 12))
VAL_DATASETS = list(range(12, 16))


def get_train_val_split(data_root: str, mask_type: str = 'TypeSegmentation') -> Tuple[List, List]:
    data_root = Path(data_root)
    train_files, val_files = [], []

    for dataset_id in TRAIN_DATASETS + VAL_DATASETS:
        ds_name = f'instrument_dataset_{dataset_id}'
        img_dir = data_root / ds_name / 'images'
        lbl_dir = data_root / ds_name / mask_type
        if not img_dir.exists():
            continue
        files = []
        for img_path in sorted(img_dir.glob('*.jpg')):
            lbl_path = lbl_dir / (img_path.stem + '.png')
            if lbl_path.exists():
                files.append({'image': str(img_path), 'label': str(lbl_path)})
        if dataset_id in VAL_DATASETS:
            val_files.extend(files)
        else:
            train_files.extend(files)

    return train_files, val_files
