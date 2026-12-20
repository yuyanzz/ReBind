"""Evaluate on the complete EndoVis2018 validation split."""

import json
from pathlib import Path

import jittor as jt

from inference import options, setup
from rebind.data import image, pairs, target
from rebind.evaluation import SegmentationMetrics, decode


def main():
    parser = options()
    parser.description = __doc__
    parser.add_argument("--data-root", type=Path, default=Path("data/endovis2018"))
    args = parser.parse_args()
    frames = pairs(args.data_root)
    model = setup(args)
    metrics = SegmentationMetrics(7)
    with jt.no_grad():
        for rgb, mask in frames:
            x, _ = image(rgb)
            y = target(mask)
            prediction = decode(model(jt.array(x[None])), y.shape)
            metrics.update(prediction.astype(int) - 1, y.astype(int) - 1)
    values = metrics.compute()
    for key in ("class_ious", "val_gt_classes"):
        del values[key]
    values["per_class"] = {
        i: None if value != value else value for i, value in values["per_class"].items()
    }
    values["frames"] = len(frames)
    print(json.dumps(values, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
