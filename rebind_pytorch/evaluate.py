"""Evaluate EndoVis2018 or all four held-out EndoVis2017 folds."""

import argparse
import json
from pathlib import Path

import numpy as np

from rebind import ReBind
from rebind.data.splits import FOLDS_2017
from rebind.evaluation import SegmentationMetrics, accumulate
from rebind.runtime import compact_metrics, device_from_argument, make_loaders, seed_everything


def summarize(metrics, dataset):
    result = compact_metrics(metrics.compute())
    if len(metrics.val_gt_classes) != 7:
        raise ValueError("Expected all seven classes across the evaluation split")
    if dataset == "endovis2017":
        result["frame_mc_iou"] = result["mc_iou"]
        result["frame_per_class"] = result["per_class"]
        pooled = metrics.class_intersection / metrics.class_union
        result["per_class"] = {str(i): float(x) for i, x in enumerate(pooled)}
        result["mc_iou"] = float(np.mean(pooled))
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", choices=("endovis2017", "endovis2018"), required=True)
    cli.add_argument("--data-root", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True,
                     help="EndoVis2018 .pt file or directory containing fold0/best.pt through fold3/best.pt")
    cli.add_argument("--device", default="auto")
    cli.add_argument("--num-workers", type=int, default=4)
    cli.add_argument("--output", type=Path, help="Optional JSON output file")
    args = cli.parse_args()
    seed_everything(2026)
    device = device_from_argument(args.device)
    cv = args.dataset == "endovis2017"
    paths = {None: args.checkpoint}
    if cv:
        paths = {i: args.checkpoint / f"fold{i}/best.pt" for i, _ in enumerate(FOLDS_2017)}
    for path in paths.values():
        if not path.is_file():
            cli.error(f"Missing checkpoint: {path}")

    metrics = SegmentationMetrics(7)
    frames = 0
    for fold, path in paths.items():
        model = ReBind.from_checkpoint(path, dataset=args.dataset, fold=fold).to(device)
        _, loader, _, _ = make_loaders(
            data_root=str(args.data_root), image_size=(512, 512), batch_size=1,
            val_batch_size=1, num_workers=args.num_workers, seed=2026, train=False, fold=fold,
        )
        frames += accumulate(model, loader, device, metrics)
        del loader, model
    expected = 1800 if cv else 596
    if frames != expected:
        raise ValueError(f"Expected {expected} frames, found {frames}")
    report = {"dataset": args.dataset, "frames": frames, **summarize(metrics, args.dataset)}
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
