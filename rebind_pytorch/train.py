"""Train ReBind on EndoVis2018 or the four EndoVis2017 folds."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch

from rebind import ReBind, ReBindConfig
from rebind.data import compute_class_counts
from rebind.data.prepare import prepare_endovis2018
from rebind.data.splits import FOLDS_2017
from rebind.evaluation import SegmentationMetrics, accumulate
from rebind.runtime import compact_metrics, make_loaders, seed_everything
from rebind.training import optimizer_for, train_epoch


def save_checkpoint(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot_rng(generator):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
        "loader": generator.get_state(),
    }


def restore_rng(states, generator):
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["cpu"])
    torch.cuda.set_rng_state_all(states["cuda"])
    generator.set_state(states["loader"])


def validate(model, loader, device):
    metrics = SegmentationMetrics(model.config.num_classes)
    accumulate(model, loader, device, metrics)
    result = compact_metrics(metrics.compute())
    if not math.isfinite(result["mc_iou"]):
        raise ValueError("Non-finite validation mcIoU")
    return result


def make_scheduler(optimizer, training):
    period = training.get("cosine_period", training["epochs"])
    if not 0 < training["epochs"] <= period:
        raise ValueError("Expected 0 < epochs <= cosine_period")
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=period)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", choices=("endovis2017", "endovis2018"), default="endovis2018")
    cli.add_argument("--fold", type=int, choices=range(len(FOLDS_2017)),
                     help="Train only this EndoVis2017 fold (default: all four)")
    cli.add_argument("--config", type=Path)
    cli.add_argument("--output-dir", type=Path)
    cli.add_argument("--scratch-dir", type=Path, help="Store the resumable training checkpoint here")
    cli.add_argument("--data-root", type=Path, required=True)
    cli.add_argument("--train-zip", type=Path)
    cli.add_argument("--val-zip", type=Path)
    cli.add_argument("--foundation-model", type=Path, required=True)
    cli.add_argument("--mask2former-model", type=Path, required=True)
    cli.add_argument("--batch-size", type=int, choices=(4, 8), default=8)
    cli.add_argument("--resume-run", action="store_true", help="Continue this run from last.pt")
    args = cli.parse_args()
    cv = args.dataset == "endovis2017"
    if args.fold is not None and not cv:
        cli.error("--fold requires --dataset endovis2017")
    if cv and (args.train_zip or args.val_zip):
        cli.error("Use the prepared EndoVis2017 sequence directories.")
    if bool(args.train_zip) != bool(args.val_zip):
        cli.error("Pass both training and validation ZIPs.")
    if args.train_zip is not None:
        prepare_endovis2018(args.train_zip, args.val_zip, args.data_root)
    if not torch.cuda.is_available():
        cli.error("Training requires a CUDA GPU.")
    args.config = args.config or Path(__file__).with_name("configs") / f"{args.dataset}.json"
    args.output_dir = args.output_dir or Path("runs") / args.dataset
    folds = range(len(FOLDS_2017)) if cv and args.fold is None else [args.fold]
    for fold in folds:
        train_run(args, fold)


def train_run(args, fold):
    root = args.output_dir.resolve()
    scratch = (args.scratch_dir or root).resolve()
    if fold is not None:
        print(f"Fold {fold}, held-out sequences {FOLDS_2017[fold]}", flush=True)
        root, scratch = root / f"fold{fold}", scratch / f"fold{fold}"
    checkpoint = root / ("best.pt" if fold is not None else "rebind-endovis2018.pt")
    last = scratch / "last.pt"
    if not args.resume_run and (last.exists() or checkpoint.exists()):
        raise FileExistsError(f"Existing run in {root} or {scratch}. Use --resume-run to continue.")
    if args.resume_run and (last.exists() != checkpoint.exists()):
        raise FileNotFoundError(f"Resume requires both {last} and {checkpoint}")
    if args.resume_run and not last.exists() and (fold is None or args.fold is not None):
        raise FileNotFoundError(last)
    root.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    exp = json.loads(args.config.read_text())
    data, training = exp["data"], exp["training"]
    if fold is not None:
        exp["fold"] = fold
    data["root"] = str(args.data_root.resolve())
    exp["model"]["foundation_model"] = str(args.foundation_model.resolve())
    exp["model"]["mask2former_model"] = str(args.mask2former_model.resolve())
    training["batch_size"] = args.batch_size
    training["gradient_accumulation_steps"] = 8 // args.batch_size
    cfg = ReBindConfig.from_dict(exp["model"])
    seed_everything(exp["seed"])
    device = torch.device("cuda")
    print(f"Training on {torch.cuda.get_device_name(0)}, seed={exp['seed']}, "
          f"batch={args.batch_size}, accumulation={training['gradient_accumulation_steps']}", flush=True)
    base = Path(cfg.mask2former_model)
    if len(json.loads((base / "config.json").read_text())["id2label"]) != 150:
        raise ValueError("Expected ADE20K initialization with 150 classes")
    fingerprints = {
        "ADE20K": hash_file(base / "model.safetensors"),
        "DINOv3": hash_file(Path(cfg.foundation_model) / "model.safetensors"),
    }
    train_loader, val_loader, train_records, val_records = make_loaders(
        data_root=data["root"], mask_type=data["mask_type"], image_size=tuple(data["image_size"]),
        batch_size=args.batch_size, val_batch_size=1, num_workers=training["num_workers"],
        seed=exp["seed"], fold=fold, train=True, copy_paste=training["copy_paste"],
        copy_paste_prob=training["copy_paste_probability"],
    )
    expected = (1350, 450) if fold is not None else (1639, 596)
    if (len(train_records), len(val_records)) != expected:
        raise ValueError(f"Expected {expected} training and validation frames")
    assert not ({row["image"] for row in train_records} & {row["image"] for row in val_records})
    counts = compute_class_counts(train_records, tuple(data["image_size"]))
    print("Training frame presence per class:", counts.tolist(), flush=True)
    model = ReBind(cfg, class_counts=counts).to(device)
    optimizer = optimizer_for(model, training)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    scheduler = make_scheduler(optimizer, training)
    scaler = torch.amp.GradScaler("cuda", init_scale=256)
    update_count = [0]
    best, start = -1.0, 0
    if args.resume_run and last.exists():
        state = torch.load(last, map_location="cpu", weights_only=False)
        previous = state["config"]["training"]
        previous.setdefault("cosine_period", previous["epochs"])
        if state["config"] != exp or state["fingerprints"] != fingerprints:
            raise ValueError("Resume configuration or pretrained weights changed")
        model.load_state_dict(state["student"], strict=True)
        ema.load_state_dict(state["ema"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        update_count[0] = state["updates"]
        best, start = state["best"], state["epoch"] + 1
        restore_rng(state["rng"], train_loader.generator)
        del state
    (root / "config.json").write_text(json.dumps(exp, indent=2) + "\n")
    for epoch in range(start, training["epochs"]):
        rates = [group["lr"] for group in optimizer.param_groups]
        print(f"Epoch {epoch + 1}/{training['epochs']}", flush=True)
        train_loss, overflows = train_epoch(
            model, train_loader, optimizer, scaler, device, epoch,
            accumulation_steps=training["gradient_accumulation_steps"],
            ema_model=ema, ema_decay=training["ema_decay"], ema_updates=update_count,
            ema_warmup=training["ema_warmup"], ema_attribution=training["ema_attribution"],
            attribution_start_epoch=cfg.attribution_start_epoch,
        )
        if not math.isfinite(train_loss):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}")
        results = {}
        if fold is None:
            results["student"] = validate(model, val_loader, device)
        results["ema"] = validate(ema, val_loader, device)
        scheduler.step()
        record = {
            "epoch": epoch + 1,
            "lr": dict(zip(("base", "adapter", "alignment", "gain"), rates)),
            "train_loss": train_loss,
            "overflows": overflows,
            "updates": update_count[0],
            **results,
        }
        (root / f"epoch{epoch+1:02d}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        print(json.dumps(record), flush=True)
        variant = max(results, key=lambda kind: results[kind]["mc_iou"])
        val = results[variant]
        if val["mc_iou"] > best:
            best = val["mc_iou"]
            chosen = ema if variant == "ema" else model
            save_checkpoint(checkpoint, {
                "dataset": args.dataset,
                "fold": fold,
                "format": "rebind-v2",
                "epoch": epoch + 1,
                "config": cfg.to_dict(),
                "model_state_dict": chosen.state_dict(),
                "val_metrics": val,
                "best_mc_iou": best,
                "selection": variant,
            })
        save_checkpoint(last, {
            "student": model.state_dict(),
            "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "updates": update_count[0],
            "rng": snapshot_rng(train_loader.generator),
            "epoch": epoch,
            "best": best,
            "config": exp,
            "fingerprints": fingerprints,
        })
    print(f"Training finished. Best validation mcIoU: {best:.9f}", flush=True)


if __name__ == "__main__":
    main()
