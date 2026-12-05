"""Train EndoVis2018 ReBind from generic ADE20K and DINOv3 initialization."""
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
from rebind.evaluation import SegmentationMetrics, predict_instance_label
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


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    metrics = SegmentationMetrics(model.config.num_classes)
    seen = 0
    for batch in loader:
        with torch.amp.autocast("cuda", enabled=False):
            out = model(batch["image"].to(device, non_blocking=True))
        for i, label in enumerate(batch["label"]):
            prediction = predict_instance_label(
                out["class_queries_logits"][i],
                out["masks_queries_logits"][i],
                label.shape,
            )
            metrics.update(prediction, label)
            seen += 1
    assert seen == 596
    result = compact_metrics(metrics.compute())
    assert math.isfinite(result["mc_iou"])
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path(__file__).with_name("configs") / "endovis2018.json")
    cli.add_argument("--output-dir", type=Path, default=Path("runs/endovis2018"))
    cli.add_argument("--scratch-dir", type=Path, help="Store the resumable training checkpoint here")
    cli.add_argument("--data-root", type=Path, required=True)
    cli.add_argument("--train-zip", type=Path)
    cli.add_argument("--val-zip", type=Path)
    cli.add_argument("--foundation-model", type=Path, required=True)
    cli.add_argument("--mask2former-model", type=Path, required=True)
    cli.add_argument("--batch-size", type=int, choices=(4, 8), default=8)
    cli.add_argument("--resume-run", action="store_true", help="Continue this run from last.pt")
    args = cli.parse_args()
    if bool(args.train_zip) != bool(args.val_zip):
        cli.error("Pass both training and validation ZIPs.")
    if args.train_zip is not None:
        prepare_endovis2018(args.train_zip, args.val_zip, args.data_root)
    root = args.output_dir.resolve()
    scratch = (args.scratch_dir or root).resolve()
    if not args.resume_run and ((scratch / "last.pt").exists() or (root / "rebind-endovis2018.pt").exists()):
        cli.error("Use a new output and scratch directory, or pass --resume-run.")
    root.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    exp = json.loads(args.config.read_text())
    data, training = exp["data"], exp["training"]
    training.pop("target_mc_iou", None)
    data["root"] = str(args.data_root.resolve())
    exp["model"]["foundation_model"] = str(args.foundation_model.resolve())
    exp["model"]["mask2former_model"] = str(args.mask2former_model.resolve())
    training["batch_size"] = args.batch_size
    training["gradient_accumulation_steps"] = 8 // args.batch_size
    cfg = ReBindConfig.from_dict(exp["model"])
    seed_everything(exp["seed"])
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        cli.error("Training requires a CUDA GPU.")
    print(f"Training on {torch.cuda.get_device_name(0)}, seed={exp['seed']}, "
          f"batch={args.batch_size}, accumulation={training['gradient_accumulation_steps']}", flush=True)
    base = Path(cfg.mask2former_model)
    assert len(json.loads((base / "config.json").read_text())["id2label"]) == 150
    fingerprints = {
        "ADE20K": hash_file(base / "model.safetensors"),
        "DINOv3": hash_file(Path(cfg.foundation_model) / "model.safetensors"),
    }
    train_loader, val_loader, train_records, val_records = make_loaders(
        data_root=data["root"], mask_type=data["mask_type"], image_size=tuple(data["image_size"]),
        batch_size=args.batch_size, val_batch_size=1, num_workers=training["num_workers"],
        seed=exp["seed"], train=True, copy_paste=training["copy_paste"],
        copy_paste_prob=training["copy_paste_probability"],
    )
    assert (len(train_records), len(val_records)) == (1639, 596)
    assert not ({row["image"] for row in train_records} & {row["image"] for row in val_records})
    counts = compute_class_counts(train_records, tuple(data["image_size"]))
    print("Training frame presence per class:", counts.tolist(), flush=True)
    model = ReBind(cfg, class_counts=counts).to(device)
    optimizer = optimizer_for(model, training)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=training["epochs"])
    scaler = torch.amp.GradScaler("cuda", init_scale=256)
    update_count = [0]
    best, start = -1.0, 0
    last = scratch / "last.pt"
    if args.resume_run:
        state = torch.load(last, map_location="cpu", weights_only=False)
        state["config"]["training"].pop("target_mc_iou", None)
        assert state["config"] == exp and state["fingerprints"] == fingerprints
        model.load_state_dict(state["student"], strict=True)
        ema.load_state_dict(state["ema"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        update_count[0] = state["updates"]
        best, start = state["best"], state["epoch"] + 1
        restore_rng(state["rng"], train_loader.generator)
        del state
    for epoch in range(start, training["epochs"]):
        print(f"Epoch {epoch + 1}/{training['epochs']}", flush=True)
        train_loss, overflows = train_epoch(
            model, train_loader, optimizer, scaler, device, epoch,
            accumulation_steps=training["gradient_accumulation_steps"],
            ema_model=ema, ema_decay=training["ema_decay"], ema_updates=update_count,
            ema_warmup=training["ema_warmup"], ema_attribution=training["ema_attribution"],
            attribution_start_epoch=cfg.attribution_start_epoch,
        )
        assert math.isfinite(train_loss)
        results = {
            "student": validate(model, val_loader, device),
            "ema": validate(ema, val_loader, device),
        }
        scheduler.step()
        print(json.dumps({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "overflows": overflows,
            "updates": update_count[0],
            **results,
        }), flush=True)
        variant = max(results, key=lambda kind: results[kind]["mc_iou"])
        val = results[variant]
        if val["mc_iou"] > best:
            best = val["mc_iou"]
            chosen = ema if variant == "ema" else model
            save_checkpoint(root / "rebind-endovis2018.pt", {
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
    print(f"Training finished. Best FP32 mcIoU: {best:.9f}",flush=True)


if __name__ == "__main__":
    main()
