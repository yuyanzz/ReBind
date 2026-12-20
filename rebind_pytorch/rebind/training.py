"""Optimizer and training step for ReBind."""

import torch

from rebind import ReBind


def optimizer_for(model: ReBind, settings: dict) -> torch.optim.Optimizer:
    adapter = model.model.fusion.mask_adapter
    alignment_ids = {
        id(parameter) for parameter in model.model.alignment_parameters()
    }
    gain_ids = {id(adapter.class_gain)}
    fusion_ids = {id(parameter) for parameter in model.model.fusion_parameters()}
    groups = {"base": [], "adapter": [], "alignment": [], "gain": []}
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        identifier = id(parameter)
        if identifier in gain_ids:
            groups["gain"].append(parameter)
        elif identifier in alignment_ids:
            groups["alignment"].append(parameter)
        elif identifier in fusion_ids:
            groups["adapter"].append(parameter)
        else:
            groups["base"].append(parameter)
    learning_rates = settings["learning_rates"]
    for name, parameters in groups.items():
        count = sum(parameter.numel() for parameter in parameters)
        print(f"{name:>7}: {count / 1e6:.3f} M, lr={learning_rates[name]:g}")
    return torch.optim.AdamW(
        [
            {"params": groups[name], "lr": float(learning_rates[name])}
            for name in ("base", "adapter", "alignment", "gain")
        ],
        weight_decay=float(settings["weight_decay"]),
    )


def train_epoch(
    model,
    loader,
    optimizer,
    scaler,
    device,
    epoch: int,
    accumulation_steps: int = 1,
    ema_model=None,
    ema_decay: float = 0.0,
    ema_updates: list[int] | None = None,
    ema_warmup: bool = True,
    ema_attribution: bool = False,
    attribution_start_epoch: int = 0,
) -> float:
    model.train()
    total = 0.0
    skipped_updates = 0
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader, start=1):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        window_start = ((step - 1) // accumulation_steps) * accumulation_steps
        window_size = min(accumulation_steps, len(loader) - window_start)
        attribution_teacher = None
        if (
            ema_attribution
            and ema_model is not None
            and epoch >= attribution_start_epoch
        ):
            ema_model.eval()
            with torch.no_grad(), torch.amp.autocast(
                "cuda", enabled=device.type == "cuda"
            ):
                teacher_output = ema_model(
                    images,
                    labels=labels,
                    epoch=epoch,
                    return_auxiliary=True,
                    compute_loss=False,
                )
            attribution_teacher = {
                "base_logits": teacher_output["base_class_queries_logits"],
                "fusion": {
                    "mask_evidence": teacher_output["fusion"]["mask_evidence"],
                    "alignment_residual": teacher_output["fusion"][
                        "alignment_residual"
                    ],
                },
                "indices": teacher_output["matching_indices"],
            }
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            loss = model(
                images,
                labels=labels,
                epoch=epoch,
                attribution_teacher=attribution_teacher,
            )["loss"]
        if attribution_teacher is not None:
            del teacher_output, attribution_teacher
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, step {step}")
        scaler.scale(loss / window_size).backward()
        if step % accumulation_steps == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            successful_step = scaler.get_scale() >= old_scale
            if not successful_step:
                skipped_updates += 1
            if successful_step and ema_model is not None and ema_updates is not None:
                ema_updates[0] += 1
                decay = float(ema_decay)
                if ema_warmup:
                    decay = min(
                        decay,
                        (1.0 + ema_updates[0]) / (10.0 + ema_updates[0]),
                    )
                with torch.no_grad():
                    for averaged, current in zip(
                        ema_model.parameters(), model.parameters()
                    ):
                        averaged.lerp_(current.detach(), 1.0 - decay)
                    for averaged, current in zip(
                        ema_model.buffers(), model.buffers()
                    ):
                        averaged.copy_(current.detach())
        total += float(loss.detach())
        if step % 10 == 0:
            print(f"  step {step:4d}/{len(loader)}  loss={float(loss.detach()):.4f}")
    return total / max(len(loader), 1), skipped_updates
