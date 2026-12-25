"""Public ReBind model API."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

from rebind.config import ReBindConfig
from rebind.architecture import ReBindArchitecture


class ReBind(nn.Module):
    """ReBind semantic instrument segmentation network."""

    def __init__(
        self,
        config: ReBindConfig | None = None,
        class_counts: torch.Tensor | None = None,
        backbone_configs: dict | None = None,
    ) -> None:
        super().__init__()
        self.config = config or ReBindConfig()
        self.model = ReBindArchitecture(
            self.config,
            class_counts=class_counts,
            backbone_configs=backbone_configs,
        )

    @staticmethod
    def labels_to_instances(
        labels: torch.Tensor, num_classes: int
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        mask_labels, class_labels = [], []
        for label in labels:
            classes = torch.unique(label)
            classes = classes[(classes >= 0) & (classes < num_classes)]
            if classes.numel() == 0:
                mask_labels.append(
                    torch.zeros(
                        0, *label.shape, dtype=torch.float32, device=label.device
                    )
                )
                class_labels.append(
                    torch.zeros(0, dtype=torch.long, device=label.device)
                )
                continue
            mask_labels.append(torch.stack([(label == item).float() for item in classes]))
            class_labels.append(classes.long())
        return mask_labels, class_labels

    def forward(
        self,
        images: torch.Tensor,
        labels: torch.Tensor | None = None,
        epoch: int | None = None,
        return_auxiliary: bool = False,
        compute_loss: bool = True,
        attribution_teacher: dict[str, object] | None = None,
    ) -> dict[str, object]:
        mask_labels = class_labels = None
        if labels is not None:
            mask_labels, class_labels = self.labels_to_instances(
                labels, self.config.num_classes
            )
        return self.model(
            images,
            mask_labels=mask_labels,
            class_labels=class_labels,
            epoch=epoch,
            return_auxiliary=return_auxiliary,
            compute_loss=compute_loss,
            attribution_teacher=attribution_teacher,
        )

    @classmethod
    def from_checkpoint(
        cls, checkpoint: str | Path, *, dataset: str | None = None, fold: int | None = None,
    ) -> "ReBind":
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if dataset is not None:
            if payload.get("dataset", dataset) != dataset or payload.get("fold") != fold:
                raise ValueError(f"{checkpoint}: incompatible dataset or fold")
            if dataset == "endovis2017" and (fold is None or payload.get("selection") != "ema"):
                raise ValueError(f"{checkpoint}: expected an EndoVis2017 EMA checkpoint")
        config = ReBindConfig.from_dict(payload["config"])
        config_path = Path(__file__).resolve().parents[1] / "configs" / "backbones.json"
        backbone_configs = json.loads(config_path.read_text())
        model = cls(config, backbone_configs=backbone_configs)
        model.load_state_dict(payload["model_state_dict"], strict=True)
        return model
