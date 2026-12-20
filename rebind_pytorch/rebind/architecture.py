"""ReBind architecture."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rebind.config import ReBindConfig
from rebind.fusion import EvidenceFusionHead
from rebind.vision_encoder import FrozenVisionEncoder
from rebind.criterion import ReBindCriterion
from rebind.mask2former_criterion import Mask2FormerCriterion


def ground_truth_roi_ratio(
    epoch: int | None, start_decay: int = 5, end_decay: int = 15
) -> float:
    if epoch is None or epoch >= end_decay:
        return 0.0
    if epoch < start_decay:
        return 1.0
    return 1.0 - (epoch - start_decay) / max(end_decay - start_decay, 1)


class ReBindArchitecture(nn.Module):
    """Mask2Former localization with ReBind evidence revision."""

    def __init__(
        self,
        config: ReBindConfig,
        class_counts: torch.Tensor | None = None,
        backbone_configs: dict | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.num_classes = config.num_classes

        from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation

        if backbone_configs is None:
            base = Mask2FormerForUniversalSegmentation.from_pretrained(
                config.mask2former_model,
                ignore_mismatched_sizes=True,
                num_labels=config.num_classes,
            )
        else:
            base_config = Mask2FormerConfig.from_dict(backbone_configs["mask2former"])
            base_config.num_labels = config.num_classes
            base = Mask2FormerForUniversalSegmentation(base_config)
        base.config.class_weight = float(config.matcher_class_weight)
        self.pixel_level_module = base.model.pixel_level_module
        self.transformer_module = base.model.transformer_module
        self.class_predictor = base.class_predictor
        mask2former_loss = Mask2FormerCriterion(base.config, base.weight_dict)
        del base

        self.vision_encoder = FrozenVisionEncoder(
            config.foundation_model,
            feature_layers=config.foundation_layers,
            model_config=backbone_configs["dinov3"] if backbone_configs else None,
        )
        self.fusion = EvidenceFusionHead(
            vision_dim=self.vision_encoder.hidden_size,
            query_dim=int(self.class_predictor.in_features),
            num_classes=config.num_classes,
            layers=config.foundation_layers,
            mask_adapter_dim=config.mask_adapter_dim,
            mask_evidence_dropout=config.mask_evidence_dropout,
            alignment_dim=config.alignment_dim,
            alignment_heads=config.alignment_heads,
        )
        self.criterion = ReBindCriterion(mask2former_loss, config, class_counts)
        if class_counts is not None:
            self.set_class_counts(class_counts)

    def set_class_counts(self, counts: torch.Tensor) -> None:
        self.criterion.set_class_counts(counts)
        self.fusion.set_class_statistics(counts)

    def fusion_parameters(self):
        yield from self.fusion.parameters()

    def alignment_parameters(self):
        yield from self.fusion.aligner.parameters()

    def _base_forward(self, images: torch.Tensor) -> dict[str, object]:
        pixel_output = self.pixel_level_module(images)
        multi_scale = list(pixel_output.decoder_hidden_states)
        mask_features = pixel_output.decoder_last_hidden_state
        transformer_output = self.transformer_module(
            multi_scale_features=multi_scale,
            mask_features=mask_features,
            output_hidden_states=True,
        )
        decoder_hidden = transformer_output.hidden_states
        if decoder_hidden is None:
            decoder_hidden = transformer_output.intermediate_hidden_states
        all_masks = list(transformer_output.masks_queries_logits)
        all_logits = [
            self.class_predictor(features.transpose(0, 1))
            for features in decoder_hidden
        ]
        decoder_queries = decoder_hidden[-1].transpose(0, 1).contiguous()
        return {
            "logits": all_logits[-1],
            "masks": all_masks[-1],
            "decoder_queries": decoder_queries,
            "all_logits": all_logits,
            "all_masks": all_masks,
        }

    def _vision_forward(self, images: torch.Tensor) -> dict[int, torch.Tensor]:
        chunk_size = self.config.foundation_batch_size
        if chunk_size is None or chunk_size <= 0 or images.shape[0] <= chunk_size:
            return self.vision_encoder.forward_dict(
                images, layers=self.config.foundation_layers
            )
        chunks: dict[int, list[torch.Tensor]] = {
            layer: [] for layer in self.config.foundation_layers
        }
        for image_chunk in images.split(chunk_size, dim=0):
            features = self.vision_encoder.forward_dict(
                image_chunk, layers=self.config.foundation_layers
            )
            for layer in self.config.foundation_layers:
                chunks[layer].append(features[layer])
        return {
            layer: torch.cat(features, dim=0)
            for layer, features in chunks.items()
        }

    def _roi_masks(self, predicted_masks, mask_labels, indices, epoch):
        roi = predicted_masks.detach().sigmoid()
        if mask_labels is None or indices is None:
            return roi
        ratio = ground_truth_roi_ratio(epoch)
        if ratio <= 0:
            return roi
        for batch, (source, target) in enumerate(indices):
            if source.numel() == 0:
                continue
            ground_truth = mask_labels[batch][target].to(predicted_masks.device).float()
            if ground_truth.shape[-2:] != predicted_masks.shape[-2:]:
                ground_truth = F.interpolate(
                    ground_truth[:, None],
                    size=predicted_masks.shape[-2:],
                    mode="nearest",
                )[:, 0]
            prediction = roi[batch, source]
            roi[batch, source] = (
                ratio * ground_truth.to(dtype=roi.dtype)
                + (1.0 - ratio) * prediction
            ).detach()
        return roi.detach()

    def forward(
        self,
        images: torch.Tensor,
        mask_labels: list[torch.Tensor] | None = None,
        class_labels: list[torch.Tensor] | None = None,
        epoch: int | None = None,
        return_auxiliary: bool = False,
        compute_loss: bool = True,
        attribution_teacher: dict[str, object] | None = None,
    ) -> dict[str, object]:
        vision_features = self._vision_forward(images)
        base = self._base_forward(images)
        auxiliary = [
            {"masks_queries_logits": mask, "class_queries_logits": logits}
            for mask, logits in zip(base["all_masks"][:-1], base["all_logits"][:-1])
        ]
        indices = None
        if mask_labels is not None and class_labels is not None:
            indices = self.criterion.segmentation.matcher(
                base["masks"], base["logits"].detach(), mask_labels, class_labels
            )
        roi_masks = self._roi_masks(base["masks"], mask_labels, indices, epoch)
        final_logits, fusion = self.fusion(
            base_logits=base["logits"],
            roi_masks=roi_masks,
            vision_features=vision_features,
            decoder_queries=base["decoder_queries"],
        )

        loss, loss_dict = None, {}
        if compute_loss and mask_labels is not None and class_labels is not None:
            loss, loss_dict = self.criterion(
                base_logits=base["logits"],
                final_logits=final_logits,
                pred_masks=base["masks"],
                mask_labels=mask_labels,
                class_labels=class_labels,
                indices=indices,
                auxiliary_predictions=auxiliary,
                fusion=fusion,
                epoch=epoch,
                attribution_teacher=attribution_teacher,
            )

        output = {
            "class_queries_logits": final_logits,
            "masks_queries_logits": base["masks"],
            "base_class_queries_logits": base["logits"],
            "adapted_class_queries_logits": fusion["adapted_logits"],
            "loss": loss,
            "loss_dict": loss_dict,
        }
        if return_auxiliary:
            output.update(
                fusion=fusion,
                decoder_queries=base["decoder_queries"],
                vision_features=vision_features,
                roi_masks=roi_masks,
                matching_indices=indices,
            )
        return output
