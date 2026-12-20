"""Mask2Former matching and segmentation losses with separate classification logits.

Based on Hugging Face Transformers' Mask2Former implementation.
Copyright 2022 Meta Platforms, Inc. and The HuggingFace Inc. team.
Upstream license: Apache-2.0 (LICENSE).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

try:
    from scipy.optimize import linear_sum_assignment
except Exception as exc:  # pragma: no cover - caught at construction time.
    linear_sum_assignment = None
    _SCIPY_IMPORT_ERROR = exc
else:
    _SCIPY_IMPORT_ERROR = None


def sample_point(input_features: torch.Tensor, point_coordinates: torch.Tensor, add_dim: bool = False, **kwargs) -> torch.Tensor:
    if point_coordinates.dim() == 3:
        add_dim = True
        point_coordinates = point_coordinates.unsqueeze(2)
    point_features = torch.nn.functional.grid_sample(input_features, 2.0 * point_coordinates - 1.0, **kwargs)
    if add_dim:
        point_features = point_features.squeeze(3)
    return point_features


def dice_loss(inputs: Tensor, labels: Tensor, num_masks: Tensor) -> Tensor:
    probs = inputs.sigmoid().flatten(1)
    labels = labels.flatten(1)
    numerator = 2 * (probs * labels).sum(-1)
    denominator = probs.sum(-1) + labels.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_masks


def sigmoid_cross_entropy_loss(inputs: torch.Tensor, labels: torch.Tensor, num_masks: Tensor) -> torch.Tensor:
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    cross_entropy_loss = criterion(inputs, labels)
    return cross_entropy_loss.mean(1).sum() / num_masks


def pair_wise_dice_loss(inputs: Tensor, labels: Tensor) -> Tensor:
    inputs = inputs.sigmoid().flatten(1)
    numerator = 2 * torch.matmul(inputs, labels.T)
    denominator = inputs.sum(-1)[:, None] + labels.sum(-1)[None, :]
    return 1 - (numerator + 1) / (denominator + 1)


def pair_wise_sigmoid_cross_entropy_loss(inputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    height_and_width = inputs.shape[1]
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    cross_entropy_loss_pos = criterion(inputs, torch.ones_like(inputs))
    cross_entropy_loss_neg = criterion(inputs, torch.zeros_like(inputs))
    loss_pos = torch.matmul(cross_entropy_loss_pos / height_and_width, labels.T)
    loss_neg = torch.matmul(cross_entropy_loss_neg / height_and_width, (1 - labels).T)
    return loss_pos + loss_neg


class Mask2FormerHungarianMatcher(nn.Module):
    def __init__(self, cost_class: float = 1.0, cost_mask: float = 1.0, cost_dice: float = 1.0, num_points: int = 12544):
        super().__init__()
        if linear_sum_assignment is None:
            raise RuntimeError("scipy is required for Mask2Former Hungarian matching") from _SCIPY_IMPORT_ERROR
        if cost_class == 0 and cost_mask == 0 and cost_dice == 0:
            raise ValueError("All matching costs cannot be zero")
        self.num_points = int(num_points)
        self.cost_class = float(cost_class)
        self.cost_mask = float(cost_mask)
        self.cost_dice = float(cost_dice)

    @torch.no_grad()
    def forward(
        self,
        masks_queries_logits: torch.Tensor,
        class_queries_logits: torch.Tensor,
        mask_labels: list[torch.Tensor],
        class_labels: list[torch.Tensor],
    ) -> list[tuple[Tensor, Tensor]]:
        indices = []
        batch_size = masks_queries_logits.shape[0]
        for i in range(batch_size):
            labels_i = class_labels[i].to(class_queries_logits.device)
            if labels_i.numel() == 0:
                empty = torch.zeros(0, dtype=torch.int64, device=masks_queries_logits.device)
                indices.append((empty, empty))
                continue

            pred_probs = class_queries_logits[i].softmax(-1)
            pred_mask = masks_queries_logits[i]
            cost_class = -pred_probs[:, labels_i]

            target_mask = mask_labels[i].to(pred_mask)
            target_mask = target_mask[:, None]
            pred_mask = pred_mask[:, None]

            point_coordinates = torch.rand(1, self.num_points, 2, device=pred_mask.device)
            target_coordinates = point_coordinates.repeat(target_mask.shape[0], 1, 1)
            target_mask = sample_point(target_mask, target_coordinates, align_corners=False).squeeze(1)
            pred_coordinates = point_coordinates.repeat(pred_mask.shape[0], 1, 1)
            pred_mask = sample_point(pred_mask, pred_coordinates, align_corners=False).squeeze(1)

            cost_mask = pair_wise_sigmoid_cross_entropy_loss(pred_mask, target_mask)
            cost_dice = pair_wise_dice_loss(pred_mask, target_mask)
            cost_matrix = self.cost_mask * cost_mask + self.cost_class * cost_class + self.cost_dice * cost_dice
            cost_matrix = torch.minimum(cost_matrix, torch.tensor(1e10, device=cost_matrix.device))
            cost_matrix = torch.maximum(cost_matrix, torch.tensor(-1e10, device=cost_matrix.device))
            cost_matrix = torch.nan_to_num(cost_matrix, 0)
            src, tgt = linear_sum_assignment(cost_matrix.cpu())
            indices.append(
                (
                    torch.as_tensor(src, dtype=torch.int64, device=masks_queries_logits.device),
                    torch.as_tensor(tgt, dtype=torch.int64, device=masks_queries_logits.device),
                )
            )
        return indices


class Mask2FormerCriterion(nn.Module):
    def __init__(self, config, weight_dict: dict[str, float]):
        super().__init__()
        self.num_labels = int(config.num_labels)
        self.weight_dict = dict(weight_dict)
        empty_weight = torch.ones(self.num_labels + 1)
        empty_weight[-1] = float(config.no_object_weight)
        self.register_buffer("empty_weight", empty_weight)
        self.num_points = int(config.train_num_points)
        self.oversample_ratio = int(config.oversample_ratio)
        self.importance_sample_ratio = float(config.importance_sample_ratio)
        self.matcher = Mask2FormerHungarianMatcher(
            cost_class=float(config.class_weight),
            cost_dice=float(config.dice_weight),
            cost_mask=float(config.mask_weight),
            num_points=self.num_points,
        )

    def _max_by_axis(self, sizes: list[list[int]]) -> list[int]:
        maxes = sizes[0]
        for sublist in sizes[1:]:
            for index, item in enumerate(sublist):
                maxes[index] = max(maxes[index], item)
        return maxes

    def _pad_images_to_max_in_batch(self, tensors: list[Tensor]) -> tuple[Tensor, Tensor]:
        max_size = self._max_by_axis([list(tensor.shape) for tensor in tensors])
        batch_shape = [len(tensors)] + max_size
        batch_size, _, height, width = batch_shape
        dtype = tensors[0].dtype
        device = tensors[0].device
        padded_tensors = torch.zeros(batch_shape, dtype=dtype, device=device)
        padding_masks = torch.ones((batch_size, height, width), dtype=torch.bool, device=device)
        for tensor, padded_tensor, padding_mask in zip(tensors, padded_tensors, padding_masks):
            padded_tensor[: tensor.shape[0], : tensor.shape[1], : tensor.shape[2]].copy_(tensor)
            padding_mask[: tensor.shape[1], : tensor.shape[2]] = False
        return padded_tensors, padding_masks

    def _get_predictions_permutation_indices(self, indices):
        batch_indices = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        predictions_indices = torch.cat([src for (src, _) in indices])
        return batch_indices, predictions_indices

    def _get_targets_permutation_indices(self, indices):
        batch_indices = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        target_indices = torch.cat([tgt for (_, tgt) in indices])
        return batch_indices, target_indices

    def loss_labels(self, class_queries_logits: Tensor, class_labels: list[Tensor], indices) -> dict[str, Tensor]:
        pred_logits = class_queries_logits
        batch_size, num_queries, _ = pred_logits.shape
        criterion = nn.CrossEntropyLoss(weight=self.empty_weight)
        idx = self._get_predictions_permutation_indices(indices)
        target_classes = torch.full(
            (batch_size, num_queries),
            fill_value=self.num_labels,
            dtype=torch.int64,
            device=pred_logits.device,
        )
        if idx[0].numel() > 0:
            target_classes_o = torch.cat([target[j].to(pred_logits.device) for target, (_, j) in zip(class_labels, indices)])
            target_classes[idx] = target_classes_o
        return {"loss_cross_entropy": criterion(pred_logits.transpose(1, 2), target_classes)}

    def loss_masks(self, masks_queries_logits: torch.Tensor, mask_labels: list[torch.Tensor], indices, num_masks: Tensor):
        if all(src.numel() == 0 for src, _ in indices):
            zero = masks_queries_logits.sum() * 0.0
            return {"loss_mask": zero, "loss_dice": zero}
        src_idx = self._get_predictions_permutation_indices(indices)
        tgt_idx = self._get_targets_permutation_indices(indices)
        pred_masks = masks_queries_logits[src_idx]
        target_masks, _ = self._pad_images_to_max_in_batch(mask_labels)
        target_masks = target_masks[tgt_idx]
        pred_masks = pred_masks[:, None]
        target_masks = target_masks[:, None]
        with torch.no_grad():
            point_coordinates = self.sample_points_using_uncertainty(
                pred_masks,
                lambda logits: self.calculate_uncertainty(logits),
                self.num_points,
                self.oversample_ratio,
                self.importance_sample_ratio,
            )
            point_labels = sample_point(target_masks, point_coordinates, align_corners=False).squeeze(1)
        point_logits = sample_point(pred_masks, point_coordinates, align_corners=False).squeeze(1)
        return {
            "loss_mask": sigmoid_cross_entropy_loss(point_logits, point_labels, num_masks),
            "loss_dice": dice_loss(point_logits, point_labels, num_masks),
        }

    def calculate_uncertainty(self, logits: torch.Tensor) -> torch.Tensor:
        return -torch.abs(logits)

    def sample_points_using_uncertainty(self, logits, uncertainty_function, num_points, oversample_ratio, importance_sample_ratio):
        num_boxes = logits.shape[0]
        num_points_sampled = int(num_points * oversample_ratio)
        point_coordinates = torch.rand(num_boxes, num_points_sampled, 2, device=logits.device)
        point_logits = sample_point(logits, point_coordinates, align_corners=False)
        point_uncertainties = uncertainty_function(point_logits)
        num_uncertain_points = int(importance_sample_ratio * num_points)
        num_random_points = num_points - num_uncertain_points
        idx = torch.topk(point_uncertainties[:, 0, :], k=num_uncertain_points, dim=1)[1]
        shift = num_points_sampled * torch.arange(num_boxes, dtype=torch.long, device=logits.device)
        idx += shift[:, None]
        point_coordinates = point_coordinates.view(-1, 2)[idx.view(-1), :].view(num_boxes, num_uncertain_points, 2)
        if num_random_points > 0:
            point_coordinates = torch.cat(
                [point_coordinates, torch.rand(num_boxes, num_random_points, 2, device=logits.device)],
                dim=1,
            )
        return point_coordinates

    def get_num_masks(self, class_labels: list[torch.Tensor], device: torch.device) -> Tensor:
        num_masks = sum(len(classes) for classes in class_labels)
        return torch.clamp(torch.as_tensor(num_masks, dtype=torch.float, device=device), min=1)

    def compute_losses_for_indices(
        self,
        masks_queries_logits: torch.Tensor,
        class_queries_logits: torch.Tensor,
        mask_labels: list[torch.Tensor],
        class_labels: list[torch.Tensor],
        indices,
    ) -> dict[str, Tensor]:
        num_masks = self.get_num_masks(class_labels, device=class_queries_logits.device)
        return {
            **self.loss_masks(masks_queries_logits, mask_labels, indices, num_masks),
            **self.loss_labels(class_queries_logits, class_labels, indices),
        }

    def forward(
        self,
        masks_queries_logits: torch.Tensor,
        matching_class_queries_logits: torch.Tensor,
        supervised_class_queries_logits: torch.Tensor,
        mask_labels: list[torch.Tensor],
        class_labels: list[torch.Tensor],
        auxiliary_predictions: list[dict[str, torch.Tensor]] | None = None,
    ) -> tuple[dict[str, Tensor], list[tuple[Tensor, Tensor]]]:
        indices = self.matcher(masks_queries_logits, matching_class_queries_logits, mask_labels, class_labels)
        losses = self.compute_losses_for_indices(
            masks_queries_logits,
            supervised_class_queries_logits,
            mask_labels,
            class_labels,
            indices,
        )
        if auxiliary_predictions is not None:
            for idx, aux_outputs in enumerate(auxiliary_predictions):
                aux_indices = self.matcher(
                    aux_outputs["masks_queries_logits"],
                    aux_outputs["class_queries_logits"],
                    mask_labels,
                    class_labels,
                )
                loss_dict = self.compute_losses_for_indices(
                    aux_outputs["masks_queries_logits"],
                    aux_outputs["class_queries_logits"],
                    mask_labels,
                    class_labels,
                    aux_indices,
                )
                losses.update({f"{key}_{idx}": value for key, value in loss_dict.items()})
        return losses, indices

    def weight_losses(self, loss_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        weighted = dict(loss_dict)
        for key, weight in self.weight_dict.items():
            for loss_key in list(weighted.keys()):
                if key in loss_key:
                    weighted[loss_key] = weighted[loss_key] * float(weight)
        return weighted
