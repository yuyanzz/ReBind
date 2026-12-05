"""Training criterion for the final ReBind architecture."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rebind.config import ReBindConfig
from rebind.mask2former_criterion import Mask2FormerCriterion
from rebind.modules.mask_evidence import effective_number_weight


def ramp(epoch: int | None, start: int, end: int, value: float) -> float:
    if epoch is None or epoch >= end:
        return float(value)
    if epoch < start:
        return 0.0
    return float(value) * (epoch - start) / max(end - start, 1)


def class_balanced_focal_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_counts: torch.Tensor,
    beta: float = 0.999,
    gamma: float = 2.0,
) -> torch.Tensor:
    if labels.numel() == 0:
        return logits.sum() * 0.0
    counts = class_counts.float().to(logits.device).clamp_min(1.0)
    effective = 1.0 - beta**counts
    weights = (1.0 - beta) / effective.clamp_min(1e-6)
    weights = weights / weights.mean().clamp_min(1e-6)
    cross_entropy = F.cross_entropy(
        logits.float(), labels.long(), reduction="none"
    )
    probability = torch.exp(-cross_entropy)
    return (
        weights[labels.long()] * (1.0 - probability) ** gamma * cross_entropy
    ).mean()


def sample_negative_classes(
    label: int, num_classes: int, class_weights: torch.Tensor, count: int
) -> torch.Tensor:
    probability = torch.sqrt(class_weights.float().clone())
    probability[int(label)] = 0
    probability = probability / probability.sum().clamp_min(1e-6)
    return torch.multinomial(
        probability,
        num_samples=min(int(count), num_classes - 1),
        replacement=False,
    )


def binary_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    gamma: float = 2.0,
) -> torch.Tensor:
    cross_entropy = F.binary_cross_entropy_with_logits(
        logits.float(), targets.float(), reduction="none"
    )
    probability = torch.sigmoid(logits.float())
    target_probability = probability * targets + (1.0 - probability) * (
        1.0 - targets
    )
    return (weights * (1.0 - target_probability) ** gamma * cross_entropy).mean()


class ReBindCriterion(nn.Module):
    """Mask2Former objective plus adaptation and alignment supervision."""

    def __init__(
        self,
        mask2former_loss: Mask2FormerCriterion,
        config: ReBindConfig,
        class_counts: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.segmentation = mask2former_loss
        self.config = config
        if class_counts is None:
            class_counts = torch.ones(config.num_classes)
        self.register_buffer("class_counts", class_counts.float().clamp_min(1.0))

    def set_class_counts(self, counts: torch.Tensor) -> None:
        self.class_counts.copy_(
            counts.float().to(self.class_counts.device).clamp_min(1.0)
        )

    def _class_weights(self, device: torch.device) -> torch.Tensor:
        return effective_number_weight(
            self.class_counts.to(device),
            beta=self.config.class_balance_beta,
            minimum=self.config.class_weight_min,
            maximum=self.config.class_weight_max,
        )

    @staticmethod
    def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return (values * weights).sum() / weights.sum().clamp_min(1e-6)

    def mask_evidence_loss(
        self,
        class_evidence_logits: dict[int, torch.Tensor],
        class_labels: list[torch.Tensor],
        indices,
        class_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, list[list[int]]]:
        total = None
        count = 0
        active_sets: list[list[int]] = []
        for batch, (source, target) in enumerate(indices):
            labels = class_labels[batch][target].long().to(class_weights.device)
            for query, label_tensor in zip(source.tolist(), labels.tolist()):
                label = int(label_tensor)
                negatives = sample_negative_classes(
                    label,
                    self.config.num_classes,
                    class_weights,
                    self.config.hard_negative_classes,
                ).tolist()
                active = [label, *[int(item) for item in negatives if item != label]]
                active_sets.append(active)
                targets = torch.zeros(len(active), device=class_weights.device)
                targets[0] = 1.0
                layer_losses = [
                    binary_focal_loss(
                        value[batch, query, active],
                        targets,
                        class_weights[active],
                    )
                    for value in class_evidence_logits.values()
                ]
                sample = class_weights[label] * torch.stack(layer_losses).mean()
                total = sample if total is None else total + sample
                count += 1
        if total is None:
            return next(iter(class_evidence_logits.values())).sum() * 0.0, active_sets
        return total / max(count, 1), active_sets

    def feature_mixing_loss(
        self,
        class_evidence_logits: dict[int, torch.Tensor],
        layer_weights: torch.Tensor,
        class_labels: list[torch.Tensor],
        indices,
        active_sets: list[list[int]],
    ) -> torch.Tensor:
        losses = []
        offset = 0
        for batch, (source, target) in enumerate(indices):
            labels = class_labels[batch][target].long().to(layer_weights.device)
            for query, label in zip(source.tolist(), labels.tolist()):
                active = active_sets[offset]
                offset += 1
                for class_id in active:
                    target_value = float(class_id == int(label))
                    per_layer = torch.stack(
                        [
                            F.binary_cross_entropy_with_logits(
                                value[batch, query, class_id].float(),
                                torch.tensor(
                                    target_value, device=layer_weights.device
                                ),
                                reduction="none",
                            )
                            for value in class_evidence_logits.values()
                        ]
                    )
                    with torch.no_grad():
                        target_distribution = F.softmax(-per_layer, dim=0)
                    prediction = layer_weights[:, class_id].clamp_min(1e-8)
                    losses.append(
                        (
                            target_distribution
                            * (
                                target_distribution.clamp_min(1e-8).log()
                                - prediction.log()
                            )
                        ).sum()
                    )
        if not losses:
            return layer_weights.sum() * 0.0
        return torch.stack(losses).mean()

    def adaptation_loss(
        self,
        base_logits: torch.Tensor,
        mask_evidence: torch.Tensor,
        class_labels: list[torch.Tensor],
        indices,
    ) -> torch.Tensor:
        total = base_logits.sum() * 0.0
        count = 0
        for batch, (source, target) in enumerate(indices):
            if source.numel() == 0:
                continue
            labels = class_labels[batch][target].long().to(base_logits.device)
            revised = (
                base_logits[batch, source, : self.config.num_classes].detach()
                + mask_evidence[batch, source]
            )
            total = total + class_balanced_focal_loss(
                revised, labels, self.class_counts
            )
            count += 1
        return total / max(float(count), 1.0)

    def sparse_alignment_loss(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        valid: torch.Tensor,
        valid_weight: torch.Tensor,
    ) -> torch.Tensor:
        smoothed = torch.where(
            target > 0.5,
            torch.full_like(target, 1.0 - self.config.positive_smoothing),
            target,
        )
        probability = torch.sigmoid(logits.float())
        positive = (
            -smoothed
            * torch.log(probability.clamp_min(1e-6))
        )
        negative = (
            -(1.0 - smoothed)
            * torch.log((1.0 - probability).clamp_min(1e-6))
            * probability.pow(self.config.negative_focal_gamma)
        )
        class_weights = self._class_weights(logits.device)
        losses = []
        for class_id in range(logits.shape[-1]):
            valid_class = valid[..., class_id] > 0
            if not valid_class.any():
                continue
            positive_mask = valid_class & (target[..., class_id] > 0.5)
            negative_mask = valid_class & ~positive_mask
            terms = []
            if positive_mask.any():
                terms.append(
                    self.config.positive_weight
                    * class_weights[class_id]
                    * self._weighted_mean(
                        positive[..., class_id][positive_mask],
                        valid_weight[..., class_id][positive_mask],
                    )
                )
            if negative_mask.any():
                terms.append(
                    self.config.negative_weight
                    * self._weighted_mean(
                        negative[..., class_id][negative_mask],
                        valid_weight[..., class_id][negative_mask],
                    )
                    / class_weights[class_id].clamp_min(1e-6)
                )
            if terms:
                losses.append(torch.stack(terms).mean())
        return torch.stack(losses).mean() if losses else logits.sum() * 0.0

    def ranking_loss(self, logits, class_labels, indices) -> torch.Tensor:
        class_weights = self._class_weights(logits.device)
        losses, weights = [], []
        count = min(
            max(self.config.matched_hard_negatives, 1),
            self.config.num_classes - 1,
        )
        for batch, (source, target) in enumerate(indices):
            if source.numel() == 0:
                continue
            source = source.to(logits.device)
            labels = class_labels[batch][target].long().to(logits.device)
            score = logits[batch, source].float()
            positive = score.gather(1, labels[:, None])
            detached = score.detach().clone()
            detached.scatter_(1, labels[:, None], -1e4)
            negative_ids = torch.topk(detached, k=count, dim=-1).indices
            negative = score.gather(1, negative_ids)
            rank = F.softplus(self.config.ranking_margin + negative - positive)
            losses.append(rank.flatten())
            weights.append(
                class_weights[labels, None].expand_as(rank).flatten()
            )
        if not losses:
            return logits.sum() * 0.0
        return self._weighted_mean(torch.cat(losses), torch.cat(weights))

    def query_alignment_loss(
        self,
        logits: torch.Tensor,
        base_logits: torch.Tensor,
        pred_masks: torch.Tensor,
        class_labels: list[torch.Tensor],
        indices,
        epoch: int | None,
    ) -> torch.Tensor:
        batch_size, num_queries, num_classes = logits.shape
        target = torch.zeros_like(logits)
        valid = torch.zeros_like(logits)
        valid_weight = torch.zeros_like(logits)
        matched = torch.zeros(
            (batch_size, num_queries), dtype=torch.bool, device=logits.device
        )

        for batch, (source, target_index) in enumerate(indices):
            if source.numel() == 0:
                continue
            source = source.to(logits.device)
            labels = class_labels[batch][target_index].long().to(logits.device)
            matched[batch, source] = True
            target[batch, source, labels] = 1.0
            valid[batch, source, labels] = 1.0
            valid_weight[batch, source, labels] = 1.0
            count = min(self.config.matched_hard_negatives, num_classes - 1)
            if count:
                scores = logits[batch, source].detach().clone()
                scores.scatter_(1, labels[:, None], -1e4)
                negative = torch.topk(scores, k=count, dim=-1).indices
                valid[batch, source[:, None], negative] = 1.0
                valid_weight[batch, source[:, None], negative] = 1.0

        use_unmatched = epoch is None or epoch >= self.config.unmatched_start_epoch
        probability = F.softmax(base_logits.detach().float(), dim=-1)
        foreground_mass = 1.0 - probability[..., num_classes]
        mask_confidence = pred_masks.detach().sigmoid().flatten(2).amax(dim=-1)
        hard = (~matched) & (
            (foreground_mass > self.config.foreground_mass_threshold)
            | (mask_confidence > self.config.mask_confidence_threshold)
        )
        if use_unmatched and self.config.unmatched_hard_negatives > 0:
            for batch in range(batch_size):
                query_ids = hard[batch].nonzero(as_tuple=False).flatten()
                if query_ids.numel() > self.config.max_unmatched_per_image:
                    hard_score = torch.maximum(
                        foreground_mass[batch, query_ids],
                        mask_confidence[batch, query_ids],
                    )
                    query_ids = query_ids[
                        torch.topk(
                            hard_score, k=self.config.max_unmatched_per_image
                        ).indices
                    ]
                if query_ids.numel() == 0:
                    continue
                count = min(self.config.unmatched_hard_negatives, num_classes)
                values, negative = torch.topk(
                    logits[batch, query_ids].detach(), k=count, dim=-1
                )
                keep = values > self.config.alignment_score_threshold
                expanded = query_ids[:, None].expand_as(negative)
                valid[batch, expanded[keep], negative[keep]] = 1.0
                valid_weight[batch, expanded[keep], negative[keep]] = (
                    self.config.unmatched_negative_weight
                )

        sparse = self.sparse_alignment_loss(logits, target, valid, valid_weight)
        ranking = self.ranking_loss(logits, class_labels, indices)
        return sparse + self.config.ranking_weight * ranking

    def scene_classification_loss(
        self, logits: torch.Tensor, class_labels: list[torch.Tensor]
    ) -> torch.Tensor:
        target = torch.zeros_like(logits)
        for batch, labels in enumerate(class_labels):
            present = labels.long().to(logits.device)
            present = present[
                (present >= 0) & (present < self.config.num_classes)
            ].unique()
            target[batch, present] = 1.0
        valid = torch.ones_like(target)
        return self.sparse_alignment_loss(logits, target, valid, valid)

    def final_background_loss(self, logits, indices) -> torch.Tensor:
        batch_size, num_queries = logits.shape[:2]
        matched = torch.zeros(
            (batch_size, num_queries), dtype=torch.bool, device=logits.device
        )
        for batch, (source, _) in enumerate(indices):
            matched[batch, source.to(logits.device)] = True
        unmatched = ~matched
        if not unmatched.any():
            return logits.sum() * 0.0
        target = torch.full(
            (int(unmatched.sum()),),
            self.config.num_classes,
            dtype=torch.long,
            device=logits.device,
        )
        return F.cross_entropy(logits[unmatched].float(), target)

    def correction_restraint_loss(
        self,
        base_logits: torch.Tensor,
        final_logits: torch.Tensor,
        class_labels: list[torch.Tensor],
        indices,
    ) -> torch.Tensor:
        """Preserve matched queries that the frozen base already classifies correctly."""

        losses, weights = [], []
        base_prediction = base_logits.detach().argmax(dim=-1)
        class_weights = self._class_weights(final_logits.device)
        for batch, (source, target) in enumerate(indices):
            if source.numel() == 0:
                continue
            source = source.to(final_logits.device)
            labels = class_labels[batch][target].long().to(final_logits.device)
            correct = base_prediction[batch, source] == labels
            if not correct.any():
                continue
            source = source[correct]
            labels = labels[correct]
            reference = F.softmax(base_logits[batch, source].detach().float(), dim=-1)
            revised = F.log_softmax(final_logits[batch, source].float(), dim=-1)
            losses.append(
                F.kl_div(revised, reference, reduction="none").sum(dim=-1)
            )
            weights.append(class_weights[labels])
        if not losses:
            return final_logits.sum() * 0.0
        return self._weighted_mean(torch.cat(losses), torch.cat(weights))

    def joint_path_loss(
        self,
        final_logits: torch.Tensor,
        class_labels: list[torch.Tensor],
        indices,
    ) -> torch.Tensor:
        """Apply explicit foreground supervision to the deployed joint path."""

        logits, labels = [], []
        for batch, (source, target) in enumerate(indices):
            if source.numel() == 0:
                continue
            source = source.to(final_logits.device)
            labels.append(
                class_labels[batch][target].long().to(final_logits.device)
            )
            logits.append(final_logits[batch, source])
        if not labels:
            return final_logits.sum() * 0.0
        labels = torch.cat(labels)
        logits = torch.cat(logits)
        return class_balanced_focal_loss(
            logits, labels, self.class_counts
        )

    def attribution_complement_loss(
        self,
        base_logits: torch.Tensor,
        final_logits: torch.Tensor,
        class_labels: list[torch.Tensor],
        indices,
        fusion: dict[str, object],
        teacher: dict[str, object] | None = None,
    ) -> torch.Tensor:
        """Teach only the weaker expert on confidently attributable conflicts.

        MEA-only and SQA-only predictions provide online counterfactuals.  An
        optional EMA teacher attributes each GT instance after independently
        matching its queries, avoiding any assumption that teacher and student
        query indices remain aligned.  A correction is active only when their
        joint path is worse than the stronger expert.  Losses are averaged
        within each foreground class before averaging across classes, so a
        frequent instrument cannot dominate complementary learning.
        """

        foreground = base_logits[..., : self.config.num_classes]
        no_object = base_logits[..., self.config.num_classes :]
        mea_residual = fusion["mask_evidence"]
        sqa_residual = fusion["alignment_residual"]
        labels, base_fg, noobj, mea, sqa = [], [], [], [], []
        teacher_base_fg, teacher_noobj = [], []
        teacher_mea, teacher_sqa = [], []
        for batch, (source, target) in enumerate(indices):
            if source.numel() == 0:
                continue
            source = source.to(base_logits.device)
            target = target.to(base_logits.device)
            teacher_source = None
            if teacher is not None:
                teacher_indices = teacher["indices"]
                candidate_source, candidate_target = teacher_indices[batch]
                target_to_source = {
                    int(item): int(query)
                    for query, item in zip(candidate_source, candidate_target)
                }
                keep = torch.tensor(
                    [int(item) in target_to_source for item in target],
                    dtype=torch.bool,
                    device=target.device,
                )
                if not keep.any():
                    continue
                source = source[keep]
                target = target[keep]
                teacher_source = torch.tensor(
                    [target_to_source[int(item)] for item in target],
                    dtype=torch.long,
                    device=base_logits.device,
                )
            labels.append(class_labels[batch][target].long().to(base_logits.device))
            base_fg.append(foreground[batch, source])
            noobj.append(no_object[batch, source])
            mea.append(mea_residual[batch, source])
            sqa.append(sqa_residual[batch, source])
            if teacher_source is not None:
                teacher_logits = teacher["base_logits"]
                teacher_fusion = teacher["fusion"]
                teacher_base_fg.append(
                    teacher_logits[batch, teacher_source, : self.config.num_classes]
                )
                teacher_noobj.append(
                    teacher_logits[batch, teacher_source, self.config.num_classes :]
                )
                teacher_mea.append(
                    teacher_fusion["mask_evidence"][batch, teacher_source]
                )
                teacher_sqa.append(
                    teacher_fusion["alignment_residual"][batch, teacher_source]
                )
        if not labels:
            return final_logits.sum() * 0.0

        labels = torch.cat(labels)
        base_fg = torch.cat(base_fg)
        noobj = torch.cat(noobj)
        mea = torch.cat(mea)
        sqa = torch.cat(sqa)
        with torch.no_grad():
            if teacher is None:
                attribution_base = base_fg.detach()
                attribution_noobj = noobj.detach()
                attribution_mea = mea.detach()
                attribution_sqa = sqa.detach()
            else:
                attribution_base = torch.cat(teacher_base_fg)
                attribution_noobj = torch.cat(teacher_noobj)
                attribution_mea = torch.cat(teacher_mea)
                attribution_sqa = torch.cat(teacher_sqa)
            mea_logits = torch.cat(
                (attribution_base + attribution_mea, attribution_noobj), dim=-1
            )
            sqa_logits = torch.cat(
                (attribution_base + attribution_sqa, attribution_noobj), dim=-1
            )
            joint_logits = torch.cat(
                (
                    attribution_base + attribution_mea + attribution_sqa,
                    attribution_noobj,
                ),
                dim=-1,
            )
            mea_ce = F.cross_entropy(mea_logits.float(), labels, reduction="none")
            sqa_ce = F.cross_entropy(sqa_logits.float(), labels, reduction="none")
            joint_ce = F.cross_entropy(
                joint_logits.float(), labels, reduction="none"
            )
            best_ce = torch.minimum(mea_ce, sqa_ce)
            regret = (joint_ce - best_ce).clamp_min(0.0)
            attribution = (mea_ce - sqa_ce).abs() / (
                mea_ce + sqa_ce + torch.finfo(mea_ce.dtype).eps
            )
            severity = regret / (
                joint_ce + best_ce + torch.finfo(joint_ce.dtype).eps
            )
            confidence = attribution * severity
            active = confidence > 0
            mea_is_better = mea_ce <= sqa_ce

        corrected_foreground = torch.where(
            mea_is_better[:, None],
            (base_fg + mea).detach() + sqa,
            (base_fg + sqa).detach() + mea,
        )
        corrected = torch.cat((corrected_foreground, noobj.detach()), dim=-1)
        correction_ce = F.cross_entropy(
            corrected.float(), labels, reduction="none"
        )
        class_losses = []
        for class_id in labels.unique():
            selected = active & (labels == class_id)
            if selected.any():
                class_losses.append(
                    self._weighted_mean(
                        correction_ce[selected], confidence[selected]
                    )
                )
        if not class_losses:
            return final_logits.sum() * 0.0
        return torch.stack(class_losses).mean()

    def forward(
        self,
        base_logits: torch.Tensor,
        final_logits: torch.Tensor,
        pred_masks: torch.Tensor,
        mask_labels: list[torch.Tensor],
        class_labels: list[torch.Tensor],
        indices,
        auxiliary_predictions: list[dict[str, torch.Tensor]],
        fusion: dict[str, object],
        epoch: int | None,
        attribution_teacher: dict[str, object] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        losses = self.segmentation.compute_losses_for_indices(
            pred_masks, base_logits, mask_labels, class_labels, indices
        )
        for index, auxiliary in enumerate(auxiliary_predictions):
            auxiliary_indices = self.segmentation.matcher(
                auxiliary["masks_queries_logits"],
                auxiliary["class_queries_logits"],
                mask_labels,
                class_labels,
            )
            auxiliary_losses = self.segmentation.compute_losses_for_indices(
                auxiliary["masks_queries_logits"],
                auxiliary["class_queries_logits"],
                mask_labels,
                class_labels,
                auxiliary_indices,
            )
            losses.update(
                {f"{name}_{index}": value for name, value in auxiliary_losses.items()}
            )

        adapter = fusion["mask_adapter"]
        mask_loss, active_sets = self.mask_evidence_loss(
            adapter["class_evidence_logits"],
            class_labels,
            indices,
            fusion["class_balance"],
        )
        losses["loss_mask_evidence"] = (
            mask_loss * self.config.loss_mask_evidence
        )
        mixing_weight = ramp(epoch, 2, 10, self.config.loss_feature_mixing)
        losses["loss_feature_mixing"] = self.feature_mixing_loss(
            adapter["class_evidence_logits"],
            adapter["feature_weights"],
            class_labels,
            indices,
            active_sets,
        ) * mixing_weight
        losses["loss_adaptation"] = self.adaptation_loss(
            base_logits,
            fusion["mask_evidence"],
            class_labels,
            indices,
        ) * self.config.loss_adaptation

        query_alignment = self.query_alignment_loss(
            fusion["query_class_scores"],
            base_logits,
            pred_masks,
            class_labels,
            indices,
            epoch,
        )
        scene_classification = self.scene_classification_loss(
            fusion["scene_class_scores"], class_labels
        )
        losses["loss_query_alignment"] = (
            0.5 * self.config.loss_alignment * query_alignment
        )
        losses["loss_scene_classification"] = (
            0.5 * self.config.loss_alignment * scene_classification
        )
        losses["loss_final_background"] = (
            self.config.loss_final_background
            * self.final_background_loss(final_logits, indices)
        )
        losses["loss_correction_restraint"] = (
            self.config.loss_correction_restraint
            * self.correction_restraint_loss(
                base_logits,
                final_logits,
                class_labels,
                indices,
            )
        )

        joint_weight = ramp(epoch, 1, 6, self.config.loss_joint_foreground)
        losses["loss_joint_foreground"] = joint_weight * self.joint_path_loss(
            final_logits, class_labels, indices
        )
        attribution_weight = ramp(
            epoch,
            self.config.attribution_start_epoch,
            self.config.attribution_full_epoch,
            self.config.loss_attribution_complement,
        )
        losses["loss_attribution_complement"] = attribution_weight * (
            self.attribution_complement_loss(
                base_logits,
                final_logits,
                class_labels,
                indices,
                fusion,
                attribution_teacher,
            )
        )

        weighted = {}
        for name, value in losses.items():
            if name.startswith(("loss_mask", "loss_dice", "loss_cross_entropy")):
                weighted[name] = self.segmentation.weight_losses({name: value})[name]
            else:
                weighted[name] = value
        return sum(weighted.values()), weighted
