"""Foreground threshold, class-agnostic mask NMS and EndoVis metrics."""

import numpy as np
from jittor import nn

from .layers import resize


def decode(output, size, index=0):
    prob = nn.softmax(output["class_queries_logits"][index], dim=-1).numpy()[:, :7]
    score = prob.max(axis=1)
    labels = prob.argmax(axis=1) + 1
    result = np.zeros(size, np.uint8)
    accepted = []
    for q in np.argsort(-score, kind="stable"):
        if score[q] <= 0.5:
            break
        logits = output["masks_queries_logits"][index, int(q)]
        mask = resize(logits[None, None], size).numpy()[0, 0] > 0
        if any(2 * np.count_nonzero(mask & old) > np.count_nonzero(mask | old) for old in accepted):
            continue
        accepted.append(mask)
        result[mask & (result == 0)] = labels[q]
    return result


class SegmentationMetrics:
    def __init__(self, num_classes: int):
        self.num_classes = int(num_classes)
        self.class_intersection = np.zeros(self.num_classes, dtype=np.float64)
        self.class_union = np.zeros(self.num_classes, dtype=np.float64)
        self.class_ious = {c: [] for c in range(self.num_classes)}
        self.image_ious = []
        self.image_gt_classes = []
        self.val_gt_classes = set()

    def update(self, pred_label, gt_label):
        pred = np.asarray(pred_label).astype(np.int64)
        gt = np.asarray(gt_label).astype(np.int64)
        frame_gt_classes = set()
        for cls_id in np.unique(gt):
            if 0 <= int(cls_id) < self.num_classes:
                self.val_gt_classes.add(int(cls_id))
                frame_gt_classes.add(int(cls_id))

        frame_class_iou = {}
        for cls_id in range(self.num_classes):
            pred_bin = pred == cls_id
            gt_bin = gt == cls_id
            inter = np.logical_and(pred_bin, gt_bin).sum(dtype=np.float64)
            union = np.logical_or(pred_bin, gt_bin).sum(dtype=np.float64)
            if pred_bin.any() or gt_bin.any():
                iou = inter / union if union > 0 else 0.0
                self.class_ious[cls_id].append(float(iou))
                frame_class_iou[cls_id] = float(iou)
            self.class_intersection[cls_id] += inter
            self.class_union[cls_id] += union
        self.image_ious.append(frame_class_iou)
        self.image_gt_classes.append(frame_gt_classes)

    def compute(self):
        gt_classes = self.val_gt_classes
        total_inter = sum(self.class_intersection[c] for c in gt_classes)
        total_union = sum(self.class_union[c] for c in gt_classes)
        global_iou = total_inter / total_union if total_union > 0 else 0.0

        image_miou_values, challenge_iou_values = [], []
        for frame, frame_gt_classes in zip(self.image_ious, self.image_gt_classes):
            filtered = {c: v for c, v in frame.items() if c in gt_classes}
            if filtered:
                image_miou_values.append(float(np.mean(list(filtered.values()))))
            vals = [frame[c] for c in frame_gt_classes if c in frame]
            if vals:
                challenge_iou_values.append(float(np.mean(vals)))

        per_class = {}
        for cls_id in range(self.num_classes):
            vals = self.class_ious[cls_id]
            per_class[cls_id] = (
                float(np.mean(vals)) if cls_id in gt_classes and vals else float("nan")
            )
        valid_means = [v for c, v in per_class.items() if c in gt_classes and not np.isnan(v)]

        return {
            "global_iou": float(global_iou),
            "image_miou": float(np.mean(image_miou_values)) if image_miou_values else 0.0,
            "ch_iou": float(np.mean(challenge_iou_values)) if challenge_iou_values else 0.0,
            "mc_iou": float(np.mean(valid_means)) if valid_means else 0.0,
            "per_class": per_class,
            "class_ious": self.class_ious,
            "val_gt_classes": set(gt_classes),
        }
