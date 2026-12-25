"""Semantic reconstruction and EndoVis evaluation metrics."""

import numpy as np
import torch
import torch.nn.functional as F


def predict_instance_label(
    class_queries_logits: torch.Tensor,
    masks_queries_logits: torch.Tensor,
    image_size,
    object_threshold: float = 0.5,
    iou_threshold: float = 0.5,
    ignore_index: int = 255,
):
    H, W = int(image_size[0]), int(image_size[1])
    pred_probs = F.softmax(class_queries_logits.float(), dim=-1)[:, :-1]
    scores, labels = pred_probs.max(dim=-1)
    pred_label = torch.full((H, W), ignore_index, dtype=torch.long, device=class_queries_logits.device)

    keep = scores > object_threshold
    if not keep.any():
        return pred_label

    kept_scores = scores[keep]
    kept_labels = labels[keep]
    kept_masks = masks_queries_logits[keep]
    up_masks = F.interpolate(
        kept_masks.unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False
    )[0] > 0

    final_masks, final_labels = [], []
    for idx in torch.argsort(kept_scores, descending=True):
        cur_mask = up_masks[idx]
        overlap = False
        for old_mask in final_masks:
            inter = (cur_mask & old_mask).sum().float()
            union = (cur_mask | old_mask).sum().float()
            if union > 0 and (inter / union) > iou_threshold:
                overlap = True
                break
        if not overlap:
            final_masks.append(cur_mask)
            final_labels.append(kept_labels[idx])

    for mask, label in reversed(list(zip(final_masks, final_labels))):
        pred_label[mask] = label.item()
    return pred_label


class SegmentationMetrics:
    def __init__(self, num_classes: int):
        self.num_classes = int(num_classes)
        self.class_intersection = np.zeros(self.num_classes, dtype=np.float64)
        self.class_union = np.zeros(self.num_classes, dtype=np.float64)
        self.class_ious = {c: [] for c in range(self.num_classes)}
        self.image_ious = []
        self.image_gt_classes = []
        self.val_gt_classes = set()

    @staticmethod
    def _to_numpy(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def update(self, pred_label, gt_label):
        pred = self._to_numpy(pred_label).astype(np.int64)
        gt = self._to_numpy(gt_label).astype(np.int64)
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
            per_class[cls_id] = float(np.mean(vals)) if cls_id in gt_classes and vals else float("nan")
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


@torch.inference_mode()
def accumulate(model, loader, device, metrics):
    model.eval()
    seen = 0
    for batch in loader:
        output = model(batch["image"].to(device, non_blocking=True))
        for i, label in enumerate(batch["label"]):
            prediction = predict_instance_label(
                output["class_queries_logits"][i], output["masks_queries_logits"][i],
                label.shape, object_threshold=0.5, iou_threshold=0.5,
            )
            metrics.update(prediction, label)
            seen += 1
    if seen != len(loader.dataset):
        raise ValueError(f"Evaluated {seen} of {len(loader.dataset)} frames")
    return seen
