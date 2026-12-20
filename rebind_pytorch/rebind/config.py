"""Typed configuration for ReBind."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping


def parse_layers(value: str | list[int] | tuple[int, ...]) -> tuple[int, ...]:
    if isinstance(value, str):
        return tuple(int(item.strip()) for item in value.split(",") if item.strip())
    return tuple(int(item) for item in value)


@dataclass(frozen=True)
class ReBindConfig:
    """Configuration of the released ReBind architecture and objectives."""

    num_classes: int = 7
    mask2former_model: str = "facebook/mask2former-swin-small-ade-semantic"
    foundation_model: str = "checkpoints/dinov3-vits16"
    foundation_layers: tuple[int, ...] = (4, 8, 12)
    foundation_batch_size: int | None = None

    mask_adapter_dim: int = 128
    mask_evidence_dropout: float = 0.1

    alignment_dim: int = 256
    alignment_heads: int = 4

    matcher_class_weight: float = 0.2
    loss_mask_evidence: float = 0.5
    loss_adaptation: float = 0.5
    loss_feature_mixing: float = 0.1
    loss_alignment: float = 0.5
    loss_final_background: float = 1.0
    loss_joint_foreground: float = 0.0
    loss_attribution_complement: float = 0.0
    loss_correction_restraint: float = 0.0
    attribution_start_epoch: int = 2
    attribution_full_epoch: int = 10
    hard_negative_classes: int = 3
    matched_hard_negatives: int = 1
    unmatched_hard_negatives: int = 1
    foreground_mass_threshold: float = 0.2
    mask_confidence_threshold: float = 0.5
    alignment_score_threshold: float = 0.2
    positive_weight: float = 3.0
    unmatched_start_epoch: int = 5
    negative_focal_gamma: float = 4.0
    positive_smoothing: float = 0.0
    max_unmatched_per_image: int = 20
    class_balance_beta: float = 0.999
    class_weight_min: float = 0.5
    class_weight_max: float = 5.0
    negative_weight: float = 1.0
    unmatched_negative_weight: float = 0.25
    ranking_weight: float = 0.75
    ranking_margin: float = 0.5

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "ReBindConfig":
        """Build a configuration while rejecting unknown release options."""

        known = cls.__dataclass_fields__
        unknown = sorted(set(values) - set(known))
        if unknown:
            raise ValueError(f"Unknown ReBind configuration fields: {unknown}")
        normalized = dict(values)
        if "foundation_layers" in normalized:
            normalized["foundation_layers"] = parse_layers(
                normalized["foundation_layers"]
            )
        return cls(**normalized)

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values["foundation_layers"] = list(self.foundation_layers)
        return values
