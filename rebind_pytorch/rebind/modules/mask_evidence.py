"""Mask-conditioned evidence adaptation.

The adapter reads frozen visual features inside each query mask. Every selected
feature layer owns a lightweight evidence projector; a class-wise mixer combines
their prior-corrected residuals.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def effective_number_weight(
    class_counts: torch.Tensor,
    beta: float = 0.999,
    minimum: float = 0.5,
    maximum: float = 3.0,
) -> torch.Tensor:
    counts = class_counts.float().clamp_min(1.0)
    effective = (1.0 - beta**counts) / (1.0 - beta)
    weights = effective.clamp_min(1e-6).reciprocal()
    return (weights / weights.mean().clamp_min(1e-6)).clamp(minimum, maximum)


def binary_prior_logit(class_counts: torch.Tensor) -> torch.Tensor:
    counts = class_counts.float().clamp_min(0.0)
    probability = (counts + 1.0) / (counts.sum() + counts.numel())
    return torch.logit(probability)


class MaskAwarePooling(nn.Module):
    """Attention-pool foundation tokens inside a soft query mask."""

    def __init__(self, vision_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(vision_dim, hidden_dim)
        self.score = nn.Linear(hidden_dim, 1)
        self.norm = nn.LayerNorm(hidden_dim)
        self.gamma_raw = nn.Parameter(torch.tensor(1.0))

    def forward(
        self, features: torch.Tensor, masks: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, height, width = features.shape
        tokens = features.flatten(2).transpose(1, 2).contiguous()
        mask = masks.flatten(2).float()
        projected = self.proj(tokens)
        token_score = self.score(projected).transpose(1, 2)
        mask_strength = F.softplus(self.gamma_raw)
        attention = F.softmax(
            token_score + mask_strength * torch.log(mask.clamp_min(1e-6)), dim=-1
        )
        pooled = self.norm(torch.bmm(attention, projected))
        return pooled, attention.reshape(batch, masks.shape[1], height, width)


class EvidenceProjector(nn.Module):
    """Predict independent class evidence from one pooled region feature."""

    def __init__(self, hidden_dim: int, num_classes: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class ClasswiseFeatureMixer(nn.Module):
    """Learn a separate foundation-layer mixture for every class."""

    def __init__(self, num_layers: int, num_classes: int) -> None:
        super().__init__()
        self.mixing_logits = nn.Parameter(torch.zeros(num_layers, num_classes))

    def forward(self) -> torch.Tensor:
        return F.softmax(self.mixing_logits, dim=0)


class MaskEvidenceAdapter(nn.Module):
    """Convert multi-layer mask evidence into a foreground logit residual."""

    def __init__(
        self,
        vision_dim: int,
        num_classes: int,
        layers: tuple[int, ...],
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.layers = tuple(int(layer) for layer in layers)
        self.num_classes = int(num_classes)

        self.pooling = nn.ModuleDict(
            {
                str(layer): MaskAwarePooling(vision_dim, hidden_dim)
                for layer in self.layers
            }
        )
        self.projectors = nn.ModuleDict(
            {
                str(layer): EvidenceProjector(
                    hidden_dim, num_classes, dropout=dropout
                )
                for layer in self.layers
            }
        )
        self.mixer = ClasswiseFeatureMixer(
            len(self.layers), num_classes
        )
        self.class_gain = nn.Parameter(torch.ones(num_classes))

    def forward(
        self,
        query_masks: torch.Tensor,
        vision_features: dict[int, torch.Tensor],
        class_prior: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, object]]:
        residuals = []
        specialist_logits: dict[int, torch.Tensor] = {}
        attentions: dict[int, torch.Tensor] = {}

        for index, layer in enumerate(self.layers):
            features = vision_features[layer]
            mask = F.interpolate(
                query_masks.float(),
                size=features.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).detach()
            pooled, attention = self.pooling[str(layer)](features, mask)
            logits = self.projectors[str(layer)](pooled)
            residual = logits - class_prior.view(
                1, 1, self.num_classes
            )
            residuals.append(residual)
            specialist_logits[layer] = logits
            attentions[layer] = attention

        stacked = torch.stack(residuals, dim=0)
        feature_weights = self.mixer()
        mixed = (feature_weights[:, None, None, :] * stacked).sum(dim=0)
        centered = mixed - mixed.mean(dim=-1, keepdim=True)
        gain = self.class_gain.view(1, 1, self.num_classes)
        evidence = gain * centered
        return evidence, {
            "class_evidence_logits": specialist_logits,
            "feature_residuals": stacked,
            "mixed_evidence": mixed,
            "centered_evidence": centered,
            "feature_weights": feature_weights,
            "gain": gain,
            "pooling_weights": attentions,
        }
