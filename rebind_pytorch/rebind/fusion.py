"""Evidence fusion for ReBind."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rebind.modules import SceneQueryAligner, MaskEvidenceAdapter
from rebind.modules.mask_evidence import binary_prior_logit, effective_number_weight


class EvidenceFusionHead(nn.Module):
    """Fuse mask-conditioned evidence with scene-query alignment."""

    def __init__(
        self,
        vision_dim: int,
        query_dim: int,
        num_classes: int,
        layers: tuple[int, ...],
        mask_adapter_dim: int = 128,
        mask_evidence_dropout: float = 0.1,
        alignment_dim: int = 256,
        alignment_heads: int = 4,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.layers = tuple(int(layer) for layer in layers)
        self.mask_adapter = MaskEvidenceAdapter(
            vision_dim=vision_dim,
            num_classes=num_classes,
            layers=self.layers,
            hidden_dim=mask_adapter_dim,
            dropout=mask_evidence_dropout,
        )
        self.aligner = SceneQueryAligner(
            vision_dim=vision_dim,
            query_dim=query_dim,
            num_classes=num_classes,
            hidden_dim=alignment_dim,
            num_heads=alignment_heads,
        )
        self.register_buffer("class_prior", torch.zeros(num_classes))
        self.register_buffer("class_balance", torch.ones(num_classes))

    def set_class_statistics(self, class_counts: torch.Tensor) -> None:
        self.class_prior.copy_(
            binary_prior_logit(class_counts).to(self.class_prior.device)
        )
        self.class_balance.copy_(
            effective_number_weight(class_counts).to(self.class_balance.device)
        )

    def forward(
        self,
        base_logits: torch.Tensor,
        roi_masks: torch.Tensor,
        vision_features: dict[int, torch.Tensor],
        decoder_queries: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, object]]:
        foreground = base_logits[..., : self.num_classes]
        no_object = base_logits[..., self.num_classes :]

        mask_evidence, adapter_state = self.mask_adapter(
            roi_masks, vision_features, self.class_prior
        )
        adapted_logits = foreground + mask_evidence

        last_features = vision_features[self.layers[-1]]
        vision_tokens = last_features.flatten(2).transpose(1, 2).contiguous()
        query_scores, scene_scores, alignment_logits = self.aligner(
            vision_tokens, decoder_queries
        )
        scene_residual = F.logsigmoid(scene_scores) - F.logsigmoid(
            self.class_prior
        ).view(1, self.num_classes)
        query_residual = alignment_logits - alignment_logits.mean(
            dim=-1, keepdim=True
        )
        alignment_residual = scene_residual.unsqueeze(1) + query_residual
        alignment_residual = alignment_residual - alignment_residual.mean(
            dim=-1, keepdim=True
        )

        final_foreground = adapted_logits + alignment_residual
        final_logits = torch.cat((final_foreground, no_object), dim=-1)
        adapter_only_logits = torch.cat((adapted_logits, no_object), dim=-1)
        return final_logits, {
            "mask_adapter": adapter_state,
            "mask_evidence": mask_evidence,
            "adapted_logits": adapter_only_logits,
            "query_class_scores": query_scores,
            "scene_class_scores": scene_scores,
            "alignment_logits": alignment_logits,
            "alignment_residual": alignment_residual,
            "class_balance": self.class_balance,
        }
