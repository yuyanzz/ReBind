"""Scene recognition followed by query-level class alignment."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SceneQueryAligner(nn.Module):
    """Factor class evidence into scene recognition and query alignment.

    Learned class tokens first read the complete frozen foundation field, then
    the complete detached Mask2Former query set. The updated tokens predict an
    scene-level class score and a query-class alignment energy.
    """

    def __init__(
        self,
        vision_dim: int,
        query_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)

        self.class_tokens = nn.Parameter(
            torch.randn(num_classes, hidden_dim) * 0.02
        )
        self.scene_projection = nn.Sequential(
            nn.Linear(vision_dim, hidden_dim), nn.LayerNorm(hidden_dim)
        )
        self.query_projection = nn.Sequential(
            nn.Linear(query_dim, hidden_dim), nn.LayerNorm(hidden_dim)
        )
        self.scene_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, batch_first=True
        )
        self.query_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, batch_first=True
        )
        self.scene_norm = nn.LayerNorm(hidden_dim)
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.refinement_norm = nn.LayerNorm(hidden_dim)
        self.refinement = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.scene_classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.query_alignment = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.class_alignment = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(
        self,
        vision_tokens: torch.Tensor,
        decoder_queries: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False):
            scene = self.scene_projection(vision_tokens.detach().float())
            query = self.query_projection(decoder_queries.detach().float())
            token = self.class_tokens.float().unsqueeze(0).expand(
                scene.shape[0], -1, -1
            )

            scene_update = self.scene_attention(
                token, scene, scene, need_weights=False
            )[0]
            token = self.scene_norm(token + scene_update)
            query_update = self.query_attention(
                token, query, query, need_weights=False
            )[0]
            token = self.query_norm(token + query_update)
            token = token + self.refinement(self.refinement_norm(token))

            scene_logits = self.scene_classifier(token).squeeze(-1)
            query_energy = self.query_alignment(query)
            class_energy = self.class_alignment(token)
            alignment_logits = torch.einsum(
                "bqd,bcd->bqc", query_energy, class_energy
            ) / math.sqrt(self.hidden_dim)
            query_logits = alignment_logits + scene_logits.unsqueeze(1)
        return query_logits, scene_logits, alignment_logits
