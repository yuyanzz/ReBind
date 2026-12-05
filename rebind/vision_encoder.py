"""Frozen visual encoder used by ReBind."""

from __future__ import annotations

import math
from typing import Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrozenVisionEncoder(nn.Module):
    """Frozen patch features from DINOv3."""

    def __init__(
        self,
        model_name: str,
        feature_layers: str | Iterable[int] | None = None,
        model_config: dict | None = None,
    ):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        if model_config is None:
            self.model = AutoModel.from_pretrained(model_name)
        else:
            values = dict(model_config)
            model_type = values.pop("model_type")
            self.model = AutoModel.from_config(AutoConfig.for_model(model_type, **values))
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.hidden_size = int(getattr(self.model.config, "hidden_size", 384))
        if feature_layers is None or feature_layers == "":
            self.feature_layers = None
        elif isinstance(feature_layers, str):
            self.feature_layers = tuple(int(x.strip()) for x in feature_layers.split(",") if x.strip())
        else:
            self.feature_layers = tuple(int(x) for x in feature_layers)
        self.feature_dim = self.hidden_size * (len(self.feature_layers) if self.feature_layers else 1)
        self.num_register_tokens = int(getattr(self.model.config, "num_register_tokens", 0) or 0)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        super().train(False)
        self.model.eval()
        return self

    @staticmethod
    def _grid_shape(num_tokens: int, height: int, width: int) -> Tuple[int, int]:
        target_ratio = float(height) / max(float(width), 1.0)
        best = (1, int(num_tokens))
        best_score = float("inf")
        for h in range(1, int(math.sqrt(num_tokens)) + 1):
            if num_tokens % h != 0:
                continue
            for gh, gw in ((h, num_tokens // h), (num_tokens // h, h)):
                score = abs((float(gh) / max(float(gw), 1.0)) - target_ratio)
                if score < best_score:
                    best = (int(gh), int(gw))
                    best_score = score
        return best

    def _tokens_to_grid(self, hidden: torch.Tensor, height: int, width: int) -> torch.Tensor:
        special_tokens = 1 + self.num_register_tokens
        if hidden.shape[1] > special_tokens:
            patches = hidden[:, special_tokens:, :]
        elif hidden.shape[1] > 1:
            patches = hidden[:, 1:, :]
        else:
            patches = hidden
        gh, gw = self._grid_shape(patches.shape[1], height, width)
        return patches.reshape(patches.shape[0], gh, gw, patches.shape[-1]).permute(0, 3, 1, 2).contiguous()

    def _normalize(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = pixel_values.float().clamp(0, 1)
        return (x - self.mean.to(x.device, x.dtype)) / self.std.to(x.device, x.dtype)

    @torch.no_grad()
    def _model_forward(self, pixel_values: torch.Tensor, output_hidden_states: bool):
        x = self._normalize(pixel_values)
        try:
            return self.model(pixel_values=x, output_hidden_states=output_hidden_states, interpolate_pos_encoding=True)
        except TypeError:
            return self.model(pixel_values=x, output_hidden_states=output_hidden_states)

    @torch.no_grad()
    def forward_dict(self, pixel_values: torch.Tensor, layers: Iterable[int] | None = None, output_size=None) -> dict[int, torch.Tensor]:
        layer_ids = tuple(int(x) for x in (layers if layers is not None else (self.feature_layers or ())))
        if not layer_ids:
            out = self._model_forward(pixel_values, output_hidden_states=False)
            feat = self._tokens_to_grid(out.last_hidden_state.float(), pixel_values.shape[-2], pixel_values.shape[-1])
            if output_size is not None and tuple(feat.shape[-2:]) != tuple(output_size):
                feat = F.interpolate(feat, size=tuple(output_size), mode="bilinear", align_corners=False)
            return {-1: feat}
        out = self._model_forward(pixel_values, output_hidden_states=True)
        hidden_states = out.hidden_states
        if hidden_states is None:
            hidden_states = (out.last_hidden_state,)
        feats = {}
        for layer in layer_ids:
            idx = max(0, min(int(layer), len(hidden_states) - 1))
            feat_l = self._tokens_to_grid(hidden_states[idx].float(), pixel_values.shape[-2], pixel_values.shape[-1])
            if output_size is not None and tuple(feat_l.shape[-2:]) != tuple(output_size):
                feat_l = F.interpolate(feat_l, size=tuple(output_size), mode="bilinear", align_corners=False)
            feats[int(layer)] = feat_l.contiguous()
        return feats

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor, output_size=None) -> torch.Tensor:
        if self.feature_layers:
            feats_dict = self.forward_dict(pixel_values, self.feature_layers)
            feats = []
            target_size = None
            for layer in self.feature_layers:
                feat_l = feats_dict[int(layer)]
                if target_size is None:
                    target_size = feat_l.shape[-2:]
                elif feat_l.shape[-2:] != target_size:
                    feat_l = F.interpolate(feat_l, size=target_size, mode="bilinear", align_corners=False)
                feats.append(feat_l)
            feat = torch.cat(feats, dim=1).contiguous()
        else:
            feat = self.forward_dict(pixel_values)[-1]
        if output_size is not None and tuple(feat.shape[-2:]) != tuple(output_size):
            feat = F.interpolate(feat, size=tuple(output_size), mode="bilinear", align_corners=False)
        return feat
