import hashlib
from pathlib import Path

import jittor as jt

from .encoders import dinov3, swin
from .fusion import fuse
from .layers import Weights
from .mask2former import pixels, queries

RELEASE_SHA256 = "4acb5fdd512e6f045c32c2631a776d1fe3059b9c52b19a4887e0fe62caba5fcf"


class ReBind(jt.Module):
    """ReBind with the released EndoVis2018 Swin-S and DINOv3-S weights."""

    def __init__(self, state):
        self.model = Weights(state)
        for name, value in self.model.state_dict().items():
            if name.startswith(("fusion.mask_adapter.", "fusion.aligner.")):
                value.start_grad()
            else:
                value.stop_grad()

    @classmethod
    def from_checkpoint(cls, path):
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for part in iter(lambda: stream.read(2**20), b""):
                digest.update(part)
        if digest.hexdigest() != RELEASE_SHA256:
            raise ValueError(
                "Expected the official EndoVis2018 release checkpoint. Check its SHA-256."
            )
        state = jt.load(str(path))["model_state_dict"]
        return cls({k.removeprefix("model."): v for k, v in state.items()})

    def encode(self, images):
        if tuple(images.shape[1:]) != (3, 512, 512):
            raise ValueError("Expected RGB inputs in [0,1] with shape [B,3,512,512].")
        m = self.model
        with jt.no_grad():
            features = dinov3(m.vision_encoder, images)
            levels = swin(m.pixel_level_module.encoder, images)
            decoded = pixels(m.pixel_level_module.decoder, levels)
            q, masks = queries(m.transformer_module, *decoded)
            base = m.class_predictor.linear(q)
        return base, masks, q, features

    def execute(self, images):
        return fuse(self.model.fusion, *self.encode(images), training=self.is_training())

    def adapters(self):
        return {
            k: v
            for k, v in self.model.fusion.state_dict().items()
            if k.startswith(("mask_adapter.", "aligner."))
        }

    def load_adapters(self, path):
        import numpy as np

        params = self.adapters()
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != set(params):
                raise ValueError("Adapter names do not match ReBind")
            for name, param in params.items():
                arr = data[name]
                if arr.shape != tuple(param.shape) or not np.isfinite(arr).all():
                    raise ValueError(f"Invalid tensor {name}")
                param.assign(jt.array(arr))
