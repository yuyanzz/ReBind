"""Compare native Jittor outputs to reference masks from the original release."""

import argparse
import hashlib
import sys
from pathlib import Path

import jittor as jt
import numpy as np
from PIL import Image

from rebind import ReBind
from rebind.evaluation import decode

# SHA-256 of uint8 maps produced by yuyanzz/ReBind at 826558b on CPU.
EXPECTED = [
    "a8c5111202116a7ea1d19498662180e186dbd44e433ee5495cba1b087abb395f",
    "d59055d9214ef9f766d01f7de70d7ff78f97893b83ed0f2578e8b51cf0989590",
    "67df93071b8a7d650febe0086af6cdbf13a88281c62beb8fab1f81ce19f0e4b8",
    "9f2a4211cfa99860c1060b9f11d097ae30d0b39cf5f31fbd8e165d532f948fa3",
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/rebind-endovis2018.pt")
    model = ReBind.from_checkpoint(p.parse_args().checkpoint).eval()
    with Image.open(Path(__file__).resolve().parents[2] / "assets/teaser.png") as src:
        scale = src.width / 700
        for i, y in enumerate([61, 143, 235, 317]):
            box = tuple(int(v * scale) for v in (332, y, 403, y + 72))
            crop = src.crop(box).convert("RGB")
            rgb = crop.resize((512, 512), Image.Resampling.BILINEAR)
            x = np.asarray(rgb, np.float32).transpose(2, 0, 1)[None] / 255
            with jt.no_grad():
                out = model(jt.array(np.ascontiguousarray(x)))
                mask = decode(out, (crop.height, crop.width))
                base = out["base_class_queries_logits"].numpy()
                final = out["class_queries_logits"].numpy()
                np.testing.assert_array_equal(base[..., -1], final[..., -1])
                assert np.isfinite(final).all()
                digest = hashlib.sha256(mask.tobytes()).hexdigest()
                if digest != EXPECTED[i]:
                    raise AssertionError(f"Crop {i}: reference label map mismatch ({digest})")
            print(f"Crop {i}: {mask.size} pixels match")
    assert "torch" not in sys.modules


if __name__ == "__main__":
    main()
