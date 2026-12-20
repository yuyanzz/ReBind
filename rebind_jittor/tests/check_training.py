"""Exercise adapter training, EMA serialization and the empty-image branch."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import jittor as jt
import numpy as np

from rebind import ReBind
from train import Trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/rebind-endovis2018.pt")
    jt.set_global_seed(2026)
    model = ReBind.from_checkpoint(parser.parse_args().checkpoint)
    trainer = Trainer(model, 1e-5, 2026)
    before = {k: v.numpy().copy() for k, v in trainer.params.items()}
    x = np.random.default_rng(2026).random((3, 512, 512), dtype=np.float32)
    y = np.zeros((512, 512), np.uint8)
    y[50:220, 10:150] = 2
    y[200:500, 200:440] = 7
    value = trainer.step(x, y, 15)
    print("Foreground loss", value)
    for prefix in ("mask_adapter.", "aligner."):
        assert any(
            np.any(v.numpy() != before[k])
            for k, v in trainer.params.items()
            if k.startswith(prefix)
        )
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "ema.npz"
        trainer.save(path)
        model.load_adapters(path)
        for name, var in model.adapters().items():
            np.testing.assert_array_equal(var.numpy(), trainer.shadow[name].numpy())
    print("Background loss", trainer.step(x, np.zeros_like(y), 1))


if __name__ == "__main__":
    main()
