"""Fine-tune MEA and SQA on fixed proposals with an EMA attribution teacher."""

import math
from pathlib import Path

import jittor as jt
import numpy as np
from jittor import nn

from inference import options, setup
from rebind.data import image, pairs, target
from rebind.fusion import fuse
from rebind.layers import Weights
from rebind.losses import adapter_loss, match


class Trainer:
    def __init__(self, model, lr, seed):
        self.model = model.train()
        self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.params = model.adapters()
        self.counts = model.model.criterion.class_counts.numpy()
        self.opt = nn.AdamW(list(self.params.values()), lr=lr, weight_decay=0.05)
        self.ema = Weights(
            {k: v.clone().stop_grad() for k, v in model.model.fusion.state_dict().items()}
        )
        self.shadow = self.ema.state_dict()

    def step(self, x, y, epoch):
        encoded = self.model.encode(jt.array(x[None]))
        base, masks, _, _ = encoded
        rows, labels = match(base, masks, y, self.rng)
        teacher = None
        if epoch > 8 and len(rows):
            with jt.no_grad():
                teacher = fuse(self.ema, *encoded)
        out = fuse(self.model.model.fusion, *encoded, training=True)
        loss = adapter_loss(out, rows, labels, self.counts, self.rng, epoch, teacher)
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite loss at step {self.step_count}")
        self.opt.step(loss)
        decay = min(0.9995, (self.step_count + 1) / (self.step_count + 10))
        with jt.no_grad():
            for k, param in self.params.items():
                self.shadow[k].assign(self.shadow[k] * decay + param * (1 - decay))
        self.step_count += 1
        jt.sync_all()
        return value

    def save(self, path):
        np.savez(path, **{k: self.shadow[k].numpy() for k in self.params})


def main():
    p = options()
    p.description = __doc__
    p.add_argument("--data-root", type=Path, default=Path("data/endovis2018"))
    p.add_argument("--output-dir", type=Path, default=Path("runs"))
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    if args.epochs < 1 or args.lr <= 0:
        p.error("epochs and lr must be positive")
    frames = pairs(args.data_root, train=True)
    jt.set_global_seed(args.seed)
    trainer = Trainer(setup(args), args.lr, args.seed)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    for epoch in range(1, args.epochs + 1):
        trainer.rng.shuffle(frames)
        for step, (rgb, label) in enumerate(frames, 1):
            x, _ = image(rgb)
            y = target(label)
            if trainer.rng.random() < 0.5:
                x, y = x[:, :, ::-1].copy(), y[:, ::-1].copy()
            loss = trainer.step(x, y, epoch)
            if step == 1 or step % 20 == 0:
                print(f"epoch {epoch}, frame {step}/{len(frames)}, loss {loss:.5f}", flush=True)
        trainer.save(args.output_dir / f"adapters-{epoch:02}.npz")


if __name__ == "__main__":
    main()
