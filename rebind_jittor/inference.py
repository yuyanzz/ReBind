"""Predict indexed instrument masks at the input resolution."""

import argparse
from pathlib import Path

import jittor as jt
from PIL import Image

from rebind import ReBind
from rebind.data import image
from rebind.evaluation import decode


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/rebind-endovis2018.pt"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--adapters", type=Path)
    return p


def setup(args):
    jt.flags.use_cuda = int(args.device == "cuda")
    model = ReBind.from_checkpoint(args.checkpoint)
    if args.adapters:
        model.load_adapters(args.adapters)
    return model.eval()


def main():
    p = options()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    paths = sorted(args.input.iterdir()) if args.input.is_dir() else [args.input]
    frames = [x for x in paths if x.is_file() and x.suffix.lower() in (".jpg", ".jpeg", ".png")]
    if not frames or len({x.stem.casefold() for x in frames}) != len(frames):
        p.error("Expected JPG or PNG files with unique stems")
    model = setup(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with jt.no_grad():
        for path in frames:
            rgb, size = image(path)
            labels = decode(model(jt.array(rgb[None])), size)
            Image.fromarray(labels).save(args.output_dir / (path.stem + "_labels.png"))
    print(f"Wrote {len(frames)} label maps to {args.output_dir}")


if __name__ == "__main__":
    main()
