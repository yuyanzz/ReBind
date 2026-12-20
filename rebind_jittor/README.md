# ReBind for Jittor (计图)

Run all commands from the repository root on Linux with Python 3.12 and CUDA.

## Reproduce the EndoVis2018 result

Save the [checkpoint](https://drive.google.com/file/d/10r9u4058gXjpMfS5ad4Y_WWjVeRwNXMy/view?usp=sharing) as `checkpoints/rebind-endovis2018.pt` and follow the [dataset layout](../README.md#directory-layout) under `data/endovis2018/`.

```bash
python3.12 -m venv .venv-jittor
source .venv-jittor/bin/activate
python -m pip install -r rebind_jittor/requirements.txt
python rebind_jittor/evaluate.py --device cuda
```

Expected `mc_iou` on sequences 12–15 (596 frames) is `0.5963`.

## Train the adapters

Fine-tune MEA and SQA on sequences 1–11 from the released checkpoint. Mask2Former and DINOv3 stay frozen.

```bash
python rebind_jittor/train.py --device cuda --epochs 15 --output-dir runs/jittor
python rebind_jittor/evaluate.py --device cuda --adapters runs/jittor/adapters-15.npz
```
