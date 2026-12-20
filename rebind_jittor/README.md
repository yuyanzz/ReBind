# ReBind for Jittor (计图)

The Swin-S backbone, Mask2Former decoder, DINOv3 encoder and ReBind adapters run in Jittor. The model loads the [released PyTorch checkpoint](../README.md#1-endovis2018-checkpoint) directly. Inference and adapter fine-tuning require only Jittor and its dependencies.

Run the commands below from the repository root. Both implementations share `checkpoints/` and `data/`.

## Installation

The Jittor implementation supports Linux only. Install a C++ compiler, OpenMP and the Python development headers, then create a separate Python 3.12 environment. Jittor compiles kernels on the first run.

```bash
python3.12 -m venv .venv-jittor
source .venv-jittor/bin/activate
python -m pip install -r rebind_jittor/requirements.txt
```

## Inference

Save the [weights](https://drive.google.com/file/d/10r9u4058gXjpMfS5ad4Y_WWjVeRwNXMy/view?usp=sharing) as `checkpoints/rebind-endovis2018.pt`. Pass an image or a folder of frames. Each output is an indexed PNG at the original resolution.

```bash
python rebind_jittor/inference.py --input frames/ --output-dir predictions/jittor/
```

CPU is the default. Add `--device cuda` to inference, evaluation or training commands on a CUDA-enabled Jittor installation.

## EndoVis2018 evaluation

Follow the [shared dataset layout](../README.md#directory-layout). Sequences 12–15 contain 596 validation frames. Both implementations use 512 × 512 images, a shared foreground threshold of 0.5 and class-agnostic mask NMS at IoU 0.5.

```bash
python rebind_jittor/evaluate.py --data-root data/endovis2018
```

The evaluator returns fractions. The table reports percentages measured on RTX 5090 GPUs with FP32, batch size 1 and TF32 disabled. The output masks differed at one of 156,237,824 pixels.

| Implementation | mcIoU | Image mIoU | Challenge IoU | Global IoU |
|---|---:|---:|---:|---:|
| Jittor 2.0.0 | 59.63 | 81.09 | 84.35 | 83.34 |
| PyTorch 2.7.1 | 59.63 | 81.09 | 84.35 | 83.34 |

## Adapter fine-tuning

Fine-tuning updates the 1,619,512 MEA and SQA parameters on sequences 1–11. The segmenter and DINOv3 stay frozen. Each epoch saves the EMA adapters. For full joint training, use the [PyTorch implementation](../rebind_pytorch/).

```bash
python rebind_jittor/train.py --data-root data/endovis2018 --epochs 15 --output-dir runs/jittor
python rebind_jittor/evaluate.py --adapters runs/jittor/adapters-15.npz
```

## Verification

The last two checks use the released weights to verify four reference masks and an adapter update with EMA export and reload.

```bash
PYTHONPATH="rebind_jittor${PYTHONPATH:+:$PYTHONPATH}" python -m unittest discover -s rebind_jittor/tests -v
PYTHONPATH="rebind_jittor${PYTHONPATH:+:$PYTHONPATH}" python -m tests.check_release
PYTHONPATH="rebind_jittor${PYTHONPATH:+:$PYTHONPATH}" python -m tests.check_training
```
