<div align="center">

# [AAAI 2027] ReBind: Evidence-Guided Query-Class Rebinding for Surgical Instrument Segmentation

<p>
  <img src="https://img.shields.io/badge/AAAI-2027-7253a2" alt="AAAI 2027">
  <a href="#1-endovis-checkpoints"><img src="https://img.shields.io/badge/Google%20Drive-Checkpoints-4285F4" alt="Download checkpoints"></a>
  <img src="https://img.shields.io/badge/Python-3.12-blue" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.12-ee4c2c" alt="PyTorch 2.12">
  <a href="rebind_jittor/"><img src="https://img.shields.io/badge/Jittor-2.0-1676CF" alt="Jittor 2.0"></a>
</p>

**Yuyan Zhang**<sup>1</sup>,
**Lei Zhang**<sup>1</sup>,
**Linfeng Li**<sup>1</sup>,
**Guohao Zhang**<sup>1</sup>,
**Maozhe Li**<sup>1</sup>,
**Zizhou Wang**<sup>2</sup>,
**Yan Wang**<sup>1</sup>

<sup>1</sup> Sichuan University &nbsp;&nbsp; <sup>2</sup> A*STAR

</div>

<p align="center">
  <img src="assets/teaser.png" width="95%" alt="ReBind corrects the instrument class assigned to a mask proposal">
</p>

---

## 📢 News & Updates

- ReBind now supports [Jittor (计图)](rebind_jittor/).
- **AAAI 2027** · ReBind was accepted at AAAI 2027. [Download EndoVis2017 and EndoVis2018 checkpoints](#1-endovis-checkpoints).

---

## ✨ Overview

A surgical segmentation model can outline an instrument accurately and still predict the wrong tool type. **ReBind** uses features from frozen DINOv3 to revisit the foreground logits of existing Mask2Former queries. It reuses the mask proposals from the base segmenter.

- **Mask-Conditioned Evidence Adapter (MEA)** pools multi-layer DINOv3 features inside each query mask to estimate which instrument class the region supports.
- **Scene–Query Alignment (SQA)** uses scene-level evidence and decoder-query features to assign class evidence to individual queries.
- **Attribution-Guided Complementarity (AGC)** trains the two correction branches jointly and updates the weaker branch when their combined corrections hurt the matched prediction.

<p align="center">
  <img src="assets/architecture.png" width="95%" alt="ReBind architecture with local mask evidence, scene–query alignment, and residual logit correction">
</p>

### 📊 Main Results

| Benchmark | Protocol | Challenge IoU ↑ | IoU ↑ | mcIoU ↑ |
|---|---|---:|---:|---:|
| EndoVis2017 | Four-fold cross-validation | 75.2 | 70.8 | 63.8 |
| EndoVis2018 | Official 11/4 sequence split | 84.3 | 83.3 | 59.6 |

---

## 🛠️ Installation

From the repository root, create an environment with Python 3.12. The EndoVis2018 checkpoint was verified with PyTorch 2.12.1, torchvision 0.27.1, and CUDA 13.0 on an RTX 4090. Training requires a CUDA GPU. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r rebind_pytorch/requirements.txt
```

---

## 📦 Pretrained Weights

### 1. EndoVis Checkpoints

| Dataset | Base model | Frozen encoder | mcIoU | Download |
|---|---|---|---:|---|
| EndoVis2017 | Mask2Former Swin-S | DINOv3 ViT-S/16 | **63.84** | [Google Drive · 4 folds](https://drive.google.com/file/d/1C50D0CYNt3tXtZkRaAHCXwOQmA8yknOe/view?usp=drive_link) |
| EndoVis2018 | Mask2Former Swin-S | DINOv3 ViT-S/16 | **59.63** | [Google Drive](https://drive.google.com/file/d/10r9u4058gXjpMfS5ad4Y_WWjVeRwNXMy/view?usp=sharing) |

```bash
mkdir -p checkpoints
python -m pip install gdown

gdown 'https://drive.google.com/uc?id=1C50D0CYNt3tXtZkRaAHCXwOQmA8yknOe' \
  -O checkpoints/rebind-endovis2017.zip
unzip checkpoints/rebind-endovis2017.zip -d checkpoints/

gdown 'https://drive.google.com/uc?id=10r9u4058gXjpMfS5ad4Y_WWjVeRwNXMy' \
  -O checkpoints/rebind-endovis2018.pt
```

<details>
<summary>SHA-256 checksums</summary>

```text
751b4b664e4bf970a21dab12d8e0813f690eeb3de189b9bf8cd78e53b0c90462  rebind-endovis2017.zip
4acb5fdd512e6f045c32c2631a776d1fe3059b9c52b19a4887e0fe62caba5fcf  rebind-endovis2018.pt
```

</details>

### 2. Initialization for Training

Download the ADE20K-pretrained segmenter and the frozen encoder. Each model directory contains a `config.json` and `model.safetensors`. [Mask2Former Swin-S](https://huggingface.co/facebook/mask2former-swin-small-ade-semantic) · [DINOv3 ViT-S/16](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m)

```bash
hf download facebook/mask2former-swin-small-ade-semantic --local-dir models/mask2former
hf download facebook/dinov3-vits16-pretrain-lvd1689m --local-dir models/dinov3
```

---

## 📁 Dataset Preparation

Download the datasets from Grand Challenge and organize the RGB frames and instrument-type masks by sequence. [EndoVis2017](https://endovissub2017-roboticinstrumentsegmentation.grand-challenge.org/Data/) · [EndoVis2018](https://endovissub2018-roboticscenesegmentation.grand-challenge.org/Data/)

### Directory Layout

```text
rebind/
├── checkpoints/
│   ├── rebind-endovis2017/
│   │   ├── fold0/best.pt
│   │   ├── ...
│   │   └── fold3/best.pt
│   └── rebind-endovis2018.pt
├── models/
│   ├── mask2former/
│   └── dinov3/
└── data/
    ├── endovis2017/
    │   ├── instrument_dataset_1/
    │   │   ├── images/frame000.jpg
    │   │   └── TypeSegmentation/frame000.png
    │   ├── ...
    │   └── instrument_dataset_8/
    └── endovis2018/
        ├── instrument_dataset_1/
        │   ├── images/frame000.jpg
        │   └── TypeSegmentation/frame000.png
        ├── ...
        └── instrument_dataset_15/
            ├── images/frame148.jpg
            └── TypeSegmentation/frame148.png
```

Use the same frame stem for each RGB image and its mask. Mask values `0–7` encode background and the seven instrument classes.

- **EndoVis2017** uses eight sequences of 225 frames. The held-out pairs are (1, 3), (2, 5), (4, 8) and (6, 7). To convert the original left frames and instrument masks, run `python rebind_pytorch/prepare_endovis2017.py --input path/to/training` from the repository root. The input directory should contain `instrument_dataset_1` through `instrument_dataset_8`.
- **EndoVis2018** uses 1,639 training and 596 validation frames. Map original sequence IDs `1, 3, 4, 6, 7, 10, 11, 12, 13, 14, 16` to folders 1–11 and `2, 5, 9, 15` to folders 12–15, in that order. Save RGB frames as JPEG with Pillow (`quality=100, subsampling=2`) and keep the masks as PNG.

---

## 🚀 Inference

Pass a single image or a folder of `.jpg`, `.jpeg`, or `.png` frames. The script writes `<frame>_labels.png` at the original frame size.

```bash
python rebind_pytorch/inference.py \
  --input frames/ \
  --output-dir predictions/ \
  --checkpoint checkpoints/rebind-endovis2018.pt
```

The script uses CUDA when available. Set `--device cpu` to run on the CPU. The PNG values are class indices.

| ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| Class | Background | Bipolar forceps | Prograsp forceps | Large needle driver | Monopolar curved scissors | Ultrasound probe | Suction instrument | Clip applier |

### Python API

Run with `PYTHONPATH=rebind_pytorch` from the repository root.

```python
import torch
from rebind import ReBind

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ReBind.from_checkpoint("checkpoints/rebind-endovis2018.pt").to(device).eval()
images = torch.rand(1, 3, 512, 512, device=device)
with torch.inference_mode():
    output = model(images)
    class_logits = output["class_queries_logits"]
    mask_logits = output["masks_queries_logits"]
```

Pass RGB tensors with values in `[0, 1]` to the model. The CLI uses the same model and decodes its query predictions into label maps.

---

## 🏋️ Training

Run from the repository root with the pretrained weights and data above.

```bash
python rebind_pytorch/train.py --dataset endovis2017 \
  --data-root data/endovis2017 --output-dir runs/endovis2017 \
  --mask2former-model models/mask2former --foundation-model models/dinov3

python rebind_pytorch/train.py --dataset endovis2018 \
  --data-root data/endovis2018 --output-dir runs/endovis2018 \
  --mask2former-model models/mask2former --foundation-model models/dinov3
```

We use AdamW with batch size 8. [Training configs](rebind_pytorch/configs/)

- **EndoVis2017** trains each fold for 30 epochs and saves the EMA checkpoint with the highest held-out frame-averaged mcIoU. Use `--fold 0` to train a single fold.
- **EndoVis2018** runs for 13 epochs, matching the release run length. Each epoch evaluates the student and EMA and saves the best model by validation mcIoU.

Add `--resume-run` to continue from `last.pt`. Each run logs the learning rates and validation metrics in `epochNN.json`.

---

## 🧪 Evaluation

```bash
python rebind_pytorch/evaluate.py --dataset endovis2017 \
  --data-root data/endovis2017 --checkpoint checkpoints/rebind-endovis2017

python rebind_pytorch/evaluate.py --dataset endovis2018 \
  --data-root data/endovis2018 --checkpoint checkpoints/rebind-endovis2018.pt
```

For locally trained models, set `--checkpoint` to `runs/endovis2017` or `runs/endovis2018/rebind-endovis2018.pt`. Add `--output metrics.json` to save the scores.

Both evaluations use FP32 at 512 × 512 with fixed foreground and mask NMS thresholds of 0.5. EndoVis2017 pools intersections and unions across all four folds per class before averaging the seven IoUs. EndoVis2018 averages each class over frames with nonempty union, then averages the seven classes.

---

## 📝 Citation

```bibtex
@inproceedings{zhang2027rebind,
  title     = {ReBind: Evidence-Guided Query-Class Rebinding for Surgical Instrument Segmentation},
  author    = {Zhang, Yuyan and Zhang, Lei and Li, Linfeng and Zhang, Guohao and Li, Maozhe and Wang, Zizhou and Wang, Yan},
  booktitle = {AAAI},
  year      = {2027}
}
```

## 🙏 Acknowledgements

ReBind builds on Mask2Former, DINOv3, and the EndoVis benchmarks. [Mask2Former](https://github.com/facebookresearch/Mask2Former) · [DINOv3](https://github.com/facebookresearch/dinov3) · [EndoVis](https://opencas.dkfz.de/endovis/datasetspublications/)

## 📄 License

ReBind source code is released under the [Apache 2.0 License](LICENSE). The Mask2Former matching and loss implementation is adapted from Hugging Face Transformers under the same license.

The checkpoint includes DINOv3 and fine-tuned Mask2Former Swin-S weights. [DINOv3 License](licenses/DINOv3.md) · [Mask2Former model terms](https://github.com/facebookresearch/Mask2Former/blob/main/MODEL_ZOO.md#license)
