<div align="center">

# [AAAI 2027] ReBind: Evidence-Guided Query-Class Rebinding for Surgical Instrument Segmentation

<p>
  <img src="https://img.shields.io/badge/AAAI-2027-7253a2" alt="AAAI 2027">
  <a href="https://drive.google.com/file/d/10r9u4058gXjpMfS5ad4Y_WWjVeRwNXMy/view?usp=sharing"><img src="https://img.shields.io/badge/Google%20Drive-Checkpoint-4285F4" alt="Download checkpoint"></a>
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
- **AAAI 2027** · ReBind was accepted at AAAI 2027. The EndoVis2018 checkpoint is available for inference and evaluation. [Download weights](https://drive.google.com/file/d/10r9u4058gXjpMfS5ad4Y_WWjVeRwNXMy/view?usp=sharing)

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
| EndoVis2017 | Four-fold cross-validation | 72.9 ± 0.4 | 71.5 ± 0.5 | 64.2 ± 0.7 |
| EndoVis2018 | Official 11/4 sequence split | 83.0 ± 0.3 | 84.3 ± 0.2 | 59.6 ± 0.5 |

---

## 🛠️ Installation

From the repository root, create an environment with Python 3.12. The checkpoint was verified with PyTorch 2.12.1, torchvision 0.27.1, and CUDA 13.0 on an RTX 4090. Training requires a CUDA GPU. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

---

## 📦 Pretrained Weights

### 1. EndoVis2018 Checkpoint

| Base model | Frozen encoder | Input | mcIoU | Download |
|---|---|---:|---:|---|
| Mask2Former Swin-S | DINOv3 ViT-S/16 | 512 × 512 | **59.63** | [Google Drive](https://drive.google.com/file/d/10r9u4058gXjpMfS5ad4Y_WWjVeRwNXMy/view?usp=sharing) |

Save the file as `checkpoints/rebind-endovis2018.pt`.

```bash
mkdir -p checkpoints
python -m pip install gdown
gdown 'https://drive.google.com/uc?id=10r9u4058gXjpMfS5ad4Y_WWjVeRwNXMy' \
  -O checkpoints/rebind-endovis2018.pt
shasum -a 256 checkpoints/rebind-endovis2018.pt
```

Expected SHA‑256

```text
4acb5fdd512e6f045c32c2631a776d1fe3059b9c52b19a4887e0fe62caba5fcf
```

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

- **EndoVis2017** uses sequences 1–8 for four-fold cross-validation.
- **EndoVis2018** preserves the official split. In the layout above, place the 11 training sequences (1,639 frames) in directories 1–11 and the four validation sequences (596 frames) in directories 12–15.

---

## 🚀 Inference

Pass a single image or a folder of `.jpg`, `.jpeg`, or `.png` frames. The script writes `<frame>_labels.png` at the original frame size.

```bash
python inference.py \
  --input frames/ \
  --output-dir predictions/ \
  --checkpoint checkpoints/rebind-endovis2018.pt
```

The script uses CUDA when available. Set `--device cpu` to run on the CPU. The PNG values are class indices.

| ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| Class | Background | Bipolar forceps | Prograsp forceps | Large needle driver | Monopolar curved scissors | Ultrasound probe | Suction instrument | Clip applier |

### Python API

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

## 🧪 Evaluation

Run this snippet from the repository root with EndoVis2018 organized under `data/endovis2018/`. The evaluator runs on all 596 validation frames in FP32 at 512 × 512, using a shared foreground score threshold of 0.5 and class-agnostic mask NMS at IoU 0.5. It reports global IoU, image mIoU, Challenge IoU, mcIoU, and the per-class values.

```bash
python - <<'PY'
import json

import torch
from rebind import ReBind
from rebind.runtime import make_loaders, seed_everything
from train import validate

seed_everything(2026)
device = torch.device("cuda")
model = ReBind.from_checkpoint("checkpoints/rebind-endovis2018.pt").to(device)
_, loader, _, _ = make_loaders(
    data_root="data/endovis2018", image_size=(512, 512), batch_size=1,
    val_batch_size=1, num_workers=4, seed=2026, train=False,
)
print(json.dumps(validate(model, loader, device), indent=2))
PY
```

---

## 🏋️ Training

Start from the ADE20K segmenter and frozen DINOv3 encoder. Set `--data-root` to your organized EndoVis2018 directory.

```bash
python train.py \
  --data-root data/endovis2018 \
  --mask2former-model models/mask2former --foundation-model models/dinov3 \
  --output-dir runs/endovis2018
```

| Argument | Purpose |
|---|---|
| `--config` | Training configuration. Defaults to `configs/endovis2018.json`. |
| `--batch-size` | Defaults to 8. A batch of 4 uses two gradient accumulation steps. |
| `--output-dir` | Stores the best `rebind-endovis2018.pt` and the latest `last.pt`. |
| `--resume-run` | Continue from `last.pt` with the same prepared data, initialization paths, and settings. |

The default run uses AdamW and a 60-epoch cosine schedule.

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
