<div align="center">
<h1>ReBind</h1>
<p><strong>Evidence-Guided Query-Class Rebinding for Surgical Instrument Segmentation</strong></p>
<a href="#citation"><img src="https://img.shields.io/badge/AAAI-2027-7253a2" alt="AAAI 2027"></a>
<a href="#pretrained-models"><img src="https://img.shields.io/badge/Google%20Drive-Checkpoints-4285F4" alt="Checkpoints"></a>
<a href="rebind_pytorch/"><img src="https://img.shields.io/badge/PyTorch-2.12-ee4c2c" alt="PyTorch 2.12"></a>
<a href="rebind_jittor/"><img src="https://img.shields.io/badge/Jittor-2.0-1676CF" alt="Jittor 2.0"></a>
<p>
  Yuyan Zhang<sup>1</sup> &nbsp; Lei Zhang<sup>1</sup> &nbsp; Linfeng Li<sup>1</sup> &nbsp; Guohao Zhang<sup>1</sup><br>
  Maozhe Li<sup>1</sup> &nbsp; Zizhou Wang<sup>2</sup> &nbsp; Yan Wang<sup>1</sup>
</p>
<p><strong><sup>1</sup> Sichuan University &nbsp;&nbsp; <sup>2</sup> A*STAR</strong></p>
</div>

## Updates

- We released the [EndoVis2017 and EndoVis2018 checkpoints](#pretrained-models) and [training scripts](#training).
- ReBind now supports [Jittor (计图)](rebind_jittor/).
- ReBind was accepted at AAAI 2027.

## Pretrained models

Both models use Mask2Former Swin-S and a frozen DINOv3 ViT-S/16 at 512 × 512.

| Dataset | Protocol | Challenge IoU ↑ | IoU ↑ | mcIoU ↑ | Checkpoint |
| :--- | :--- | ---: | ---: | ---: | :--- |
| EndoVis2017 | Four-fold cross-validation | 75.2 | 70.8 | **63.84** | [Download (4 folds)](https://drive.google.com/file/d/1C50D0CYNt3tXtZkRaAHCXwOQmA8yknOe/view?usp=drive_link) |
| EndoVis2018 | 11 train / 4 validation sequences | 84.3 | 83.3 | **59.63** | [Download](https://drive.google.com/file/d/10r9u4058gXjpMfS5ad4Y_WWjVeRwNXMy/view?usp=sharing) |

<details>
<summary>Download both checkpoints from the command line</summary>

```bash
mkdir -p checkpoints
python -m pip install gdown

gdown 'https://drive.google.com/uc?id=1C50D0CYNt3tXtZkRaAHCXwOQmA8yknOe' \
  -O checkpoints/rebind-endovis2017.zip
unzip checkpoints/rebind-endovis2017.zip -d checkpoints/

gdown 'https://drive.google.com/uc?id=10r9u4058gXjpMfS5ad4Y_WWjVeRwNXMy' \
  -O checkpoints/rebind-endovis2018.pt
```

</details>

<details>
<summary>SHA-256 checksums</summary>

```text
751b4b664e4bf970a21dab12d8e0813f690eeb3de189b9bf8cd78e53b0c90462  rebind-endovis2017.zip
4acb5fdd512e6f045c32c2631a776d1fe3059b9c52b19a4887e0fe62caba5fcf  rebind-endovis2018.pt
```

</details>

## Quick Start

Clone the repository and install the PyTorch dependencies with Python 3.12.

```bash
git clone https://github.com/yuyanzz/ReBind.git
cd ReBind
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r rebind_pytorch/requirements.txt
```

Save the [EndoVis2018 checkpoint](https://drive.google.com/file/d/10r9u4058gXjpMfS5ad4Y_WWjVeRwNXMy/view?usp=sharing) as `checkpoints/rebind-endovis2018.pt`. Run inference on an image or a folder of frames.

```bash
python rebind_pytorch/inference.py \
  --input frames/ \
  --output-dir predictions/ \
  --checkpoint checkpoints/rebind-endovis2018.pt
```

The script writes one label map per frame at the original resolution. It uses CUDA when available. Pass `--device cpu` to run on the CPU.

<details>
<summary>Python API</summary>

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

</details>

## Datasets

Download the datasets from Grand Challenge and organize the RGB frames and instrument-type masks by sequence. [EndoVis2017](https://endovissub2017-roboticinstrumentsegmentation.grand-challenge.org/Data/) · [EndoVis2018](https://endovissub2018-roboticscenesegmentation.grand-challenge.org/Data/)

The table maps each **class ID** to its **surgical instrument category**. ID 0 denotes background in both datasets.

| Dataset | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EndoVis2018** | Bipolar<br>Forceps | Prograsp<br>Forceps | Large<br>Needle<br>Driver | Monopolar<br>Curved<br>Scissors | Ultrasound<br>Probe | Suction<br>Instrument | Clip<br>Applier |
| **EndoVis2017** | Bipolar<br>Forceps | Prograsp<br>Forceps | Large<br>Needle<br>Driver | Vessel<br>Sealer | Grasping<br>Retractor | Monopolar<br>Curved<br>Scissors | Others |

### Directory layout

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

Use the same frame stem for each RGB image and its mask.

### EndoVis2017

Convert the eight sequences under `path/to/training/instrument_dataset_{1..8}` from the original left frames and instrument masks.

```bash
python rebind_pytorch/prepare_endovis2017.py --input path/to/training
```

Each sequence contains 225 frames. The four folds hold out (1, 3), (2, 5), (4, 8) and (6, 7), respectively.

### EndoVis2018

Map the original sequence IDs to the folders below in the listed order. Save RGB frames as JPEG with Pillow (`quality=100, subsampling=2`) and masks as PNG.

| Split | Original sequence IDs | Folders | Frames |
| :--- | :--- | :--- | ---: |
| Training | 1, 3, 4, 6, 7, 10, 11, 12, 13, 14, 16 | 1–11 | 1,639 |
| Validation | 2, 5, 9, 15 | 12–15 | 596 |

## Evaluation

```bash
python rebind_pytorch/evaluate.py --dataset endovis2017 \
  --data-root data/endovis2017 --checkpoint checkpoints/rebind-endovis2017

python rebind_pytorch/evaluate.py --dataset endovis2018 \
  --data-root data/endovis2018 --checkpoint checkpoints/rebind-endovis2018.pt
```

For locally trained models, set `--checkpoint` to `runs/endovis2017` or `runs/endovis2018/rebind-endovis2018.pt`. Add `--output metrics.json` to save the scores.

Both evaluations use FP32 at 512 × 512 and fix the foreground score and mask NMS thresholds at 0.5.

- **EndoVis2017** pools intersections and unions across all four folds for each class, then averages the seven IoUs.
- **EndoVis2018** averages each class’s IoU over frames with nonempty union, then averages the seven classes.

## Training

Download the ADE20K-pretrained segmenter and the frozen encoder. Each model directory contains a `config.json` and `model.safetensors`. [Mask2Former Swin-S](https://huggingface.co/facebook/mask2former-swin-small-ade-semantic) · [DINOv3 ViT-S/16](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m)

```bash
hf download facebook/mask2former-swin-small-ade-semantic --local-dir models/mask2former
hf download facebook/dinov3-vits16-pretrain-lvd1689m --local-dir models/dinov3
```

Train on a CUDA GPU using the [default configurations](rebind_pytorch/configs/) (AdamW, batch size 8, 30 epochs).

```bash
python rebind_pytorch/train.py --dataset endovis2017 \
  --data-root data/endovis2017 --output-dir runs/endovis2017 \
  --mask2former-model models/mask2former --foundation-model models/dinov3

python rebind_pytorch/train.py --dataset endovis2018 \
  --data-root data/endovis2018 --output-dir runs/endovis2018 \
  --mask2former-model models/mask2former --foundation-model models/dinov3
```

Use `--fold 0` to train a single EndoVis2017 fold. Add `--resume-run` to continue from `last.pt`. Each run logs learning rates and validation metrics in `epochNN.json`.

## Citation

```bibtex
@inproceedings{zhang2027rebind,
  title     = {ReBind: Evidence-Guided Query-Class Rebinding for Surgical Instrument Segmentation},
  author    = {Zhang, Yuyan and Zhang, Lei and Li, Linfeng and Zhang, Guohao and Li, Maozhe and Wang, Zizhou and Wang, Yan},
  booktitle = {AAAI},
  year      = {2027}
}
```

## Acknowledgements

ReBind builds on Mask2Former, DINOv3, and the EndoVis benchmarks. [Mask2Former](https://github.com/facebookresearch/Mask2Former) · [DINOv3](https://github.com/facebookresearch/dinov3) · [EndoVis](https://opencas.dkfz.de/endovis/datasetspublications/)

## License

ReBind source code is released under the [Apache 2.0 License](LICENSE). The Mask2Former matching and loss implementation is adapted from Hugging Face Transformers under the same license.

The checkpoint includes DINOv3 and fine-tuned Mask2Former Swin-S weights. [DINOv3 License](licenses/DINOv3.md) · [Mask2Former model terms](https://github.com/facebookresearch/Mask2Former/blob/main/MODEL_ZOO.md#license)
