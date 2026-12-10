# BiLoG-Net: A Bi-Context Location-Guided Network for Breast Mass Segmentation and Malignancy Classification in Mammography

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?logo=PyTorch&logoColor=white)](https://pytorch.org/)


This repository contains the official implementation of:

> **“BiLoG-Net: A Bi-Context Location-Guided Network for Breast Mass Segmentation and Malignancy Classification in Mammography”**  
> *Abu Fatema Mohammad Abdun Noor, Md Imam Ahasan, Md Samiul Ahasan, Kah Ong Michael Goh, SM Hasan Mahmud, Raihana Zannat*  
> Accepted in **Computer Modeling in Engineering & Sciences (CMES)**. Preprint: [arXiv:2607.10188](https://arxiv.org/abs/2607.10188).

## 1. Overview
BiLoG-Net is a deep learning framework for **joint breast mass segmentation and malignancy classification** in full-field digital mammography. It introduces:

- **BiLoF-Down/Up blocks**: encoder and decoder stages combining Fire-based feature extraction, GFEM-Lite (global channel attention), LFEM-Lite (local depthwise features), and location-aware spatial gating
- **Segmentation-guided classification**: the predicted segmentation map guides spatial attention in the classification head, enabling mutual reinforcement between tasks
- **Multi-task loss**: combined BCE + Dice segmentation loss jointly optimised with binary cross-entropy classification loss

### Results on CBIS-DDSM

| Metric | Score |
|--------|-------|
| DSC    | 94.20% |
| IoU    | 88.30% |
| Sensitivity | 98.95% |
| Specificity | 94.80% |
| AUC    | 97.90% |
| Classification Accuracy | 95.20% |
| Classification AUC | 97.10% |

### Results on INBreast

| Metric | Score |
|--------|-------|
| DSC    | 93.10% |
| IoU    | 87.20% |
| Sensitivity | 96.05% |
| Specificity | 94.60% |
| AUC    | 96.20% |
| Classification Accuracy | 93.60% |
| Classification AUC | 96.00% |

## Repository Structure

```
BiLoG-Net/
├── src/
│   ├── models/
│   │   ├── bilog_net.py      # Full BiLoG-Net architecture
│   │   ├── blocks.py         # BiLoF-Down, BiLoF-Up, Fire, GFEM-Lite, LFEM-Lite
│   │   └── heads.py          # Segmentation and classification heads
│   ├── data/
│   │   ├── datasets.py       # CBIS-DDSM and INBreast Dataset classes
│   │   ├── dataloaders.py    # DataLoader factory with class-balanced sampling
│   │   ├── preprocessing.py  # DICOM loading, resize, Gaussian blur, normalisation
│   │   └── augmentation.py   # Albumentations training pipeline
│   ├── losses/
│   │   └── multitask_loss.py # BCE + Dice + weighted multi-task loss
│   ├── training/
│   │   └── trainer.py        # AdamW, CosineAnnealingLR, AMP, early stopping
│   ├── evaluation/
│   │   └── metrics.py        # DSC, IoU, Sensitivity, Specificity, AUC, F1
│   └── utils/
│       ├── reproducibility.py
│       └── visualization.py
├── scripts/
│   ├── train.py              # Training entry point
│   ├── evaluate.py           # Test-set evaluation with JSON report
│   ├── infer.py              # Single-image and batch inference
│   ├── prepare_cbis_ddsm.py  # CBIS-DDSM preprocessing
│   └── prepare_inbreast.py   # INBreast preprocessing
├── configs/
│   ├── default.yaml
│   ├── cbis_ddsm.yaml
│   └── inbreast.yaml
├── tests/
│   ├── test_model.py
│   ├── test_losses.py
│   └── test_metrics.py
├── Dockerfile
├── environment.yml
└── requirements.txt
```

## Installation

### Option 1: Conda (recommended)

```bash
conda env create -f environment.yml
conda activate bilog-net
pip install -e .
```

### Option 2: pip

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install -e .
```

### Option 3: Docker

```bash
docker build -t bilog-net .
docker run --gpus all -v $(pwd)/data:/workspace/data bilog-net scripts/train.py --config configs/cbis_ddsm.yaml
```

---

## Data Preparation

### CBIS-DDSM

1. Download from [TCIA](https://www.cancerimagingarchive.net/collection/cbis-ddsm/) (requires NBIA Data Retriever)
2. Convert DICOM → PNG and build splits:

```bash
python scripts/prepare_cbis_ddsm.py \
    --raw_dir data/cbis_ddsm/raw \
    --out_dir data/cbis_ddsm \
    --val_fraction 0.15
```

### INBreast

1. Download from [INESC Porto](https://medicalresearch.inescporto.pt/breastresearch/index.php/Get_INbreast_Database)
2. Convert and annotate:

```bash
python scripts/prepare_inbreast.py \
    --raw_dir data/inbreast/raw \
    --out_dir data/inbreast
```

Expected directory layout after preparation:

```
data/<dataset>/
  images/   *.png   (grayscale, 16-bit)
  masks/    *.png   (binary, 0 or 255)
  labels.csv        (columns: filename, label, split)
```

---

## Training

```bash
# CBIS-DDSM
python scripts/train.py --config configs/cbis_ddsm.yaml

# INBreast
python scripts/train.py --config configs/inbreast.yaml

# Override hyperparameters
python scripts/train.py \
    --config configs/cbis_ddsm.yaml \
    --seed 0
```

TensorBoard logs are written to `logs/`. View with:

```bash
tensorboard --logdir logs/
```

### Key Hyperparameters (from paper)

| Parameter | Value |
|-----------|-------|
| Input resolution | 512 × 512 |
| Encoder channels | [32, 64, 128, 256] |
| Bottleneck channels | 512 |
| Optimizer | AdamW |
| Learning rate | 1e-4 |
| LR schedule | CosineAnnealing (T_max=100, η_min=1e-7) |
| Batch size | 4–8 |
| Epochs | 100 (early stopping, patience=15) |
| Seg loss | α·BCE + (1−α)·Dice, α=0.5 |
| Total loss | λ_seg·L_seg + λ_cls·L_cls, λ_seg=1.0, λ_cls=0.5 |
| AMP | Enabled |

---

## Evaluation

```bash
python scripts/evaluate.py \
    --config configs/cbis_ddsm.yaml \
    --checkpoint checkpoints/cbis_ddsm/epoch_0085_score_94.2000.pt \
    --visualize
```

Outputs `outputs/<dataset>/eval_report.json` with all metrics.

---

## Inference

```bash
# Single image
python scripts/infer.py \
    --checkpoint checkpoints/cbis_ddsm/best.pt \
    --image data/test/sample.png \
    --output outputs/prediction.png

# Batch inference
python scripts/infer.py \
    --checkpoint checkpoints/cbis_ddsm/best.pt \
    --input_dir data/test_images/ \
    --output_dir outputs/predictions/
```

---

## Testing

```bash
pytest tests/ -v --cov=src
```

---

## Architecture Details

### BiLoF-Down Block

```
Input X_l
  → Projection (1×1 conv if channel change)
  → FireBlock: Squeeze (1×1) → [Expand 1×1 ‖ Expand 3×3] → residual
  → GFEM-Lite: GAP → FC(C→C/r) → ReLU → FC(C/r→C) → Sigmoid → ⊙ E
  → LFEM-Lite: DepthwiseConv3×3 → PointwiseConv1×1 → residual
  → Bi-context fusion: g + l → BN → ReLU
  → Location-aware gate: σ(conv(fused)) → ⊙ fused
  → Skip X'_l
  → Stride-2 conv → X_{l+1}
```

### BiLoF-Up Block

```
Decoder D_l + Encoder skip S_l
  → Bilinear upsample D_l → D_up
  → Skip gate: σ(1×1(D_up)) → ⊙ S_l → Ŝ_l
  → Concat [D_up, Ŝ_l]
  → Projection (1×1 conv)
  → φ: FireBlock + GFEM-Lite + LFEM-Lite
```

### Classification Head (segmentation-guided)

```
Bottleneck F ∈ R^{B×C×H'×W'}
Segmentation map M ∈ R^{B×1×H×W}
  → Downsample M to H'×W'
  → Concat [F, M_down]
  → Attention: conv → BN → ReLU → 1×1 → Sigmoid → A
  → F_att = A ⊙ F
  → GAP → Dropout → FC(C→C/2) → ReLU → Dropout → FC(C/2→1) → Sigmoid
```
## Acknowledgements

- CBIS-DDSM: The Cancer Imaging Archive (TCIA)
- INBreast: Breast Research Group, INESC Porto
