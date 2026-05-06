# AI Chip Defect Detector

A deep learning computer vision system for classifying defect patterns in semiconductor wafer maps, built as a portfolio project using PyTorch transfer learning.

---

## Overview

Semiconductor fabs generate thousands of wafer maps per day. Each map encodes which dies passed or failed electrical tests. Automatically classifying the *spatial pattern* of failures (e.g. edge-ring, scratch, center cluster) lets process engineers pinpoint root causes quickly.

This project fine-tunes a **ResNet-18** backbone on WM-811K-style wafer map data to classify 9 defect categories, and wraps the model in a **Gradio** web app for interactive inference.

---

## Results

| Metric | Value |
|---|---|
| **Best test accuracy** | **99.63%** |
| Best epoch | 9 / 10 |
| Training samples | ~2,160 |
| Test samples | ~540 |
| Training time (CPU) | ~10 min |

The model achieves near-perfect separation across all 9 classes on the held-out test set.

### Training curves

![Training curves](results/training_curves.png)

### Confusion matrix

![Confusion matrix](results/confusion_matrix.png)

---

## Defect Classes

| Class | Pattern description |
|---|---|
| `none` | Clean wafer — all dies pass |
| `Center` | Defect cluster at the wafer centre |
| `Donut` | Ring-shaped band of failures at mid-radius |
| `Edge-Loc` | Localised arc of defects along one section of the edge |
| `Edge-Ring` | Full ring of failures around the outer edge |
| `Loc` | Small localised blob of defects inside the wafer |
| `Near-full` | Near-complete wafer failure — almost all dies defective |
| `Random` | Randomly scattered failures across the surface |
| `Scratch` | Linear scratch crossing the wafer |

---

## Project Structure

```
chip-defect-detector/
├── app/
│   ├── app.py               # Gradio web interface
│   ├── generate_examples.py # Script to create example PNG images
│   └── examples/            # Pre-rendered PNGs for each defect class
├── model/
│   └── train.py             # Training script (ResNet-18 fine-tuning)
├── results/
│   ├── training_curves.png  # Loss & accuracy per epoch
│   ├── confusion_matrix.png # Per-class confusion matrix
│   ├── class_distribution.png
│   └── sample_images.png
├── requirements.txt
├── .gitignore
└── README.md
```

> **Note:** `data/` (raw wafer maps) and `model/best_resnet18.pth` (trained weights) are excluded from version control via `.gitignore` due to size. See the setup instructions below to reproduce them.

---

## Tech Stack

| Library | Role |
|---|---|
| **PyTorch** | Model definition, training loop, inference |
| **torchvision** | Pretrained ResNet-18, image transforms |
| **scikit-learn** | Confusion matrix, classification report, stratified split |
| **Gradio** | Interactive web UI for real-time prediction |
| **matplotlib / seaborn** | Training curves and visualisation |
| **numpy / pandas** | Data loading and manipulation |
| **Kaggle API** | Dataset download |

---

## Model Architecture

```
ResNet-18 (ImageNet pretrained)
  └── Backbone layers 1–3: frozen
  └── Layer 4 (last residual block): fine-tuned
  └── FC head replaced with:
        Dropout(0.3) → Linear(512→256) → ReLU → Dropout(0.2) → Linear(256→9)
```

**Training configuration:**

| Hyperparameter | Value |
|---|---|
| Input size | 64 × 64 (upsampled from 26 × 26) |
| Batch size | 32 |
| Epochs | 10 |
| Optimiser | AdamW (lr=1e-3, weight_decay=1e-4) |
| Scheduler | Cosine annealing |
| Augmentation | RandomHorizontalFlip, RandomVerticalFlip, RandomRotation(15°) |

Wafer map pixel values (0=no-die, 1=good, 2=defective) are remapped to `{0→0.0, 0.5, 1.0}` and replicated across 3 channels to match ImageNet input expectations.

---

## Quickstart

### 1. Clone and install dependencies

```bash
git clone https://github.com/<your-username>/chip-defect-detector.git
cd chip-defect-detector
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download the dataset

Create a Kaggle API token at `https://www.kaggle.com/settings` and save it to `~/.kaggle/kaggle.json`. Then:

```bash
kaggle datasets download -d qingyi/wm811k-wafer-map -p data/
unzip data/wm811k-wafer-map.zip -d data/
```

After downloading, run the data preparation step to generate `data/wafer_maps/metadata.pkl` and per-class `.npy` files (refer to `model/train.py` for expected format).

### 3. Train the model

```bash
python model/train.py
```

Training prints a per-epoch table and saves:
- `model/best_resnet18.pth` — best checkpoint by validation accuracy
- `results/training_curves.png`
- `results/confusion_matrix.png`

### 4. Launch the web app

```bash
python app/app.py
```

Open `http://localhost:7860` in your browser. Upload any wafer map image (or click one of the 9 provided examples) and the model will return a defect classification with per-class confidence scores.

---

## License

MIT
