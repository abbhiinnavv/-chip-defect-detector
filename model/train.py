"""
ResNet-18 transfer learning for wafer map defect classification.
Usage: python model/train.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score
)

# ── paths ─────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).parent.parent
DATA_DIR  = ROOT / "data" / "wafer_maps"
MODEL_DIR = ROOT / "model"
RESULTS   = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# ── hyper-params ──────────────────────────────────────────────────────────────
BATCH_SIZE  = 32
NUM_EPOCHS  = 10
LR          = 1e-3
WEIGHT_DECAY= 1e-4
IMG_SIZE    = 64          # upsample 26×26 → 64×64 (faster than 224 for demo)
SEED        = 42
NUM_WORKERS = 0           # WSL-safe

CLASSES = [
    "none", "Center", "Donut", "Edge-Loc", "Edge-Ring",
    "Loc", "Near-full", "Random", "Scratch"
]
CLASS2IDX = {c: i for i, c in enumerate(CLASSES)}

torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {device}")

# ── dataset ───────────────────────────────────────────────────────────────────
# Wafer pixel encoding: 0=no-die, 1=good, 2=defect
# Map to floats so ResNet sees meaningful intensities.
PIXEL_MAP = {0: 0.0, 1: 0.5, 2: 1.0}

def wafer_to_tensor(path: str, transform) -> torch.Tensor:
    arr = np.load(path).astype(np.float32)
    # remap 0→0, 1→0.5, 2→1
    mapped = np.vectorize(PIXEL_MAP.get)(arr).astype(np.float32)
    # stack to 3 channels (H,W,3) then to PIL-compatible uint8
    rgb = np.stack([mapped * 255] * 3, axis=-1).astype(np.uint8)
    from PIL import Image
    img = Image.fromarray(rgb)
    return transform(img)


class WaferDataset(Dataset):
    def __init__(self, records: pd.DataFrame, transform):
        self.records   = records.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        row   = self.records.iloc[idx]
        x     = wafer_to_tensor(row["path"], self.transform)
        y     = CLASS2IDX[row["label"]]
        return x, y


# ImageNet stats (used even for grayscale-derived images — standard practice)
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# ── data split ────────────────────────────────────────────────────────────────
df = pd.read_pickle(DATA_DIR / "metadata.pkl")
train_df, test_df = train_test_split(
    df, test_size=0.20, random_state=SEED, stratify=df["label"]
)
print(f"Train : {len(train_df):5d} samples")
print(f"Test  : {len(test_df):5d} samples")
print()

train_ds = WaferDataset(train_df, train_transform)
test_ds  = WaferDataset(test_df,  val_transform)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=False)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=False)

# ── model ─────────────────────────────────────────────────────────────────────
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# Freeze all backbone layers, unfreeze last residual block + fc
for name, param in model.named_parameters():
    param.requires_grad = False
for param in model.layer4.parameters():
    param.requires_grad = True

# Replace the classifier head
in_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(in_features, 256),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(256, len(CLASSES)),
)
model = model.to(device)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"Trainable params : {trainable:,} / {total:,}")
print()

# ── optimizer & scheduler ────────────────────────────────────────────────────
optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LR, weight_decay=WEIGHT_DECAY
)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
criterion = nn.CrossEntropyLoss()

# ── training loop ─────────────────────────────────────────────────────────────
history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
best_val_acc  = 0.0
best_model_path = MODEL_DIR / "best_resnet18.pth"

print("=" * 65)
print(f"{'Epoch':>6}  {'Train Loss':>10}  {'Train Acc':>9}  "
      f"{'Val Loss':>9}  {'Val Acc':>8}  {'LR':>8}  {'Time':>6}")
print("=" * 65)

for epoch in range(1, NUM_EPOCHS + 1):
    t0 = time.time()

    # ── train ──
    model.train()
    running_loss, correct, total_seen = 0.0, 0, 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss   = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * xb.size(0)
        correct      += (logits.argmax(1) == yb).sum().item()
        total_seen   += xb.size(0)

    train_loss = running_loss / total_seen
    train_acc  = correct / total_seen

    # ── validate ──
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits  = model(xb)
            loss    = criterion(logits, yb)
            val_loss    += loss.item() * xb.size(0)
            val_correct += (logits.argmax(1) == yb).sum().item()
            val_total   += xb.size(0)

    val_loss /= val_total
    val_acc   = val_correct / val_total
    elapsed   = time.time() - t0
    cur_lr    = scheduler.get_last_lr()[0]

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    marker = " ★" if val_acc > best_val_acc else ""
    print(f"{epoch:>6}  {train_loss:>10.4f}  {train_acc*100:>8.2f}%  "
          f"{val_loss:>9.4f}  {val_acc*100:>7.2f}%  {cur_lr:>8.6f}  "
          f"{elapsed:>5.1f}s{marker}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            "epoch":      epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_acc":    val_acc,
            "classes":    CLASSES,
        }, best_model_path)

    scheduler.step()

print("=" * 65)
print(f"\nBest val accuracy : {best_val_acc*100:.2f}%")
print(f"Model saved       : {best_model_path}")

# ── training curves ───────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
epochs = range(1, NUM_EPOCHS + 1)

ax1.plot(epochs, [v * 100 for v in history["train_acc"]], "b-o", label="Train")
ax1.plot(epochs, [v * 100 for v in history["val_acc"]],   "r-o", label="Val")
ax1.set_title("Accuracy per Epoch", fontweight="bold")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy (%)")
ax1.legend(); ax1.grid(alpha=0.3)
ax1.set_ylim(0, 105)

ax2.plot(epochs, history["train_loss"], "b-o", label="Train")
ax2.plot(epochs, history["val_loss"],   "r-o", label="Val")
ax2.set_title("Loss per Epoch", fontweight="bold")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Cross-Entropy Loss")
ax2.legend(); ax2.grid(alpha=0.3)

plt.tight_layout()
fig.savefig(RESULTS / "training_curves.png", dpi=150, bbox_inches="tight")
print("Saved: results/training_curves.png")

# ── confusion matrix ──────────────────────────────────────────────────────────
# Load best checkpoint for final eval
ckpt = torch.load(best_model_path, map_location=device)
model.load_state_dict(ckpt["model_state"])
model.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for xb, yb in test_loader:
        xb = xb.to(device)
        preds = model(xb).argmax(1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(yb.numpy())

final_acc = accuracy_score(all_labels, all_preds)
print(f"\nFinal test accuracy (best model): {final_acc*100:.2f}%\n")
print(classification_report(all_labels, all_preds, target_names=CLASSES, digits=3))

cm = confusion_matrix(all_labels, all_preds)
fig2, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=CLASSES, yticklabels=CLASSES,
    linewidths=0.5, linecolor="gray",
    cbar_kws={"label": "Count"},
    ax=ax
)
ax.set_title(f"Confusion Matrix  (Test Acc = {final_acc*100:.2f}%)",
             fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Predicted Label", fontsize=11)
ax.set_ylabel("True Label", fontsize=11)
plt.xticks(rotation=30, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
fig2.savefig(RESULTS / "confusion_matrix.png", dpi=150, bbox_inches="tight")
print("Saved: results/confusion_matrix.png")
