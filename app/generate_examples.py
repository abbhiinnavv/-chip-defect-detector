"""
Export one sample wafer map per class as PNG for use as Gradio examples.
Encoding matches training: 0→black, 1→gray, 2→white (grayscale stacked to RGB).
"""
import numpy as np
from pathlib import Path
from PIL import Image

DATA_DIR = Path(__file__).parent.parent / "data" / "wafer_maps"
OUT_DIR  = Path(__file__).parent / "examples"
OUT_DIR.mkdir(exist_ok=True)

CLASSES = [
    "none", "Center", "Donut", "Edge-Loc", "Edge-Ring",
    "Loc", "Near-full", "Random", "Scratch"
]
PIXEL_MAP = np.array([0, 127, 255], dtype=np.uint8)  # 0→0, 1→127, 2→255

for cls in CLASSES:
    npy_path = next((DATA_DIR / cls).glob("*.npy"))
    arr = np.load(npy_path).astype(np.uint8)
    gray = PIXEL_MAP[arr]                         # map 0/1/2 → pixel value
    rgb  = np.stack([gray] * 3, axis=-1)          # H×W×3
    img  = Image.fromarray(rgb).resize((256, 256), Image.NEAREST)
    out  = OUT_DIR / f"{cls}.png"
    img.save(out)
    print(f"  {cls:12s} → {out.name}")

print(f"\n{len(CLASSES)} example images saved to {OUT_DIR}")
