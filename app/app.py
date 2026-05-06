"""
Wafer Defect Detector — Gradio Web App
Run: python app/app.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torchvision import models, transforms
import gradio as gr

# ── paths ─────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent
MODEL_PATH = ROOT / "model" / "best_resnet18.pth"
EXAMPLES   = Path(__file__).parent / "examples"

# ── model setup ───────────────────────────────────────────────────────────────
CLASSES = [
    "none", "Center", "Donut", "Edge-Loc", "Edge-Ring",
    "Loc", "Near-full", "Random", "Scratch"
]
IMG_SIZE = 64
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

CLASS_DESCRIPTIONS = {
    "none":      "No defect detected. Wafer appears clean.",
    "Center":    "Defects clustered at the wafer center.",
    "Donut":     "Ring-shaped defect band at mid-radius.",
    "Edge-Loc":  "Localised defects along one section of the edge.",
    "Edge-Ring": "Defects forming a full ring at the wafer edge.",
    "Loc":       "Small localised defect cluster inside the wafer.",
    "Near-full": "Near-complete wafer failure — almost all dies defective.",
    "Random":    "Randomly scattered defects across the wafer.",
    "Scratch":   "Linear scratch defect crossing the wafer surface.",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model():
    m = models.resnet18(weights=None)
    in_features = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, len(CLASSES)),
    )
    return m


model = build_model()
ckpt  = torch.load(MODEL_PATH, map_location=device, weights_only=False)
model.load_state_dict(ckpt["model_state"])
model.eval().to(device)

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# ── inference ─────────────────────────────────────────────────────────────────

def predict(image: Image.Image):
    if image is None:
        return {}, "Please upload a wafer map image.", ""

    # ensure RGB
    img = image.convert("RGB")
    x   = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    top_idx   = int(probs.argmax())
    top_class = CLASSES[top_idx]
    top_conf  = float(probs[top_idx]) * 100

    confidence_dict = {cls: float(p) for cls, p in zip(CLASSES, probs)}

    verdict = "✅ PASS — No Defect" if top_class == "none" else f"❌ FAIL — {top_class} Defect"
    description = CLASS_DESCRIPTIONS[top_class]
    detail = f"**{verdict}**\n\n**Confidence:** {top_conf:.1f}%\n\n**Description:** {description}"

    return confidence_dict, detail


# ── build example list ────────────────────────────────────────────────────────
example_files = []
if EXAMPLES.exists():
    for cls in CLASSES:
        p = EXAMPLES / f"{cls}.png"
        if p.exists():
            example_files.append([str(p)])

# ── UI ────────────────────────────────────────────────────────────────────────
css = """
#header { text-align: center; margin-bottom: 8px; }
#header h1 { font-size: 2rem; font-weight: 700; color: #1a1a2e; }
#header p  { color: #555; font-size: 0.95rem; margin-top: 4px; }
.verdict-box { font-size: 1.05rem; line-height: 1.7; }
footer { display: none !important; }
"""

with gr.Blocks(css=css, title="Wafer Defect Detector") as demo:

    gr.HTML("""
    <div id="header">
      <h1>🔬 AI Wafer Defect Detector</h1>
      <p>Upload a wafer map image to classify the defect type using ResNet-18 transfer learning.</p>
    </div>
    """)

    with gr.Row():
        # ── left column ──
        with gr.Column(scale=1):
            image_input = gr.Image(
                type="pil",
                label="Upload Wafer Map",
                height=300,
            )
            run_btn = gr.Button("Analyse Wafer", variant="primary", size="lg")

            gr.Markdown("**Try an example:**")
            gr.Examples(
                examples=example_files,
                inputs=image_input,
                label="",
                examples_per_page=9,
            )

        # ── right column ──
        with gr.Column(scale=1):
            verdict_box = gr.Markdown(
                value="*Upload a wafer map and click Analyse.*",
                label="Diagnosis",
                elem_classes=["verdict-box"],
            )
            confidence_output = gr.Label(
                num_top_classes=9,
                label="Confidence per Defect Class",
            )

    with gr.Accordion("ℹ️ About this model", open=False):
        gr.Markdown(f"""
**Architecture:** ResNet-18 with custom classification head (fine-tuned, ImageNet pretrained)

**Dataset:** Synthetic WM-811K-style wafer maps — 2,700 samples across 9 defect classes

**Training:** 10 epochs · AdamW · Cosine LR scheduler · 80/20 train-test split

**Best test accuracy:** {ckpt['val_acc']*100:.2f}%  (achieved epoch {ckpt['epoch']})

**Classes:** {", ".join(CLASSES)}

**Defect guide:**
| Class | Pattern |
|---|---|
| none | Clean wafer, all dies good |
| Center | Defect cluster at center |
| Donut | Ring at mid-radius |
| Edge-Loc | Arc of defects on one edge section |
| Edge-Ring | Full ring at outer edge |
| Loc | Small blob anywhere inside |
| Near-full | Almost entirely defective |
| Random | Scattered defects |
| Scratch | Linear scratch across wafer |
        """)

    run_btn.click(
        fn=predict,
        inputs=image_input,
        outputs=[confidence_output, verdict_box],
    )
    image_input.change(
        fn=predict,
        inputs=image_input,
        outputs=[confidence_output, verdict_box],
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True,
        inbrowser=False,
    )
