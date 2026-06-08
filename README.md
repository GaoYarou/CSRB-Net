# 🧩 CSRB-Net: Structure-Rectified Evidence Reassembly for Classroom Behavior Detection

<p align="center">
  <b>Classroom Structure Rectification + Behavior Evidence Reassembly</b><br>
  A clean PyTorch reference implementation for occlusion-robust student behavior detection in classroom images.
</p>

---

## ✨ Highlights

- **🏫 Classroom Structure Rectification Module (CSRM)**  
  Integrates local appearance, global classroom layout, and normalized spatial positions to predict axis-decomposed spatial offsets. It rectifies perspective-affected features through differentiable resampling.

- **🔎 Behavior Evidence Reassembly Module (BERM)**  
  Dynamically samples multiple behavior-sensitive local evidences inside each candidate region, jointly models local and global semantics, and organizes evidence through cross-evidence interaction.

- **⚖️ Accuracy–Efficiency Balance**  
  The implementation is intentionally lightweight and dependency-free beyond PyTorch, making it suitable for rapid reproduction, ablation, and extension.

---

## 📁 Repository Structure

```text
csrb_net_code/
├── csrb_net/
│   ├── __init__.py
│   ├── config.py      # Central hyperparameter configuration
│   ├── dataset.py     # YOLO-format classroom dataset loader
│   ├── losses.py      # Detection loss and F1 metric
│   ├── model.py       # CSRB-Net detector and RoI alignment utility
│   ├── modules.py     # CSRM, BERM, and lightweight FPN backbone
│   ├── train.py       # Training entry point
│   └── validate.py    # Validation entry point
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install torch pillow numpy
```

### 2. Prepare data

The loader expects YOLO-style annotations:

```text
dataset_root/
├── images/
│   ├── 000001.jpg
│   └── ...
└── labels/
    ├── 000001.txt
    └── ...
```

Each label line should follow:

```text
class_id x_center y_center width height
```

All box coordinates should be normalized to `[0, 1]`.

### 3. Train

```bash
python -m csrb_net.train \
  --data /path/to/dataset_root \
  --num-classes 6 \
  --epochs 160 \
  --batch-size 8 \
  --output runs/csrb_net.pt
```

### 4. Validate

```bash
python -m csrb_net.validate \
  --data /path/to/dataset_root \
  --checkpoint runs/csrb_net.pt \
  --num-classes 6
```

---

## 🧠 Method Overview

Given a classroom image, the model first extracts multi-scale visual features with a compact CNN-FPN backbone. CSRM then maps perspective-affected features into a more consistent structural space by predicting separate horizontal and vertical offsets. After dense prediction, BERM can reassemble local behavioral cues from candidate regions, improving robustness when student body parts are occluded, crowded, or visually ambiguous.

The reference implementation keeps the modules transparent and easy to modify. Researchers can replace the built-in lightweight backbone with ResNet-50-FPN, Swin-FPN, or another detector backbone while retaining CSRM and BERM.

---

## 🔬 Reproducibility Notes

- The code avoids `torchvision.ops` to reduce environment issues and uses a differentiable `grid_sample`-based RoIAlign-like operator.
- The default dense assignment strategy is simple and readable. For final benchmark reproduction, it can be upgraded to ATSS, SimOTA, Hungarian matching, or anchor-based assignment.
- The implementation is designed as a faithful research template rather than a hard-coded benchmark script.

---

## 📌 Suggested Citation Text

```bibtex
@article{csrbnet2026,
  title={Structure-Rectified Evidence Reassembly Network for Occlusion-Robust Student Behavior Detection in Classroom Images},
  author={Gao, Yarou and Gao, Wenjun},
  journal={Journal manuscript},
  year={2026}
}
```

---

## ✅ Internal Validation

This package was checked through three iterative validation rounds, including syntax compilation, import tests, model forward tests, loss computation tests, prediction decoding tests, and README presence verification.
