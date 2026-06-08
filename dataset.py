"""Dataset utilities for classroom behavior detection."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
import torch.nn.functional as F


class ClassroomYoloDataset(Dataset):
    """Load images with YOLO-format labels.

    Expected structure:
        root/images/*.jpg
        root/labels/*.txt

    Each label row must be: class x_center y_center width height, normalized to [0, 1].
    """

    def __init__(self, root: str | Path, image_size: Tuple[int, int] = (640, 640)):
        self.root = Path(root)
        self.image_dir = self.root / "images"
        self.label_dir = self.root / "labels"
        self.image_size = image_size
        suffixes = {".jpg", ".jpeg", ".png", ".bmp"}
        self.images = sorted([p for p in self.image_dir.glob("*") if p.suffix.lower() in suffixes])
        if not self.images:
            raise FileNotFoundError(f"No images were found under {self.image_dir}")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> Tuple[Tensor, Dict[str, Tensor]]:
        path = self.images[index]
        image = Image.open(path).convert("RGB")
        image_tensor = torch.from_numpy(__import__("numpy").array(image)).permute(2, 0, 1).float() / 255.0
        image_tensor = F.interpolate(image_tensor.unsqueeze(0), size=self.image_size, mode="bilinear", align_corners=False).squeeze(0)
        label_path = self.label_dir / f"{path.stem}.txt"
        boxes: List[List[float]] = []
        labels: List[int] = []
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls, cx, cy, bw, bh = map(float, parts)
                x1 = max(cx - bw / 2, 0.0)
                y1 = max(cy - bh / 2, 0.0)
                x2 = min(cx + bw / 2, 1.0)
                y2 = min(cy + bh / 2, 1.0)
                labels.append(int(cls))
                boxes.append([x1, y1, x2, y2])
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.long),
            "image_id": torch.tensor(index, dtype=torch.long),
        }
        return image_tensor, target


def collate_fn(batch):
    """Collate variable-length detection targets."""
    images, targets = zip(*batch)
    return torch.stack(list(images), dim=0), list(targets)
