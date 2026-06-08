"""Validation and smoke-test utilities for CSRB-Net."""
from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from .config import build_default_config
from .dataset import ClassroomYoloDataset, collate_fn
from .losses import dense_detection_loss, f1_at_iou
from .model import CSRBNet


@torch.no_grad()
def validate(model, loader, cfg, device):
    """Evaluate validation loss and class-aware F1."""
    model.eval()
    total_loss = 0.0
    all_predictions = []
    all_targets = []
    for images, targets in loader:
        images = images.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        outputs = model(images)
        losses = dense_detection_loss(outputs, targets, cfg)
        total_loss += float(losses["loss"].cpu())
        all_predictions.extend(model.predict(images))
        all_targets.extend(targets)
    return {"loss": total_loss / max(len(loader), 1), "f1@0.5": f1_at_iou(all_predictions, all_targets, 0.5)}


def main():
    parser = argparse.ArgumentParser(description="Validate CSRB-Net on a YOLO-format classroom dataset.")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--num-classes", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    cfg = build_default_config(args.num_classes)
    cfg.batch_size = args.batch_size
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CSRBNet(cfg).to(device)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state["model"] if "model" in state else state)
    dataset = ClassroomYoloDataset(args.data, cfg.image_size)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
    metrics = validate(model, loader, cfg, device)
    print(metrics)


if __name__ == "__main__":
    main()
