"""Training entry point for CSRB-Net."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import build_default_config
from .dataset import ClassroomYoloDataset, collate_fn
from .losses import dense_detection_loss
from .model import CSRBNet


def train_one_epoch(model, loader, optimizer, cfg, device):
    """Run one optimization epoch."""
    model.train()
    running = 0.0
    for images, targets in loader:
        images = images.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        outputs = model(images)
        losses = dense_detection_loss(outputs, targets, cfg)
        optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        running += float(losses["loss"].detach().cpu())
    return running / max(len(loader), 1)


def main():
    parser = argparse.ArgumentParser(description="Train CSRB-Net on a YOLO-format classroom dataset.")
    parser.add_argument("--data", type=str, required=True, help="Dataset root containing images/ and labels/.")
    parser.add_argument("--num-classes", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--output", type=str, default="runs/csrb_net.pt")
    args = parser.parse_args()

    cfg = build_default_config(args.num_classes)
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = ClassroomYoloDataset(args.data, cfg.image_size)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)
    model = CSRBNet(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    for epoch in range(cfg.epochs):
        loss = train_one_epoch(model, loader, optimizer, cfg, device)
        print(f"Epoch {epoch + 1:03d}/{cfg.epochs:03d} | loss={loss:.4f}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg.__dict__}, output)
    print(f"Saved checkpoint to {output}")


if __name__ == "__main__":
    main()
