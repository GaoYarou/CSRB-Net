"""Loss functions and detection metrics for CSRB-Net."""
from __future__ import annotations

from typing import Dict, List

import torch
from torch import Tensor
import torch.nn.functional as F

from .config import CSRBConfig


def box_iou_xyxy(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    """Compute pairwise IoU for boxes in normalized xyxy format."""
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((boxes1.shape[0], boxes2.shape[0]))
    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area1 = ((boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0))[:, None]
    area2 = ((boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0))[None, :]
    return inter / (area1 + area2 - inter + 1e-7)


def dense_detection_loss(outputs: Dict[str, Tensor], targets: List[Dict[str, Tensor]], cfg: CSRBConfig) -> Dict[str, Tensor]:
    """Compute a compact dense detection loss.

    The implementation assigns each ground-truth box to its nearest feature-map
    cell. It is intentionally readable and dependency-free, making it suitable as
    a research template for the proposed modules.
    """
    obj_logits = outputs["objectness"]
    box_pred = outputs["boxes"].permute(0, 2, 3, 1)
    cls_logits = outputs["classes"].permute(0, 2, 3, 1)
    b, _, h, w = obj_logits.shape
    obj_target = torch.zeros_like(obj_logits)
    box_losses = []
    cls_losses = []

    for i, target in enumerate(targets):
        boxes = target.get("boxes", obj_logits.new_zeros((0, 4))).to(obj_logits.device, obj_logits.dtype)
        labels = target.get("labels", torch.zeros((0,), device=obj_logits.device, dtype=torch.long)).to(obj_logits.device)
        if boxes.numel() == 0:
            continue
        centers = (boxes[:, :2] + boxes[:, 2:]) * 0.5
        gx = (centers[:, 0] * w).long().clamp(0, w - 1)
        gy = (centers[:, 1] * h).long().clamp(0, h - 1)
        obj_target[i, 0, gy, gx] = 1.0
        pred_boxes = box_pred[i, gy, gx]
        pred_logits = cls_logits[i, gy, gx]
        iou_diag = box_iou_xyxy(pred_boxes, boxes).diag()
        box_losses.append((1.0 - iou_diag).mean())
        cls_losses.append(F.cross_entropy(pred_logits, labels.long()))

    obj_loss = F.binary_cross_entropy_with_logits(obj_logits, obj_target)
    box_loss = torch.stack(box_losses).mean() if box_losses else obj_logits.new_tensor(0.0)
    cls_loss = torch.stack(cls_losses).mean() if cls_losses else obj_logits.new_tensor(0.0)
    total = cfg.obj_loss_weight * obj_loss + cfg.box_loss_weight * box_loss + cfg.cls_loss_weight * cls_loss
    return {"loss": total, "loss_obj": obj_loss.detach(), "loss_box": box_loss.detach(), "loss_cls": cls_loss.detach()}


@torch.no_grad()
def f1_at_iou(predictions: List[Dict[str, Tensor]], targets: List[Dict[str, Tensor]], iou_threshold: float = 0.5) -> float:
    """Compute a simple class-aware F1 score at a fixed IoU threshold."""
    tp = fp = fn = 0
    for pred, target in zip(predictions, targets):
        p_boxes, p_labels = pred["boxes"], pred["labels"]
        t_boxes = target.get("boxes", p_boxes.new_zeros((0, 4))).to(p_boxes.device)
        t_labels = target.get("labels", p_labels.new_zeros((0,), dtype=torch.long)).to(p_labels.device)
        matched = torch.zeros(t_boxes.shape[0], dtype=torch.bool, device=p_boxes.device)
        order = torch.argsort(pred["scores"], descending=True) if pred["scores"].numel() else torch.empty(0, dtype=torch.long, device=p_boxes.device)
        for idx in order:
            same = t_labels == p_labels[idx]
            candidates = torch.where(same & ~matched)[0]
            if candidates.numel() == 0:
                fp += 1
                continue
            ious = box_iou_xyxy(p_boxes[idx : idx + 1], t_boxes[candidates]).squeeze(0)
            best_value, best_pos = ious.max(dim=0)
            if best_value >= iou_threshold:
                tp += 1
                matched[candidates[best_pos]] = True
            else:
                fp += 1
        fn += int((~matched).sum().item())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return 2 * precision * recall / max(precision + recall, 1e-7)
