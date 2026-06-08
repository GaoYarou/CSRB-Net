"""CSRB-Net model definition."""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .config import CSRBConfig
from .modules import BehaviorEvidenceReassemblyModule, ClassroomStructureRectificationModule, ConvBNAct, SimpleBackboneFPN


class CSRBNet(nn.Module):
    """Classroom Structure Rectification and Behavior Reassembly Network.

    The model produces dense detection predictions and can additionally reassemble
    behavior evidence from proposal boxes during training or evaluation.
    """

    def __init__(self, cfg: CSRBConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = SimpleBackboneFPN(cfg.in_channels, cfg.base_channels, cfg.fpn_channels)
        self.csrm = ClassroomStructureRectificationModule(cfg.fpn_channels, cfg.csrm_channels)
        self.stem = ConvBNAct(cfg.csrm_channels, cfg.fpn_channels, kernel_size=3)
        self.obj_head = nn.Conv2d(cfg.fpn_channels, 1, kernel_size=1)
        self.box_head = nn.Conv2d(cfg.fpn_channels, 4, kernel_size=1)
        self.cls_head = nn.Conv2d(cfg.fpn_channels, cfg.num_classes, kernel_size=1)
        self.berm = BehaviorEvidenceReassemblyModule(cfg.fpn_channels, cfg.roi_size, cfg.num_evidence, cfg.dropout)
        self.berm_cls_head = nn.Linear(cfg.fpn_channels, cfg.num_classes)

    def forward(self, images: Tensor, proposals: Optional[List[Tensor]] = None) -> Dict[str, Tensor]:
        feature = self.backbone(images)
        rectified = self.csrm(feature)
        feature = self.stem(rectified)
        outputs = {
            "objectness": self.obj_head(feature),
            "boxes": torch.sigmoid(self.box_head(feature)),
            "classes": self.cls_head(feature),
            "features": feature,
        }
        if proposals is not None:
            roi_features = roi_align_like(feature, proposals, output_size=self.cfg.roi_size, image_size=images.shape[-2:])
            if roi_features.numel() > 0:
                evidence = self.berm(roi_features)
                outputs["evidence_logits"] = self.berm_cls_head(evidence)
            else:
                outputs["evidence_logits"] = feature.new_zeros((0, self.cfg.num_classes))
        return outputs

    @torch.no_grad()
    def predict(self, images: Tensor, topk: Optional[int] = None) -> List[Dict[str, Tensor]]:
        """Decode dense predictions into image-level detections."""
        topk = topk or self.cfg.max_detections
        out = self.forward(images)
        obj = torch.sigmoid(out["objectness"]).flatten(1)
        cls_prob = torch.softmax(out["classes"], dim=1)
        cls_score, labels = cls_prob.max(dim=1)
        cls_score = cls_score.flatten(1)
        labels = labels.flatten(1)
        boxes = out["boxes"].permute(0, 2, 3, 1).reshape(images.shape[0], -1, 4)
        scores = obj * cls_score
        results: List[Dict[str, Tensor]] = []
        for i in range(images.shape[0]):
            valid = scores[i] > self.cfg.score_threshold
            if valid.any():
                s = scores[i][valid]
                b = boxes[i][valid]
                l = labels[i][valid]
                keep = torch.argsort(s, descending=True)[:topk]
                results.append({"scores": s[keep], "boxes": b[keep], "labels": l[keep]})
            else:
                results.append({"scores": scores[i].new_zeros(0), "boxes": boxes[i].new_zeros((0, 4)), "labels": labels[i].new_zeros(0, dtype=torch.long)})
        return results


def roi_align_like(feature: Tensor, proposals: List[Tensor], output_size: int = 7, image_size: tuple[int, int] = (640, 640)) -> Tensor:
    """A minimal RoIAlign-like operator implemented with grid_sample.

    Proposals are expected as normalized boxes in xyxy format. This keeps the code
    independent from torchvision.ops while preserving differentiability.
    """
    crops: List[Tensor] = []
    _, _, h, w = feature.shape
    for batch_index, boxes in enumerate(proposals):
        if boxes.numel() == 0:
            continue
        boxes = boxes.to(feature.device, feature.dtype).clamp(0.0, 1.0)
        for box in boxes:
            x1, y1, x2, y2 = box.unbind()
            x1, x2 = torch.minimum(x1, x2), torch.maximum(x1, x2)
            y1, y2 = torch.minimum(y1, y2), torch.maximum(y1, y2)
            xs = torch.linspace(x1 * 2 - 1, x2 * 2 - 1, output_size, device=feature.device, dtype=feature.dtype)
            ys = torch.linspace(y1 * 2 - 1, y2 * 2 - 1, output_size, device=feature.device, dtype=feature.dtype)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            grid = torch.stack([xx, yy], dim=-1).unsqueeze(0)
            crop = F.grid_sample(feature[batch_index : batch_index + 1], grid, align_corners=True, padding_mode="border")
            crops.append(crop.squeeze(0))
    if not crops:
        return feature.new_zeros((0, feature.shape[1], output_size, output_size))
    return torch.stack(crops, dim=0)
