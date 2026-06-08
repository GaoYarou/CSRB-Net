"""Configuration utilities for CSRB-Net."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class CSRBConfig:
    """Central configuration for model construction and training.

    The defaults follow the manuscript-level design: structure rectification,
    behavior evidence reassembly, and a joint detection objective.
    """

    num_classes: int = 6
    image_size: Tuple[int, int] = (640, 640)
    in_channels: int = 3
    base_channels: int = 64
    fpn_channels: int = 256
    csrm_channels: int = 256
    roi_size: int = 7
    num_evidence: int = 4
    dropout: float = 0.10
    max_detections: int = 100
    score_threshold: float = 0.25
    cls_loss_weight: float = 1.0
    box_loss_weight: float = 5.0
    obj_loss_weight: float = 1.0
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 160
    batch_size: int = 8
    device: str = "cuda"


def build_default_config(num_classes: int = 6) -> CSRBConfig:
    """Return a default configuration with a custom number of behavior classes."""
    cfg = CSRBConfig(num_classes=num_classes)
    return cfg
