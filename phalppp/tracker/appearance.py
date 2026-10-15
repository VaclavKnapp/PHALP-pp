"""Appearance embeddings for the *memory bank* (cross-shot / re-id appearance fallback).

PHALP's intra-shot cost keeps using the HMAR UV-texture distance; this module
only supplies the vector that `TrackMemoryBank` stores and compares by cosine
(`memory.appe_sim_threshold`).  On labelled cross-shot body crops HMAR's
autoencoder code is almost non-discriminative (AUC 0.59), CLIP ViT-B/16 image
features reach AUC 0.76, and CLIP-ReID (CLIP ViT-B/16 fine-tuned on MSMT17,
``reid_encoders.py``) AUC 0.84.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

TIMM_NAMES = {
    "clip_b16": ("vit_base_patch16_clip_224.openai", 224),
    "clip_l14": ("vit_large_patch14_clip_224.openai", 224),
    "dinov2_b14": ("vit_base_patch14_dinov2.lvd142m", 224),
}
# memory.appe_sim_threshold per embedding when appearance.tau_appe is not given.  clip_b16: 0.70; clipreid_*: the tau at which
# CLIP-ReID has the same cross-shot false-match rate as CLIP at 0.70 (FPR 0.155, recall 0.68 vs 0.52).
DEFAULT_TAU_APPE = {"clip_b16": 0.70, "clip_l14": 0.70, "dinov2_b14": 0.70,
                    "clipreid_msmt17": 0.84, "clipreid_market": 0.84, "clipreid_msmt17_sie": 0.86}


def build_appearance(name, device="cuda"):
    """Memory-bank embedding by name: timm image features (TIMM_NAMES) or a re-id-trained encoder (reid_encoders)."""
    if name in TIMM_NAMES:
        return TimmAppearance(name, device=device)
    if name.startswith("clipreid"):
        from .reid_encoders import CLIPReIDAppearance
        return CLIPReIDAppearance(name, device=device)
    raise ValueError(f"unknown appearance.name={name!r} (timm: {sorted(TIMM_NAMES)}; re-id: clipreid_msmt17 / clipreid_market / clipreid_msmt17_sie)")


class TimmAppearance:
    def __init__(self, name="clip_b16", device="cuda", pad=0.1):
        import timm
        timm_name, size = TIMM_NAMES[name]
        self.model = timm.create_model(timm_name, pretrained=True, num_classes=0, img_size=size).to(device).eval()
        cfg = timm.data.resolve_data_config({}, model=self.model)
        self.mean = np.asarray(cfg["mean"], np.float32); self.std = np.asarray(cfg["std"], np.float32)
        self.size, self.device, self.pad = size, device, float(pad)
        self.dim = int(self.model.num_features)

    def _crop(self, bgr, box):
        H, W = bgr.shape[:2]; x1, y1, x2, y2 = [float(v) for v in box]; w, h = x2 - x1, y2 - y1
        x1, y1 = int(max(0, x1 - self.pad * w)), int(max(0, y1 - self.pad * h))
        x2, y2 = int(min(W, x2 + self.pad * w)), int(min(H, y2 + self.pad * h))
        c = bgr[y1:y2, x1:x2]
        if c.size == 0:
            c = np.zeros((8, 8, 3), np.uint8)
        c = cv2.cvtColor(cv2.resize(c, (self.size, self.size)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return (c - self.mean) / self.std

    @torch.no_grad()
    def __call__(self, bgr, boxes_xyxy) -> np.ndarray:
        boxes = np.asarray(boxes_xyxy, np.float32).reshape(-1, 4)
        if len(boxes) == 0:
            return np.zeros((0, self.dim), np.float32)
        x = torch.from_numpy(np.stack([self._crop(bgr, b) for b in boxes]).transpose(0, 3, 1, 2)).to(self.device)
        e = self.model(x).float()
        e = torch.nn.functional.normalize(e, dim=1)
        return e.cpu().numpy().astype(np.float32)
