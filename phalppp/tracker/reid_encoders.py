"""Re-id-trained body encoders for the memory bank.

CLIP-ReID ViT-B/16 (Li et al., AAAI'23) fine-tuned on MSMT17.  Only the image branch is built here (the authors'
``build_transformer`` hard-codes ``.cuda()`` and needs the text tower), from the OpenAI ViT-B/16 archive + the
fine-tuned ``image_encoder.*`` tensors.  Feature = the test-time feature of the paper:
``[CLS of the last block (768) | projected CLS (512)]``, L2-normalised.

Weights (``scripts/download_weights.py``): ``$PHALPPP_CACHE/clipreid/*.pth`` (the authors' release) and
``$PHALPPP_CACHE/clip/ViT-B-16.pt`` (OpenAI).  Model code: ``phalppp/third_party/clipreid_clip_model.py`` (MIT, vendored).
"""
from __future__ import annotations

import os

import cv2
import numpy as np
import torch

from phalppp.paths import CLIP_BASE, CLIPREID_DIR

CLIPREID_WEIGHTS = {
    # name: (checkpoint file, patch stride, uses SIE camera embedding)
    "clipreid_msmt17": ("vit_clipreid_msmt17.pth", 16, False),
    "clipreid_market": ("vit_clipreid_market.pth", 16, False),
    "clipreid_msmt17_sie": ("vit_clipreid_sie_olp_msmt17.pth", 12, True),
}
CLIPREID_SIZE = (256, 128)          # (H, W) of the re-id recipe
CLIPREID_MEAN_STD = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))


def _load_sd(path):
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "state_dict" in ck:
        ck = ck["state_dict"]
    return {(k[7:] if k.startswith("module.") else k): v for k, v in ck.items()}


def build_clipreid_visual(name, device="cuda"):
    """-> (visual encoder nn.Module on `device`, cv_embed tensor or None).  Pure image branch of CLIP-ReID."""
    from phalppp.third_party import clipreid_clip_model as clipmod     # CLIP-ReID's copy of the OpenAI model code (resizable pos-embed)
    fname, stride, sie = CLIPREID_WEIGHTS[name]
    path = os.path.join(CLIPREID_DIR, fname)
    for p in (path, CLIP_BASE):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"{p} not found; run `python scripts/download_weights.py`")
    try:
        base_sd = torch.jit.load(CLIP_BASE, map_location="cpu").eval().state_dict()
    except RuntimeError:
        base_sd = torch.load(CLIP_BASE, map_location="cpu")
    h, w = (CLIPREID_SIZE[0] - 16) // stride + 1, (CLIPREID_SIZE[1] - 16) // stride + 1
    clip_model = clipmod.build_model({k: v.clone() for k, v in base_sd.items()}, h, w, stride).float()
    visual = clip_model.visual
    sd = _load_sd(path)
    vs = {k[len("image_encoder."):]: v for k, v in sd.items() if k.startswith("image_encoder.")}
    missing, unexpected = visual.load_state_dict(vs, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"CLIP-ReID {name}: image_encoder mismatch (missing {len(missing)}, unexpected {len(unexpected)})")
    cv = sd["cv_embed"][0].to(device) if (sie and "cv_embed" in sd) else None
    return visual.to(device).eval(), cv


class CLIPReIDAppearance:
    """Same interface as appearance.TimmAppearance: ``emb = enc(bgr_frame, boxes_xyxy)`` -> (N, 1280) L2-normalised."""

    def __init__(self, name="clipreid_msmt17", device="cuda", pad=0.0):
        self.visual, self.cv = build_clipreid_visual(name, device)
        self.device, self.pad, self.name = device, float(pad), name
        self.mean = np.asarray(CLIPREID_MEAN_STD[0], np.float32); self.std = np.asarray(CLIPREID_MEAN_STD[1], np.float32)
        self.dim = 768 + 512

    def _crop(self, bgr, box):
        H, W = bgr.shape[:2]; x1, y1, x2, y2 = [float(v) for v in box]; w, h = x2 - x1, y2 - y1
        x1, y1 = int(max(0, x1 - self.pad * w)), int(max(0, y1 - self.pad * h))
        x2, y2 = int(min(W, x2 + self.pad * w)), int(min(H, y2 + self.pad * h))
        c = bgr[y1:y2, x1:x2]
        if c.size == 0:
            c = np.zeros((8, 8, 3), np.uint8)
        c = cv2.cvtColor(cv2.resize(c, (CLIPREID_SIZE[1], CLIPREID_SIZE[0])), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return (c - self.mean) / self.std

    @torch.no_grad()
    def __call__(self, bgr, boxes_xyxy) -> np.ndarray:
        boxes = np.asarray(boxes_xyxy, np.float32).reshape(-1, 4)
        if len(boxes) == 0:
            return np.zeros((0, self.dim), np.float32)
        x = torch.from_numpy(np.stack([self._crop(bgr, b) for b in boxes]).transpose(0, 3, 1, 2)).to(self.device)
        _, x12, xproj = self.visual(x, self.cv)
        e = torch.cat([x12[:, 0], xproj[:, 0]], dim=1).float()
        return torch.nn.functional.normalize(e, dim=1).cpu().numpy().astype(np.float32)
