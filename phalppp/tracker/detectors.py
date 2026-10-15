"""Person detectors with one interface: ``det(bgr) -> (boxes_xyxy, scores, masks_bool)``."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch

from phalppp.paths import YOLO_DIR


class ViTDetH:
    """PHALP's detector (detectron2 ViTDet-H cascade Mask R-CNN, COCO), optional fp16 autocast."""

    def __init__(self, score_th=0.5, short_edge=1024, autocast=False, device="cuda"):
        from detectron2.config import LazyConfig
        import detectron2.data.transforms as T
        from phalppp.phalp.utils.utils_detectron2 import DefaultPredictor_Lazy
        import phalppp.phalp as phalp
        cfg = LazyConfig.load(str(Path(phalp.__file__).parent / "configs" / "cascade_mask_rcnn_vitdet_h_75ep.py"))
        cfg.train.init_checkpoint = ("https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/"
                                     "cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl")
        for i in range(3):
            cfg.model.roi_heads.box_predictors[i].test_score_thresh = min(0.5, score_th)
        if short_edge != 1024:
            cfg.dataloader.test.mapper.augmentations = [T.ResizeShortestEdge(short_edge_length=short_edge, max_size=short_edge)]
        self.det = DefaultPredictor_Lazy(cfg)
        self.score_th, self.autocast = float(score_th), bool(autocast)

    @torch.no_grad()
    def __call__(self, bgr):
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.autocast):
            inst = self.det(bgr)["instances"]
        inst = inst[(inst.pred_classes == 0) & (inst.scores > self.score_th)]
        return (inst.pred_boxes.tensor.float().cpu().numpy(), inst.scores.float().cpu().numpy(),
                inst.pred_masks.cpu().numpy().astype(bool))


class YOLOSeg:
    """ultralytics YOLO instance segmentation (COCO 'person' class only)."""

    def __init__(self, weights="yolo11x-seg.pt", imgsz=1024, score_th=0.5, weights_dir=YOLO_DIR, device="cuda",
                 contain_nms=0.0, low_score_th=None):
        from ultralytics import YOLO
        path = os.path.join(weights_dir, weights)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} not found; run `python scripts/download_weights.py` (or set detector.weights_dir)")
        self.model = YOLO(path)
        self.imgsz, self.score_th = int(imgsz), float(score_th)
        self.contain_nms = float(contain_nms)      # drop a box whose area lies >= this fraction inside a higher-scoring box
        self.low_score_th = None if low_score_th is None else float(low_score_th)   # second tier [low, score_th) for the 2-D rescue pass
        self.device = 0 if str(device).startswith("cuda") else "cpu"
        self.last_low = None                       # (boxes, scores, masks) of the low tier from the last __call__ (None when off)

    def _raw(self, bgr, conf):
        r = self.model.predict(bgr, imgsz=self.imgsz, conf=conf, classes=[0], verbose=False, retina_masks=True, device=self.device)[0]
        H, W = bgr.shape[:2]
        if r.boxes is None or len(r.boxes) == 0:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros((0, H, W), bool)
        boxes = r.boxes.xyxy.cpu().numpy().astype(np.float32); scores = r.boxes.conf.cpu().numpy().astype(np.float32)
        if r.masks is not None:
            masks = r.masks.data.cpu().numpy() > 0.5
            if masks.shape[1:] != (H, W):   # retina_masks should already give full-res masks
                import cv2
                masks = np.stack([cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 for m in masks])
        else:   # box-only fallback: fill the box
            masks = np.zeros((len(boxes), H, W), bool)
            for i, (x1, y1, x2, y2) in enumerate(boxes.astype(int)):
                masks[i, max(0, y1):y2, max(0, x1):x2] = True
        return boxes, scores, masks

    @torch.no_grad()
    def detect_tiers(self, bgr):
        """(boxes, scores, masks, tier): tier 0 = the usual detections, tier 1 = [low_score_th, score_th) (empty when low_score_th is None)."""
        conf = self.score_th if self.low_score_th is None else min(self.score_th, self.low_score_th)
        boxes, scores, masks = self._raw(bgr, conf)
        return split_tiers(boxes, scores, masks, self.score_th, self.low_score_th, self.contain_nms)

    @torch.no_grad()
    def __call__(self, bgr):
        boxes, scores, masks, tier = self.detect_tiers(bgr)
        hi = tier == 0
        self.last_low = None if self.low_score_th is None else (boxes[~hi], scores[~hi], masks[~hi])
        return boxes[hi], scores[hi], masks[hi]


DEFAULT_SCORE_TH = {"vitdet_h": 0.8, "vitdet_h_fp16": 0.8, "yolo": 0.3}


def split_tiers(boxes, scores, masks, score_th, low_score_th=None, contain_nms=0.0):
    """Two detection tiers from one raw detector output (ByteTrack's BYTE idea):
    tier 0 = scores >= score_th (containment NMS applied, exactly the previous ``det(bgr)`` output);
    tier 1 = low_score_th <= score < score_th (no NMS against tier 0; the association's rescue pass decides).
    Returns (boxes, scores, masks, tier) with tier 0 rows first.  ``low_score_th=None`` -> no tier-1 rows."""
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4); scores = np.asarray(scores, np.float32).reshape(-1)
    hi = scores >= float(score_th)
    hb, hs, hm = boxes[hi], scores[hi], masks[hi]
    if contain_nms > 0 and len(hb) > 1:
        keep = containment_nms(hb, hs, contain_nms); hb, hs, hm = hb[keep], hs[keep], hm[keep]
    if low_score_th is None or float(low_score_th) >= float(score_th):
        return hb, hs, hm, np.zeros(len(hb), np.int8)
    lo = (scores >= float(low_score_th)) & ~hi
    return (np.concatenate([hb, boxes[lo]]), np.concatenate([hs, scores[lo]]), np.concatenate([hm, masks[lo]]),
            np.concatenate([np.zeros(len(hb), np.int8), np.ones(int(lo.sum()), np.int8)]))


def containment_nms(boxes, scores, th):
    """Indices to keep: a box is suppressed when >= th of its area is inside a higher-scoring kept box."""
    order = np.argsort(-scores); keep = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    for i in order:
        ok = True
        for j in keep:
            iw = max(0.0, min(boxes[i, 2], boxes[j, 2]) - max(boxes[i, 0], boxes[j, 0]))
            ih = max(0.0, min(boxes[i, 3], boxes[j, 3]) - max(boxes[i, 1], boxes[j, 1]))
            if iw * ih / max(1e-6, area[i]) >= th:
                ok = False; break
        if ok:
            keep.append(int(i))
    return np.array(sorted(keep), dtype=int)


def build_detector(cfg_det, device="cuda"):
    name = str(cfg_det.name)
    th = cfg_det.score_th
    if th is None:
        th = DEFAULT_SCORE_TH["yolo" if name.startswith("yolo") else name]
    th, imgsz = float(th), int(cfg_det.imgsz)
    if name == "vitdet_h":
        return ViTDetH(score_th=th, short_edge=imgsz, autocast=False, device=device)
    if name == "vitdet_h_fp16":
        return ViTDetH(score_th=th, short_edge=imgsz, autocast=True, device=device)
    if name.startswith("yolo"):
        weights = name.replace("_", "-") + ".pt"          # yolo11x_seg -> yolo11x-seg.pt
        return YOLOSeg(weights=weights, imgsz=imgsz, score_th=th, weights_dir=str(cfg_det.weights_dir), device=device,
                       contain_nms=float(getattr(cfg_det, "contain_nms", 0.0)), low_score_th=getattr(cfg_det, "low_score_th", None))
    raise ValueError(f"unknown detector.name={name!r}")
