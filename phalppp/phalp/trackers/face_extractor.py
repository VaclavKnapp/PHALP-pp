"""Face extraction pipeline for PHALP++.

This follows Section 3.2 of the paper:

    For every detection we run the InsightFace pipeline:
    a RetinaFace detector localises the face within the body bounding box,
    aligns it to a canonical 112x112 crop using five facial landmarks,
    and feeds it to an ArcFace encoder (ResNet-100 backbone) to produce a
    512-dimensional embedding.

We use the packaged `buffalo_l` bundle of InsightFace, which contains a
RetinaFace detector (det_10g) and an ArcFace recogniser.  Only the
detection and recognition models are loaded -- the bundle's landmark and
gender/age heads cost three extra inferences per face and nothing
downstream uses them.

Detection modes (``cfg.face.detect_mode``)
------------------------------------------
``crop``   -- RetinaFace on every body crop (the paper's set-up).  Small
              bodies are upscaled to the detector input, so small faces are
              found more reliably.  Cost: one detector pass per person.
``frame``  -- RetinaFace once on the full frame.  One pass per frame
              regardless of the number of people; faces smaller than
              ~15 px after the resize to ``det_size`` may be missed.

Face-to-body assignment (both modes)
------------------------------------
A body crop frequently contains more than one face (people overlap, a
background face peeks over a shoulder) and the *same* physical face lands in
several overlapping body crops.  Picking "the largest face in the crop" --
the naive rule -- assigns a foreground person's face to everybody whose box
contains it, which poisons the memory banks of several tracks at once and
is the single easiest way to get a wrong cross-shot match.  We therefore:

  1. score every candidate face for a body by how much of it lies inside
     that body's segmentation mask (when masks are available), a soft prior
     on where a head sits inside a body box, and the detector confidence;
  2. cluster candidates across bodies by IoU in full-frame coordinates (same
     physical face);
  3. assign greedily by score, so each physical face goes to exactly one body
     and each body gets at most one face.

Face quality
------------
``quality = det_score * size_factor * frontal_factor``.  The size factor
ramps from 0 at ``face_min_side`` to 1 at ``face_full_side`` (ArcFace
embeddings of tiny faces do not agree with those of sharp ones).  The
frontal factor, derived from the five RetinaFace landmarks, ramps from 1
for near-frontal faces to 0 for strong profiles, where ArcFace embeddings
are unreliable.  Both are configurable.

Robustness:
    * Lazy import -- InsightFace is only loaded when mode != 'vanilla'.
    * Per-detection fallback -- missing / low-quality faces yield a zero
      embedding with quality 0, which downstream code reads as "no face"
      (d_face = 0, the neutral element in Eq. 5).
    * No crashes -- any exception during face extraction is caught and
      treated as "no face" for that detection.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence

import cv2
import numpy as np

log = logging.getLogger(__name__)


def resolve_ctx_id(face_cfg_ctx, device=None) -> int:
    """Translate (cfg.face.ctx_id, cfg.device) into InsightFace's ctx_id.

    ``ctx_id`` explicitly set -> used as is.  Otherwise derive from the torch
    device string: ``cuda:N`` -> N, ``cuda`` -> 0, anything else (cpu, mps)
    -> -1 (CPU ONNX runtime).
    """
    if face_cfg_ctx is not None:
        return int(face_cfg_ctx)
    dev = str(device) if device is not None else "cuda"
    if dev.startswith("cuda"):
        if ":" in dev:
            try:
                return int(dev.split(":", 1)[1])
            except ValueError:
                return 0
        return 0
    return -1


class FaceExtractor:
    """Wraps InsightFace for per-body-bbox face extraction.

    Output shape
    ------------
    For a list of N body bboxes, `extract(image, bboxes, masks)` returns a
    list of N dicts::

        {
            "face_emb":      np.ndarray (D,) float32, L2-normalised, zeros if no face,
            "face_quality":  float in [0, 1], 0.0 if no face,
            "face_bbox":     np.ndarray (4,) [x1, y1, x2, y2] in the original
                             image frame, or None if no face.
            # present only when a face was found:
            "face_quality_det": raw detector score,
            "face_min_side":    smaller side of the face box in pixels,
            "face_mask_cov":    fraction of the face box inside the body mask
                                (1.0 when no masks were supplied),
            "face_frontal":     frontalness factor in [0, 1] (1.0 if unknown),
        }

    Parameters
    ----------
    face_cfg : FaceConfig (from phalp.configs.base)
    device : optional torch device string used to derive ``ctx_id`` when
        ``face_cfg.ctx_id`` is None.
    """

    def __init__(self, face_cfg, device=None):
        self.cfg = face_cfg
        self._app = None
        self._embedding_dim = int(face_cfg.embedding_dim)
        self._ctx_id = resolve_ctx_id(getattr(face_cfg, "ctx_id", None), device)
        self.detect_mode = str(getattr(face_cfg, "detect_mode", "crop")).lower()
        if self.detect_mode not in ("crop", "frame"):
            raise ValueError(f"face.detect_mode must be 'crop' or 'frame', got {self.detect_mode!r}")
        if not face_cfg.lazy_init:
            self._lazy_load()

    # ------------------------------------------------------------------ core
    def _lazy_load(self) -> None:
        if self._app is not None:
            return
        try:
            from insightface.app import FaceAnalysis
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "InsightFace is required for PHALP++ face matching.  "
                "Install via `pip install insightface onnxruntime-gpu` "
                "(or `onnxruntime` if CPU-only)."
            ) from e

        # InsightFace defaults the providers list to ['CPUExecutionProvider']
        # when constructed with providers=None (despite onnxruntime exposing
        # CUDA), so we always pass an explicit provider list.  GPU first with
        # CPU fallback when ctx_id >= 0; CPU only when ctx_id < 0.
        if self._ctx_id < 0:
            providers = ["CPUExecutionProvider"]
        else:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        allowed = getattr(self.cfg, "allowed_modules", None)
        allowed = list(allowed) if allowed else None

        from phalppp.paths import INSIGHTFACE_ROOT
        self._app = FaceAnalysis(
            name=self.cfg.model_name,
            root=INSIGHTFACE_ROOT,
            allowed_modules=allowed,
            providers=providers,
        )
        # InsightFace's `prepare` wants an integer ctx_id (GPU index or -1).
        self._app.prepare(
            ctx_id=self._ctx_id,
            det_size=(int(self.cfg.det_size), int(self.cfg.det_size)),
            det_thresh=float(self.cfg.det_thresh),
        )
        log.info("FaceExtractor ready (model=%s, ctx=%d, det=%dx%d, mode=%s, modules=%s, providers=%s)",
                 self.cfg.model_name, self._ctx_id, self.cfg.det_size,
                 self.cfg.det_size, self.detect_mode, allowed, providers)

    # ----------------------------------------------------------- quality
    @staticmethod
    def _zero_output(dim: int) -> dict:
        return {
            "face_emb": np.zeros(dim, dtype=np.float32),
            "face_quality": 0.0,
            "face_bbox": None,
        }

    def _size_factor(self, min_side: float) -> float:
        """0 below ``face_min_side``, 1 above ``face_full_side``, linear between."""
        face_min = float(self.cfg.face_min_side)
        face_full = float(self.cfg.face_full_side)
        if min_side <= face_min:
            return 0.0
        if min_side >= face_full:
            return 1.0
        return (min_side - face_min) / max(1e-6, face_full - face_min)

    def _frontal_factor(self, kps) -> float:
        """Frontalness in [0, 1] from the five RetinaFace landmarks.

        The nose tip's horizontal offset from the eye midpoint, divided by
        the interocular distance, grows with head yaw (about 0.5 * tan(yaw)
        for a typical face: 0.3 at ~30 deg, 0.5 at 45 deg, 0.9 at ~60 deg).
        The factor is 1 up to ``frontal_full`` and 0 from ``frontal_zero``.
        Returns 1.0 when landmarks are unavailable or the feature is off.
        """
        if not bool(getattr(self.cfg, "use_frontalness", True)) or kps is None:
            return 1.0
        kps = np.asarray(kps, dtype=np.float64)
        if kps.shape != (5, 2) or not np.isfinite(kps).all():
            return 1.0
        left_eye, right_eye, nose = kps[0], kps[1], kps[2]
        eye_dist = float(np.linalg.norm(right_eye - left_eye))
        if eye_dist < 1e-3:
            return 0.0
        yaw = abs(float(nose[0] - 0.5 * (left_eye[0] + right_eye[0]))) / eye_dist
        full = float(getattr(self.cfg, "frontal_full", 0.3))
        zero = float(getattr(self.cfg, "frontal_zero", 0.9))
        if yaw <= full:
            return 1.0
        if yaw >= zero:
            return 0.0
        return 1.0 - (yaw - full) / max(1e-6, zero - full)

    # ----------------------------------------------------------- detection
    def _detect_in_crop(self, body_crop: np.ndarray, idx: int, origin=None) -> list:
        """Run the face detector on one crop.  ``origin`` is the crop's
        ``(x1, y1, x2, y2)`` in full-frame coordinates (unused by InsightFace,
        handy for test doubles)."""
        try:
            faces = self._app.get(body_crop)
        except Exception as e:  # pragma: no cover
            log.debug("InsightFace failure on crop %d: %s", idx, e)
            return []
        return list(faces) if faces else []

    @staticmethod
    def _embedding_of(face) -> Optional[np.ndarray]:
        emb = getattr(face, "normed_embedding", None)
        if emb is None:
            emb_raw = getattr(face, "embedding", None)
            if emb_raw is None:
                return None
            norm = float(np.linalg.norm(emb_raw))
            emb = emb_raw / norm if norm > 1e-8 else None
        if emb is None:
            return None
        emb = np.asarray(emb, dtype=np.float32)
        if emb.size == 0 or not np.isfinite(emb).all():
            return None
        return emb

    def _clamp_body(self, bbox, H, W):
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox[:4]]
        x1 = max(0, min(W - 1, x1))
        y1 = max(0, min(H - 1, y1))
        x2 = max(x1 + 1, min(W, x2))
        y2 = max(y1 + 1, min(H, y2))
        return x1, y1, x2, y2

    def _face_record(self, face, offset_xy):
        """Full-frame record of one detected face, or None if unusable."""
        emb = self._embedding_of(face)
        if emb is None:
            return None
        fx1, fy1, fx2, fy2 = [float(v) for v in face.bbox]
        min_side = float(min(fx2 - fx1, fy2 - fy1))
        if min_side <= 0:
            return None
        ox, oy = offset_xy
        kps = getattr(face, "kps", None)
        return {
            "emb": emb,
            "det_score": float(getattr(face, "det_score", 1.0)),
            "min_side": min_side,
            "bbox": np.array([ox + fx1, oy + fy1, ox + fx2, oy + fy2], dtype=np.float32),
            "frontal": self._frontal_factor(kps),
        }

    def _candidate(self, rec, body, body_box, mask, min_cov):
        """Attach a detected face to a body as a scored candidate, or None."""
        coverage = 1.0
        if mask is not None:
            coverage = _mask_coverage(mask, rec["bbox"])
            if coverage < min_cov:
                return None       # face belongs to somebody else
        prior = _head_prior(rec["bbox"], body_box)
        return dict(rec, body=body, coverage=coverage,
                    score=coverage * rec["det_score"] * (0.5 + 0.5 * prior))

    # ----------------------------------------------------------- public API
    def extract(self, image: np.ndarray, bboxes: np.ndarray,
                masks: Optional[Sequence[np.ndarray]] = None) -> List[dict]:
        """Extract per-body-bbox face info.

        image  : np.ndarray (H, W, 3) in RGB (PHALP loads frames in RGB).
        bboxes : np.ndarray (N, 4) in [x1, y1, x2, y2] pixel coords.
        masks  : optional sequence of N boolean (H, W) person masks.  When
                 given, faces are assigned to bodies by mask coverage.
        """
        self._lazy_load()
        n = len(bboxes)
        if n == 0:
            return []

        H, W = image.shape[:2]
        # InsightFace expects BGR (OpenCV convention).  PHALP gives us RGB.
        bgr_full = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        use_masks = bool(getattr(self.cfg, "use_masks", True)) and masks is not None and len(masks) >= n
        min_cov = float(getattr(self.cfg, "mask_min_coverage", 0.3))
        bodies = [self._clamp_body(bboxes[i], H, W) for i in range(n)]
        body_masks = [masks[i] if use_masks and masks[i] is not None
                      and getattr(masks[i], "shape", None) == (H, W) else None
                      for i in range(n)]

        # ---- pass 1: candidate faces per body ------------------------------
        candidates: List[dict] = []
        if self.detect_mode == "frame":
            records = [r for r in (self._face_record(f, (0, 0))
                                   for f in self._detect_in_crop(bgr_full, -1, origin=(0, 0, W, H)))
                       if r is not None]
            for i, body_box in enumerate(bodies):
                for rec in records:
                    if not _center_inside(rec["bbox"], body_box):
                        continue
                    c = self._candidate(rec, i, body_box, body_masks[i], min_cov)
                    if c is not None:
                        candidates.append(c)
        else:
            for i, body_box in enumerate(bodies):
                x1, y1, x2, y2 = body_box
                body_crop = bgr_full[y1:y2, x1:x2]
                if body_crop.size == 0 or body_crop.shape[0] < 20 or body_crop.shape[1] < 20:
                    continue
                for face in self._detect_in_crop(body_crop, i, origin=body_box):
                    rec = self._face_record(face, (x1, y1))
                    if rec is None:
                        continue
                    c = self._candidate(rec, i, body_box, body_masks[i], min_cov)
                    if c is not None:
                        candidates.append(c)

        outputs = [self._zero_output(self._embedding_dim) for _ in range(n)]
        if not candidates:
            return outputs

        # ---- pass 2: cluster identical physical faces across bodies --------
        iou_th = float(getattr(self.cfg, "face_iou_dedup", 0.5))
        cluster = _cluster_by_iou(np.stack([c["bbox"] for c in candidates], axis=0), iou_th)

        # ---- pass 3: greedy one-face-per-body / one-body-per-face ----------
        order = sorted(range(len(candidates)),
                       key=lambda k: (-candidates[k]["score"], -candidates[k]["min_side"]))
        taken_body, taken_face = set(), set()
        for k in order:
            c = candidates[k]
            if c["body"] in taken_body or cluster[k] in taken_face:
                continue
            taken_body.add(c["body"])
            taken_face.add(cluster[k])
            quality = c["det_score"] * self._size_factor(c["min_side"]) * c["frontal"]
            outputs[c["body"]] = {
                "face_emb": np.asarray(c["emb"], dtype=np.float32),
                "face_quality": float(quality),
                "face_quality_det": float(c["det_score"]),
                "face_min_side": float(c["min_side"]),
                "face_mask_cov": float(c["coverage"]),
                "face_frontal": float(c["frontal"]),
                "face_bbox": c["bbox"],
            }
        return outputs


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _mask_coverage(mask: np.ndarray, face_bbox: np.ndarray) -> float:
    """Fraction of the face box (clipped to the image) covered by ``mask``."""
    H, W = mask.shape[:2]
    x1 = max(0, int(np.floor(face_bbox[0])))
    y1 = max(0, int(np.floor(face_bbox[1])))
    x2 = min(W, int(np.ceil(face_bbox[2])))
    y2 = min(H, int(np.ceil(face_bbox[3])))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    patch = mask[y1:y2, x1:x2]
    return float(np.count_nonzero(patch)) / float(patch.size)


def _center_inside(face_bbox: np.ndarray, body_bbox) -> bool:
    cx = 0.5 * (face_bbox[0] + face_bbox[2])
    cy = 0.5 * (face_bbox[1] + face_bbox[3])
    bx1, by1, bx2, by2 = body_bbox
    return bx1 <= cx <= bx2 and by1 <= cy <= by2


def _head_prior(face_bbox: np.ndarray, body_bbox) -> float:
    """Soft prior in [0, 1] on where a person's own face sits in their body box.

    Vertically the face should be in the upper half (a close-up body box is
    mostly head, so anything above the midline is fine); horizontally it
    should be near the centre.  The prior is deliberately mild -- it only
    breaks ties between faces that are otherwise equally plausible.
    """
    bx1, by1, bx2, by2 = [float(v) for v in body_bbox]
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)
    cx = 0.5 * (face_bbox[0] + face_bbox[2])
    cy = 0.5 * (face_bbox[1] + face_bbox[3])
    ry = (cy - by1) / bh
    rx = (cx - bx1) / bw
    vert = 1.0 if ry <= 0.5 else max(0.0, 1.0 - (ry - 0.5) / 0.5)
    horiz = max(0.0, 1.0 - abs(rx - 0.5) / 0.5)
    return 0.7 * vert + 0.3 * horiz


def _cluster_by_iou(boxes: np.ndarray, iou_th: float) -> List[int]:
    """Union-find clustering of boxes with pairwise IoU >= iou_th."""
    n = len(boxes)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    if n > 1:
        x1 = boxes[:, 0][:, None]; y1 = boxes[:, 1][:, None]
        x2 = boxes[:, 2][:, None]; y2 = boxes[:, 3][:, None]
        iw = np.maximum(0.0, np.minimum(x2, x2.T) - np.maximum(x1, x1.T))
        ih = np.maximum(0.0, np.minimum(y2, y2.T) - np.maximum(y1, y1.T))
        inter = iw * ih
        area = (x2 - x1) * (y2 - y1)
        union = area + area.T - inter
        iou = inter / np.maximum(union, 1e-6)
        ii, jj = np.where(np.triu(iou >= iou_th, k=1))
        for a, b in zip(ii.tolist(), jj.tolist()):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
    return [find(k) for k in range(n)]


__all__ = ["FaceExtractor", "resolve_ctx_id"]
