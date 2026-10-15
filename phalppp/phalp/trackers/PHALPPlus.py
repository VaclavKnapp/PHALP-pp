"""PHALP++: PHALP with face identity and a quality-aware memory bank.

Overview
--------
This subclass of :class:`phalp.trackers.PHALP.PHALP` implements the full
pipeline described in Section 3 of the paper.  The behaviour is
selected by a single config flag, ``cfg.phalp.mode``:

============  ==========================================================
mode          effect
============  ==========================================================
'vanilla'     original PHALP.  No face extraction, no memory bank.
'face'        adds the face identity term to the intra-shot cost (Eq. 5).
              No memory bank, no shot-aware dual-mode switch.  This
              corresponds to the "PHALP++ (Face only)" ablation row of
              Table 1.
'phalp_plus'  the full system: face cue + quality-aware per-track memory
              bank + shot-aware dual-mode association (Algorithm 1) +
              every-frame memory re-identification of lost / retired
              tracks and young-track absorption (see
              ``phalp.external.deep_sort_.tracker``).
============  ==========================================================

The face extractor wraps the InsightFace ``buffalo_l`` bundle (RetinaFace +
ArcFace).  It is loaded lazily on the first call, so instantiating
``PHALPPlus`` with ``mode='vanilla'`` never touches InsightFace -- which
also means vanilla runs require no extra dependencies.

The memory bank lives per-``Track`` (see ``phalp.external.deep_sort_.track``)
and is opt-in: it is only populated when ``mode='phalp_plus'`` or
``cfg.memory.enabled=True``.
"""

from __future__ import annotations

import numpy as np

from phalppp.phalp.trackers.PHALP import PHALP
from phalppp.phalp.trackers.face_extractor import FaceExtractor
from phalppp.phalp.utils import get_pylogger

log = get_pylogger(__name__)


def _face_enabled(cfg) -> bool:
    """True when face features should be extracted per-frame."""
    mode = getattr(cfg.phalp, "mode", "vanilla")
    explicit = bool(getattr(getattr(cfg, "face", None), "enabled", False))
    return explicit or mode in ("face", "phalp_plus")


class PHALPPlus(PHALP):
    """PHALP with face identity (+ optional memory bank, shot-aware switching)."""

    def __init__(self, cfg):
        mode = getattr(cfg.phalp, "mode", "vanilla")
        if mode not in ("vanilla", "face", "phalp_plus"):
            raise ValueError(
                f"Unknown cfg.phalp.mode={mode!r}.  "
                "Must be one of: 'vanilla', 'face', 'phalp_plus'."
            )

        # Resolve the mode-implied switches *before* the base class builds
        # anything that reads them.
        if mode == "phalp_plus":
            cfg.memory.enabled = True
            cfg.face.enabled = True
            if not bool(cfg.detect_shots):
                log.info("PHALPPlus: enabling cfg.detect_shots for cross-shot memory matching.")
                cfg.detect_shots = True

        super().__init__(cfg)

        # Instantiate the face extractor only when needed.
        self.face_extractor = None
        if _face_enabled(cfg):
            log.info("PHALPPlus mode=%s: enabling face extractor (%s)",
                     mode, cfg.face.model_name)
            self.face_extractor = FaceExtractor(cfg.face, device=cfg.device)
        else:
            log.info("PHALPPlus mode=%s: no face extraction.", mode)

        log.info(
            "PHALPPlus ready. mode=%s  face_enabled=%s  memory_enabled=%s  detect_shots=%s  "
            "reid=%s  merge_young=%s  retire=%s",
            mode,
            _face_enabled(self.cfg),
            bool(getattr(getattr(self.cfg, "memory", None), "enabled", False)) or mode == "phalp_plus",
            bool(getattr(self.cfg, "detect_shots", False)),
            bool(getattr(self.cfg.memory, "reid_enabled", True)),
            bool(getattr(self.cfg.memory, "merge_young_tracks", True)),
            bool(getattr(self.cfg.memory, "retire_tracks", True)),
        )

    # ------------------------------------------------------------------
    # Extension hook: per-detection face extraction
    # ------------------------------------------------------------------
    def run_additional_models(self, image_frame, pred_bbox, pred_masks, pred_scores,
                               pred_classes, frame_name, t_, measurments, gt_tids, gt_annots):
        """Return per-detection ``extra_data`` dicts carrying the face fields.

        The base class returns ``list(range(N))``; here we return a list of
        dicts, one per body detection, with keys:

            {'face_emb': (D,) float32 L2-normalised (zeros if no face),
             'face_quality': float in [0, 1] (0 if no face),
             'face_bbox': np.ndarray (4,) in full-frame coords, or None}

        When face extraction is disabled we preserve the base-class
        behaviour so downstream assumptions stay intact.
        """
        n = len(pred_scores)
        if n == 0:
            return []
        if self.face_extractor is None:
            # Keep base-class semantics: a list of small integers is fine for
            # PHALP's get_human_features, which only does `extra_data[p_]`.
            return list(range(n))

        # pred_bbox is (N, 4) in [x1, y1, x2, y2] (see PHALP.get_detections);
        # pred_masks is (N, H, W) bool -- used to assign faces to the right body.
        masks = pred_masks if pred_masks is not None and len(pred_masks) == n else None
        face_info = self.face_extractor.extract(image_frame, np.asarray(pred_bbox), masks=masks)
        # Defensive: never return fewer entries than detections.
        if len(face_info) < n:
            face_info += [FaceExtractor._zero_output(self.cfg.face.embedding_dim)
                          for _ in range(n - len(face_info))]
        return face_info
