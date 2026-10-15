"""PHALP++ tracker: PHALP++ (face identity, quality-aware memory bank, shot-aware association) with swappable components.

``PHALPPP`` subclasses the vendored ``PHALPPlus`` and replaces
* the person detector (``detector.*``: YOLO11-seg or PHALP's ViTDet-H),
* the shot-boundary detector (``shots.*``: TransNetV2 or PySceneDetect),
* face handling (``facefix.*``: BGR fix, strict face-to-body gate, AdaFace recogniser, exclusive bank admission),
* the memory-bank body appearance (``appearance.*``: CLIP-ReID instead of HMAR's texture code),
* the tracker (``assoc.*``, ``memx.*``, ``armem.*``: cut ratio test, track-aware initialisation, learned memory reader).
3-D pose, location and texture come from PHALP's HMAR exactly as in PHALP / PHALP++.
"""
from __future__ import annotations

import os

import numpy as np

from phalppp.phalp.external.deep_sort_ import nn_matching
from phalppp.phalp.trackers.PHALPPlus import PHALPPlus
from phalppp.phalp.utils import get_pylogger

from .appearance import DEFAULT_TAU_APPE, build_appearance
from .detectors import build_detector
from .face_guard import StrictFaceExtractor
from .memory_patch import LearnedTracker
from .shots import TransNetV2Cuts, pyscenedetect_cuts

log = get_pylogger(__name__)


class PHALPPP(PHALPPlus):

    def __init__(self, cfg):
        a = cfg.appearance
        if str(a.name) != "hmar" and a.tau_appe is not None:
            log.info("PHALPPP: memory.appe_sim_threshold %.2f -> %.2f for appearance=%s",
                     cfg.memory.appe_sim_threshold, a.tau_appe, a.name)
            cfg.memory.appe_sim_threshold = float(a.tau_appe)
        elif str(a.name) != "hmar" and a.tau_appe is None:
            cfg.memory.appe_sim_threshold = float(DEFAULT_TAU_APPE.get(str(a.name), 0.70))
            log.info("PHALPPP: memory.appe_sim_threshold -> %.2f (default for appearance=%s)", cfg.memory.appe_sim_threshold, a.name)
        if str(a.name) != "hmar":
            cfg.memory.reid_appe_sim_threshold = max(float(cfg.memory.reid_appe_sim_threshold), float(cfg.memory.appe_sim_threshold))
        super().__init__(cfg)
        ff = cfg.facefix
        recog = str(getattr(ff, "recognizer", "insightface") or "insightface")
        if self.face_extractor is not None and (float(ff.head_zone) > 0 or ff.mask_min_coverage is not None or recog != "insightface"):
            log.info("Strict face-to-body assignment: head_zone=%.2f size_ratio=[%.2f,%.2f] mask_min_coverage=%s recognizer=%s",
                     ff.head_zone, ff.size_ratio_min, ff.size_ratio_max, ff.mask_min_coverage, recog)
            self.face_extractor = StrictFaceExtractor(cfg.face, device=cfg.device, head_zone=float(ff.head_zone) or 1.0,
                                                      size_ratio=(float(ff.size_ratio_min), float(ff.size_ratio_max)),
                                                      mask_min_coverage=ff.mask_min_coverage, recognizer=recog)
        self.mem_appearance = None
        self._use_mem_appe = False
        if str(a.name) != "hmar" or bool(cfg.assoc.setup_memory):
            name = str(a.name) if str(a.name) != "hmar" else "clip_b16"
            log.info("Loading image embedding %s (memory-bank appearance=%s, camera-set-up memory=%s)", name, a.name, cfg.assoc.setup_memory)
            self.mem_appearance = build_appearance(name, device=str(cfg.device))
            self._use_mem_appe = str(a.name) != "hmar"

    def track(self):
        try:
            return super().track()
        finally:
            tr = getattr(self, "tracker", None)
            if tr is not None and getattr(tr, "collector", None) is not None:
                stats = tr.finish()
                log.info("Learned-association pairs written: %s", stats)

    # --------------------------------------------------- memory appearance
    def setup_deepsort(self):
        log.info("Setting up DeepSort (memory-bank appearance aware tracker)...")
        metric = nn_matching.NearestNeighborDistanceMetric(self.cfg, self.cfg.phalp.hungarian_th, self.cfg.phalp.past_lookback)
        cls = LearnedTracker
        if getattr(self.cfg, "armem", None) is not None and self.cfg.armem.model:      # learned memory reader (phalppp/armem)
            from phalppp.armem.online import build_tracker_classes
            cls = build_tracker_classes()[1]
        self.tracker = cls(self.cfg, metric, max_age=self.cfg.phalp.max_age_track,
                           n_init=self.cfg.phalp.n_init, phalp_tracker=self, dims=[4096, 4096, 99])

    def get_human_features(self, image, *args, **kwargs):
        # camera-set-up memory: one global frame embedding at every shot frame (and the first frame)
        if self.mem_appearance is not None and bool(self.cfg.assoc.setup_memory) and \
                (int(self.cfg.phalp.shot) == 1 or getattr(self.tracker, "_cur", {}).get("emb") is None):
            H, W = image.shape[:2]
            self.tracker._pending_frame_embedding = self.mem_appearance(image, np.array([[0, 0, W, H]], np.float32))[0]
        dets = super().get_human_features(image, *args, **kwargs)
        if self.mem_appearance is not None and dets:
            boxes = np.array([[d.detection_data["bbox"][0], d.detection_data["bbox"][1],
                               d.detection_data["bbox"][0] + d.detection_data["bbox"][2],
                               d.detection_data["bbox"][1] + d.detection_data["bbox"][3]] for d in dets], np.float32)
            emb = self.mem_appearance(image, boxes)
            for d, e in zip(dets, emb):
                d.detection_data["setup_appe"] = e            # used only by the camera-set-up prior
                if self._use_mem_appe:
                    d.detection_data["appe_mem"] = e          # memory-bank appearance (appearance.name != hmar)
                ed = d.detection_data.get("extra_data")
                if isinstance(ed, dict) and self._use_mem_appe:   # extra_data is written to the output pkl; appe_mem alone is not
                    ed["appe_mem"] = e
        return dets

    # ----------------------------------------------------------- detector
    def setup_detectron2(self):
        d = self.cfg.detector
        self.person_detector = build_detector(d, device=str(self.cfg.device))
        log.info("Loaded person detector: %s (score_th=%.2f, imgsz=%d)", d.name, self.person_detector.score_th, d.imgsz)
        self._low_tier = getattr(d, "low_score_th", None) is not None and hasattr(self.person_detector, "detect_tiers")
        if self._low_tier:        # the base tracker splits detections by conf at phalp.low_th_c (high) / phalp.byte_low_th (low)
            self.cfg.phalp.byte_low_th = float(d.low_score_th); self.cfg.phalp.low_th_c = float(self.person_detector.score_th)
            log.info("Low-score detection tier on: [%.2f, %.2f) -> rescue pass only (no births / banks / faces)", float(d.low_score_th), float(self.person_detector.score_th))
        self.detector_x = None          # GT-box Mask R-CNN, loaded lazily by the base class if ever needed

    def get_detections(self, image, frame_name, t_, additional_data=None, measurments=None):
        if additional_data and frame_name in additional_data:   # GT-box mode: keep PHALP's path
            return super().get_detections(image, frame_name, t_, additional_data, measurments)
        if getattr(self, "_low_tier", False):
            boxes, scores, masks, _tier = self.person_detector.detect_tiers(image)     # tier 1 rows carry conf < phalp.low_th_c
        else:
            boxes, scores, masks = self.person_detector(image)
        n = len(scores)
        return (boxes, boxes, masks, scores, np.zeros(n, dtype=np.int64),
                [1 for _ in range(n)], [[] for _ in range(n)])

    # --------------------------------------------------------------- shots
    def get_list_of_shots(self, list_of_frames):
        if not self.cfg.detect_shots or len(list_of_frames) == 0:
            return []
        name = str(self.cfg.shots.name)
        if name == "none":
            cuts = []
        elif name == "pyscenedetect_adaptive":
            tmp = os.path.join(self.cfg.video.output_dir, "_TMP", f"{self.cfg.video_seq}_shots.mp4")
            cuts = pyscenedetect_cuts(list_of_frames, self.io_manager.read_frame, tmp)
        elif name == "transnetv2":
            tn = TransNetV2Cuts(threshold=float(self.cfg.shots.transnet_th), device=str(self.cfg.device))
            lo = float(getattr(getattr(self.cfg, "memx", None), "soft_cut_lo", 0.0) or 0.0)
            if lo > 0:                                   # memx.soft_cut_*: keep the boundary probabilities for the soft cuts
                p = tn.predict_frames(list_of_frames, self.io_manager.read_frame)
                scenes = tn.model.predictions_to_scenes(p, threshold=tn.threshold)
                cuts = [int(sc[0]) for sc in scenes[1:]]; cuts = [c for c in cuts if 0 < c < len(list_of_frames)]
                hi = float(self.cfg.memx.soft_cut_hi); hard = set(cuts)
                soft = {int(i) for i in np.where((p >= lo) & (p < hi))[0] if 0 < int(i) < len(list_of_frames) and int(i) not in hard}
                self.tracker.soft_cut_frames = soft
                log.info("Soft cuts (p in [%.2f, %.2f)): %d frame%s%s", lo, hi, len(soft), "" if len(soft) == 1 else "s",
                         (" at " + ", ".join(map(str, sorted(soft)[:20]))) if soft else "")
            else:
                cuts = tn(list_of_frames, self.io_manager.read_frame)
        else:
            raise ValueError(f"unknown shots.name={name!r}")
        log.info("Shot detector %s: %d cut%s%s", name, len(cuts), "" if len(cuts) == 1 else "s",
                 (" at frames " + ", ".join(map(str, cuts))) if cuts else "")
        return cuts

    # ---------------------------------------------------------------- face
    def run_additional_models(self, image_frame, pred_bbox, pred_masks, pred_scores, pred_classes, frame_name, t_, measurments, gt_tids, gt_annots):
        # PHALP frames are BGR (cv2).  The base FaceExtractor believes they are RGB and
        # swaps channels; feeding it the reversed frame makes InsightFace see true BGR.
        if self.face_extractor is not None and bool(self.cfg.facefix.bgr_input):
            image_frame = np.ascontiguousarray(image_frame[:, :, ::-1])
        n = len(pred_scores)
        hi = np.asarray(pred_scores, np.float32) >= float(self.cfg.phalp.low_th_c) if (getattr(self, "_low_tier", False) and n) else None
        if hi is None or hi.all() or self.face_extractor is None:
            return super().run_additional_models(image_frame, pred_bbox, pred_masks, pred_scores, pred_classes, frame_name, t_, measurments, gt_tids, gt_annots)
        # low-score tier: faces only for the high tier; low-score boxes get the zero face record (never admitted to a bank)
        from phalppp.phalp.trackers.face_extractor import FaceExtractor
        idx = np.where(hi)[0]; sub = lambda a: (None if a is None else (np.asarray(a)[idx] if not isinstance(a, list) else [a[i] for i in idx]))
        out_hi = super().run_additional_models(image_frame, sub(pred_bbox), sub(pred_masks) if pred_masks is not None and len(pred_masks) == n else None,
                                               sub(pred_scores), sub(pred_classes), frame_name, t_, measurments, sub(gt_tids), sub(gt_annots)) if len(idx) else []
        out, k = [], 0
        for i in range(n):
            if hi[i]:
                out.append(out_hi[k]); k += 1
            else:
                out.append(FaceExtractor._zero_output(self.cfg.face.embedding_dim))
        return out
