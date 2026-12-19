"""Safeguards against face-to-body misassignment poisoning the memory banks.

1. ``StrictFaceExtractor``: geometric gate on top of PHALP++'s mask-coverage
   assignment -- the face centre must sit in the head zone of the body box
   (top ``head_zone`` fraction, horizontally inside) and the face height must
   be plausible for the body height (``size_ratio`` bounds).
2. ``exclusive_face_admission``: before the matched detections update their
   tracks, a face that matches another *co-visible* track's bank clearly
   better than its own track's bank is not admitted (its quality is zeroed
   for this frame).  This is the memory-side guard: whatever the detector
   geometry says, a face that looks like the person next to you is not yours.
"""
from __future__ import annotations

import logging
import os
import numpy as np
log = logging.getLogger(__name__)

from phalppp.paths import ADAFACE_DIR, INSIGHTFACE_ROOT
from phalppp.phalp.trackers.face_extractor import FaceExtractor


# CVLface model folders (Hugging Face repos minchul/<folder>) under $PHALPPP_CACHE/adaface
CVLFACE_PATHS = {"adaface": os.path.join(ADAFACE_DIR, "cvlface_adaface_ir101_webface12m"),
                 "kprpe12m": os.path.join(ADAFACE_DIR, "cvlface_adaface_vit_base_kprpe_webface12m"),
                 "kprpe4m": os.path.join(ADAFACE_DIR, "cvlface_adaface_vit_base_kprpe_webface4m")}


class CVLFaceRecognizer:
    """AdaFace IR-101 / KP-RPE ViT-B (CVLface, HF `minchul/*`) on ArcFace-aligned 112x112 crops: ``embed(bgr, kps5) -> 512-d``.

    RGB input, mean/std 0.5 (model card); KP-RPE also takes the 5 landmarks mapped into the aligned image in [0, 1] (its relative
    position encoding grid spans 0..1).  The CVLface repositories load their own top-level ``models`` package and read
    ``pretrained_model/model.pt`` relative to the working directory, hence the temporary chdir / sys.path entry below."""

    def __init__(self, name, device="cuda"):
        import os, sys, torch
        from transformers import AutoModel
        path = CVLFACE_PATHS[name]
        if not os.path.isfile(os.path.join(path, "pretrained_model", "model.pt")):
            raise FileNotFoundError(f"{path}: CVLface weights missing; run `python scripts/download_weights.py`")
        cwd = os.getcwd(); os.chdir(path); sys.path.insert(0, path)
        for k in [k for k in sys.modules if k == "models" or k.startswith("models.") or k == "wrapper"]:
            del sys.modules[k]                                  # every CVLface repo ships its own top-level `models` package
        try:
            self.model = AutoModel.from_pretrained(path, trust_remote_code=True).eval().to(device)
        finally:
            os.chdir(cwd); sys.path.pop(0)
        op = sys.modules.get("rpe_index_cpp")                 # pure-torch relative-position path unless the compiled op supports this device
        if not (op is not None and (hasattr(op, "forward_gpu") or device == "cpu")):
            for mname, mod in list(sys.modules.items()):
                if mname.endswith("kprpe_shared") and hasattr(mod, "RPEIndexFunction"):
                    mod.RPEIndexFunction = None
        self.name, self.device, self.kprpe = name, device, name.startswith("kprpe")

    def embed(self, bgr, kps):
        import cv2, torch
        from insightface.utils import face_align
        kps = np.asarray(kps, np.float32).reshape(5, 2)
        M = face_align.estimate_norm(kps, 112)
        a = cv2.warpAffine(bgr, M, (112, 112), borderValue=0.0)[..., ::-1]
        x = torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None].float().to(self.device) / 255.0
        with torch.no_grad():
            if self.kprpe:
                k = (kps @ M[:, :2].T + M[:, 2]) / 112.0
                e = self.model((x - 0.5) / 0.5, torch.from_numpy(k.astype(np.float32))[None].to(self.device))
            else:
                e = self.model((x - 0.5) / 0.5)
        e = (e[0] if isinstance(e, (tuple, list)) else e).reshape(-1).float().cpu().numpy().astype(np.float32)
        return e


class StrictFaceExtractor(FaceExtractor):
    def __init__(self, face_cfg, device=None, head_zone=0.45, size_ratio=(0.06, 0.6), mask_min_coverage=None, recognizer="insightface"):
        super().__init__(face_cfg, device=device)
        self.head_zone = float(head_zone)
        self.size_ratio = tuple(size_ratio)
        if mask_min_coverage is not None:
            self.cfg.mask_min_coverage = float(mask_min_coverage)
        self.recognizer_name = str(recognizer or "insightface")
        self._recog = None

    def _detect_in_crop(self, body_crop, idx, origin=None):
        faces = super()._detect_in_crop(body_crop, idx, origin)
        if self.recognizer_name != "insightface" and faces:
            if self._recog is None:
                dev = "cuda" if self._ctx_id >= 0 else "cpu"
                self._recog = CVLFaceRecognizer(self.recognizer_name, device=dev)
                log.info("Face recogniser swapped to %s (%s); InsightFace %s keeps detection + landmarks", self.recognizer_name, dev, self.cfg.model_name)
            for f in faces:
                kps = getattr(f, "kps", None)
                if kps is not None and np.asarray(kps).shape == (5, 2):
                    f.embedding = self._recog.embed(body_crop, kps)      # Face.normed_embedding is derived from .embedding
        return faces

    def _lazy_load(self):
        """Same as the base loader, but the ONNX CUDA provider gets a bounded arena (no 'grab everything' allocation that fails
        when the GPU is shared) and a CPU fallback instead of killing the run at frame 0."""
        if getattr(self, "_app", None) is not None:
            return
        from insightface.app import FaceAnalysis
        allowed = getattr(self.cfg, "allowed_modules", None); allowed = list(allowed) if allowed else None
        det = int(self.cfg.det_size); th = float(self.cfg.det_thresh)
        cuda_opts = {"device_id": max(0, int(self._ctx_id)), "arena_extend_strategy": "kSameAsRequested", "gpu_mem_limit": int(1.5 * 1024 ** 3)}
        attempts = ([(["CUDAExecutionProvider", "CPUExecutionProvider"], [cuda_opts, {}], self._ctx_id)] if self._ctx_id >= 0 else []) + [(["CPUExecutionProvider"], [{}], -1)]
        last = None
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = int(os.environ.get("ORT_INTRA_THREADS", "2")); so.inter_op_num_threads = 1   # many trackers share the CPU
        for providers, opts, ctx in attempts:
            try:
                app = FaceAnalysis(name=self.cfg.model_name, root=INSIGHTFACE_ROOT, allowed_modules=allowed, providers=providers,
                                   provider_options=opts, sess_options=so)
                app.prepare(ctx_id=ctx, det_size=(det, det), det_thresh=th)
                self._app = app
                sess = getattr(getattr(app, "det_model", None), "session", None)
                used = sess.get_providers()[0] if sess is not None else providers[0]      # what ONNX Runtime really uses
                log.info("StrictFaceExtractor ready (model=%s, providers=%s, arena<=1.5GB)", self.cfg.model_name, used)
                if providers[0] == "CUDAExecutionProvider" and used != providers[0]:
                    log.warning("face detection runs on %s, not on the GPU: onnxruntime has no usable CUDA provider. The CPU package "
                                "'onnxruntime' (a dependency of insightface) shadows 'onnxruntime-gpu'; see README.md, 'Installation'.", used)
                return
            except Exception as e:                      # ONNX CUDA initialisation failed (shared GPU): fall back
                last = e; log.warning("face model init failed with %s (%s); trying the next provider", providers[0], str(e)[:120])
        raise last

    def _candidate(self, rec, body, body_box, mask, min_cov):
        bx1, by1, bx2, by2 = [float(v) for v in body_box]
        bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
        fx1, fy1, fx2, fy2 = [float(v) for v in rec["bbox"]]
        cx, cy = 0.5 * (fx1 + fx2), 0.5 * (fy1 + fy2)
        if not (bx1 <= cx <= bx2) or (cy - by1) / bh > self.head_zone:
            return None                                   # not where this body's head can be
        r = (fy2 - fy1) / bh
        if r < self.size_ratio[0] or r > self.size_ratio[1]:
            return None                                   # face size implausible for this body
        return super()._candidate(rec, body, body_box, mask, min_cov)


def exclusive_face_admission(tracker, detections, matches, margin=0.15, min_sim=0.35):
    """Zero the face quality of matched detections whose face fits another co-visible track better.

    ``matches``: list of (track_idx, det_idx) accepted this frame.  Returns the
    number of faces vetoed.  Must run before the tracks are updated.
    """
    vetoed = 0
    banks = {}
    for ti, di in matches:
        t = tracker.tracks[ti]
        if t.memory is not None and t.memory.has_face():
            banks[ti] = t.memory
    if len(banks) < 1:
        return 0
    for ti, di in matches:
        dd = detections[di].detection_data
        ed = dd.get("extra_data")
        if not isinstance(ed, dict) or float(ed.get("face_quality", 0.0) or 0.0) <= 0.0:
            continue
        emb = np.asarray(ed.get("face_emb"), np.float32).reshape(-1)
        if emb.size == 0 or np.linalg.norm(emb) < 1e-3:
            continue
        own = float(np.max(banks[ti].face_all_sims(emb))) if ti in banks else -1.0
        best_other = -1.0
        for tj, bank in banks.items():
            if tj == ti:
                continue
            best_other = max(best_other, float(np.max(bank.face_all_sims(emb))))
        if best_other >= min_sim and best_other - own >= margin:
            ed["face_quality"] = 0.0                      # keep the detection, drop the face for admission
            vetoed += 1
    return vetoed
