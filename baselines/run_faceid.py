"""FaceID-only baseline: identity comes ONLY from face recognition (no motion model, no body appearance).

    python -m baselines.run_faceid --source <mp4 | image dir> --out <dir> [--start-frame s] [--end-frame e] [--tau 0.40]

Components (the same as in PHALP++, runs in the PHALP++ environment):
* person detections: YOLO11x-seg (conf 0.3, imgsz 1024, ``model.predict`` with retina_masks=True, no tracker).
* faces: ``phalppp.tracker.face_guard.StrictFaceExtractor`` with PHALP++'s face configuration: InsightFace antelopev2
  (RetinaFace detection + 5 landmarks, crop mode, det_size 640), AdaFace IR-101 WebFace12M recogniser, head-zone gate 0.45,
  size ratio [0.06, 0.60], mask-coverage face-to-body assignment, quality = detection score x size x frontalness.
  The extractor is handed the RGB frame (it converts to BGR internally), i.e. InsightFace sees BGR (= ``facefix.bgr_input``).

Algorithm (online face-identity clustering):
* A gallery of identities, each with a bank of up to ``--bank-size`` (30) L2-normalised face embeddings (+ their qualities).
* Each frame, person boxes with a usable face (quality >= ``--q-th`` 0.10, PHALP++ ``face.quality_threshold``) are scored
  against every identity: similarity = mean of the top-3 cosines between the face and the identity's bank.  Hungarian
  assignment with acceptance cosine >= ``--tau`` (0.40 = PHALP++ ``memory.reid_face_sim_threshold``).  A matched face joins its
  identity's bank unless it is a near-duplicate (cosine > 0.9); the bank keeps the 30 highest-quality faces.  Unmatched usable
  faces start a new identity.
* Boxes WITHOUT a usable face are not output, except one-frame continuity: a box overlapping (IoU >= 0.5) a box that carried
  identity k in the previous frame keeps k (greedy by IoU, k not already used; the bank is not updated).
* Identities are never deleted.  Online; frames are streamed.
"""
import logging
import time

import numpy as np

from ._common import contract_args, default_yolo, frame_iter, write_results


def iou_matrix(a, b):
    a = np.asarray(a, np.float32).reshape(-1, 4); b = np.asarray(b, np.float32).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), np.float32)
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / np.maximum(ar(a)[:, None] + ar(b)[None, :] - inter, 1e-6)


class Identity:
    def __init__(self, emb, q, bank_size, dup_th):
        self.E = emb[None].copy(); self.Q = np.array([q], np.float32); self.bank_size, self.dup_th = bank_size, dup_th

    def sim(self, emb, topk=3):
        s = self.E @ emb
        return float(np.mean(np.sort(s)[-topk:]))

    def add(self, emb, q):
        if float(np.max(self.E @ emb)) > self.dup_th:
            return
        self.E = np.vstack([self.E, emb[None]]); self.Q = np.append(self.Q, np.float32(q))
        if len(self.Q) > self.bank_size:
            keep = np.argsort(-self.Q, kind="stable")[: self.bank_size]
            self.E, self.Q = self.E[keep], self.Q[keep]


def main(argv=None):
    ap = contract_args(__doc__)
    ap.add_argument("--tau", type=float, default=0.40, help="face acceptance cosine (PHALP++ memory.reid_face_sim_threshold)")
    ap.add_argument("--q-th", type=float, default=0.10, help="usable-face quality (PHALP++ face.quality_threshold)")
    ap.add_argument("--bank-size", type=int, default=30); ap.add_argument("--dup-th", type=float, default=0.9)
    ap.add_argument("--carry-iou", type=float, default=0.5, help="one-frame continuity IoU for faceless boxes")
    ap.add_argument("--weights", default=None, help="YOLO weights (default: $PHALPPP_CACHE/yolo/yolo11x-seg.pt)")
    ap.add_argument("--imgsz", type=int, default=1024); ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--face-model", default="antelopev2"); ap.add_argument("--recognizer", default="adaface")
    ap.add_argument("--head-zone", type=float, default=0.45)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    import cv2
    from scipy.optimize import linear_sum_assignment
    from ultralytics import YOLO
    from phalppp.phalp.configs.base import FaceConfig
    from phalppp.tracker.face_guard import StrictFaceExtractor

    fcfg = FaceConfig(); fcfg.enabled = True; fcfg.model_name = a.face_model
    face = StrictFaceExtractor(fcfg, device="cuda", head_zone=a.head_zone, size_ratio=(0.06, 0.60), recognizer=a.recognizer)
    model = YOLO(a.weights or default_yolo())

    gallery, out = [], {}
    prev_boxes, prev_ids = np.zeros((0, 4), np.float32), []
    t0 = time.time(); n = n_face = n_carry = 0
    for key, img in frame_iter(a.source, a.start_frame, a.end_frame):
        H, W = img.shape[:2]
        r = model.predict(img, imgsz=a.imgsz, conf=a.conf, classes=[0], verbose=False, retina_masks=True)[0]
        boxes = r.boxes.xyxy.cpu().numpy().astype(np.float32) if r.boxes is not None and len(r.boxes) else np.zeros((0, 4), np.float32)
        masks = None
        if len(boxes) and r.masks is not None:
            m = r.masks.data.cpu().numpy() > 0.5
            if m.shape[1:] != (H, W):
                m = np.stack([cv2.resize(x.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 for x in m])
            masks = list(m)
        ids = [None] * len(boxes)
        if len(boxes):
            finfo = face.extract(np.ascontiguousarray(img[:, :, ::-1]), boxes, masks=masks)   # RGB in -> extractor makes BGR
            usable = [i for i, f in enumerate(finfo) if float(f.get("face_quality", 0.0)) >= a.q_th]
            embs = {}
            for i in usable:
                e = np.asarray(finfo[i]["face_emb"], np.float32).reshape(-1); nrm = float(np.linalg.norm(e))
                if nrm > 1e-6 and np.isfinite(e).all():
                    embs[i] = e / nrm
            usable = [i for i in usable if i in embs]
            n_face += len(usable)
            matched = set()
            if usable and gallery:
                S = np.array([[g.sim(embs[i]) for g in gallery] for i in usable], np.float32)
                ri, ci = linear_sum_assignment(-S)
                for r_, c_ in zip(ri, ci):
                    if S[r_, c_] >= a.tau:
                        i = usable[r_]; ids[i] = c_ + 1; matched.add(i)
                        gallery[c_].add(embs[i], float(finfo[i]["face_quality"]))
            for i in usable:
                if i not in matched:
                    gallery.append(Identity(embs[i], float(finfo[i]["face_quality"]), a.bank_size, a.dup_th)); ids[i] = len(gallery)
            free = [i for i in range(len(boxes)) if ids[i] is None]            # one-frame continuity for faceless boxes
            if free and len(prev_ids):
                used = {k for k in ids if k is not None}
                M = iou_matrix(boxes[free], prev_boxes)
                pairs = sorted(((M[x, y], x, y) for x in range(len(free)) for y in range(len(prev_ids)) if M[x, y] >= a.carry_iou), reverse=True)
                taken_prev = set()
                for _, x, y in pairs:
                    i, k = free[x], prev_ids[y]
                    if ids[i] is not None or y in taken_prev or k in used:
                        continue
                    ids[i] = k; used.add(k); taken_prev.add(y); n_carry += 1
        keep = [i for i in range(len(boxes)) if ids[i] is not None]
        prev_boxes = boxes[keep] if keep else np.zeros((0, 4), np.float32); prev_ids = [ids[i] for i in keep]
        out[key] = {"tracked_ids": [int(ids[i]) for i in keep],
                    "tracked_bbox": [[float(boxes[i, 0]), float(boxes[i, 1]), float(boxes[i, 2] - boxes[i, 0]), float(boxes[i, 3] - boxes[i, 1])] for i in keep],
                    "frame_path": key}
        n += 1
        if n % 500 == 0:
            print(f"[faceid] {n} frames, {len(gallery)} identities, {(time.time() - t0) / n:.3f} s/frame", flush=True)
    write_results(a.out, a.source, out, f"faceid(tau={a.tau})", t0, f", {n_face} usable faces, {n_carry} carried boxes")


if __name__ == "__main__":
    main()
