"""Learned association head for PHALP++ (CAMELTrack-style, frozen cues, trained in minutes).

Three small scorers replace the hand-set costs/thresholds at PHALP++'s decision points,
while the matching machinery (Hungarian intra-shot, similarity-priority greedy at cuts
and in re-identification, young-track absorption) stays exactly as in PHALP++:

  stage "intra":  P(same | PHALP raw cost components, face, box geometry, time since update)
  stage "mem":    P(same | face-bank sims, appearance-bank sim, quality, gap, set-up prior)  -- cuts and re-id
  stage "merge":  P(same | bank-to-bank sims, ages)                                          -- young-track absorption

Two modes, both wired through ``LearnedTracker`` (memory_patch.py):
  * collect: run the unchanged PHALP++ decisions on clips with ground truth, log every
    candidate pair's features with its label (same / different identity, from GT), save.
  * score:   load the trained scorers and replace the costs by -log P with per-stage
    acceptance probabilities.
"""
from __future__ import annotations

import json
import os
import pickle
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import numpy as np

INTRA_FEATS = ["texture", "pose", "loc", "n_log", "c_xy", "c_nlog", "base_cost", "face_sim", "face_q", "det_conf",
               "tsu", "iou_last", "size_ratio", "dist_norm", "n_dets", "n_tracks"]
MEM_FEATS = ["face_max", "face_top3", "face_q", "n_faces", "appe_max", "n_appe", "gap", "det_conf", "iou_last",
             "setup_iou", "setup_appe", "track_hits", "is_retired", "is_dormant", "is_cut", "n_dets", "n_cands"]
MERGE_FEATS = ["bank_sim", "bank_sim_max", "n_faces_y", "n_faces_o", "appe_sim", "gap", "young_age", "old_hits", "old_retired"]
FEATS = {"intra": INTRA_FEATS, "mem": MEM_FEATS, "merge": MERGE_FEATS}
INF = 1e8


# --------------------------------------------------------------------------- ground truth
class GTOracle:
    """Ground-truth identity lookups for a clip (training-data generation only)."""

    def __init__(self, gt_pkl: str, iob_th: float = 0.5):
        class _C(pickle.Unpickler):
            def find_class(self, m, n):
                if m.startswith("numpy._core"):
                    m = "numpy.core" + m[len("numpy._core"):]
                return super().find_class(m, n)
        raw = _C(open(gt_pkl, "rb")).load()
        self.gt = {os.path.basename(k): (np.asarray(v["gt_bbox"], np.float64).reshape(-1, 4), [int(i) for i in v["extra_data"]["gt_track_id"]])
                   for k, v in raw.items()}
        self.iob_th = iob_th
        self.track_votes: Dict[int, Counter] = defaultdict(Counter)

    def det_gt(self, frame_name, bbox_xywh) -> Optional[int]:
        g = self.gt.get(os.path.basename(str(frame_name)))
        if g is None or len(g[0]) == 0:
            return None
        gb, gids = g; b = np.asarray(bbox_xywh, np.float64)
        iw = np.clip(np.minimum(gb[:, 0] + gb[:, 2], b[0] + b[2]) - np.maximum(gb[:, 0], b[0]), 0, None)
        ih = np.clip(np.minimum(gb[:, 1] + gb[:, 3], b[1] + b[3]) - np.maximum(gb[:, 1], b[1]), 0, None)
        iob = iw * ih / np.maximum(1e-6, gb[:, 2] * gb[:, 3])
        inside = np.where(iob >= self.iob_th)[0]
        return int(gids[inside[0]]) if len(inside) == 1 else None

    def vote(self, track_id, gid):
        if gid is not None:
            self.track_votes[int(track_id)][gid] += 1

    def track_gt(self, track_id) -> Optional[int]:
        c = self.track_votes.get(int(track_id))
        if not c:
            return None
        gid, n = c.most_common(1)[0]
        return gid if n >= 3 and n / sum(c.values()) >= 0.7 else None

    def rename(self, old, new):
        if int(old) in self.track_votes:
            self.track_votes[int(new)].update(self.track_votes.pop(int(old)))


def pair_label(gt_track, gt_det):
    if gt_track is None or gt_det is None:
        return -1
    return int(gt_track == gt_det)


# --------------------------------------------------------------------------- collector
class PairCollector:
    def __init__(self, path: str, clip: str):
        self.path, self.clip = path, clip
        self.rows = {s: [] for s in FEATS}
        self.labels = {s: [] for s in FEATS}
        self.meta = {s: [] for s in FEATS}
        self.groups = {s: [] for s in FEATS}; self._gid = {}
        self.frames = {s: [] for s in FEATS}      # frame index of every pair: rows of one frame form one decision matrix

    def add(self, stage, feats: dict, label: int, meta=None):
        self.rows[stage].append([float(feats.get(k, 0.0)) for k in FEATS[stage]])
        self.labels[stage].append(int(label)); self.meta[stage].append(meta)
        # group = all candidates scored together for one decision (same frame, same track row / young track)
        self.groups[stage].append(self._gid.setdefault((stage, meta), len(self._gid)) if meta is not None else -1)
        self.frames[stage].append(int(meta[0]) if isinstance(meta, tuple) and len(meta) else -1)

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        np.savez_compressed(self.path, clip=self.clip,
                            **{f"X_{s}": np.asarray(self.rows[s], np.float32).reshape(-1, len(FEATS[s])) for s in FEATS},
                            **{f"y_{s}": np.asarray(self.labels[s], np.int64) for s in FEATS},
                            **{f"g_{s}": np.asarray(self.groups[s], np.int64) for s in FEATS},
                            **{f"t_{s}": np.asarray(self.frames[s], np.int64) for s in FEATS})
        return {s: (len(self.labels[s]), int(sum(1 for l in self.labels[s] if l == 1)), int(sum(1 for l in self.labels[s] if l == 0))) for s in FEATS}


# --------------------------------------------------------------------------- scorer
class MLP:
    """Tiny numpy MLP (weights trained in harness/train_assoc.py); CPU inference is microseconds."""

    def __init__(self, params: dict):
        self.mu = np.asarray(params["mu"], np.float32); self.sd = np.asarray(params["sd"], np.float32)
        self.W = [np.asarray(w, np.float32) for w in params["W"]]; self.b = [np.asarray(b, np.float32) for b in params["b"]]

    def logit(self, X: np.ndarray) -> np.ndarray:
        h = (np.asarray(X, np.float32).reshape(-1, len(self.mu)) - self.mu) / self.sd
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0.0)
        return h.reshape(-1)

    def prob(self, X: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logit(X)))


class GBDT:
    """sklearn HistGradientBoosting classifier exported by harness/train_assoc.py --model gbdt."""

    def __init__(self, params: dict, base_dir: str):
        import joblib
        self.model = joblib.load(os.path.join(base_dir, params["path"])); self.n_feats = int(params["n_feats"])

    def logit(self, X):
        return np.asarray(self.model.decision_function(np.asarray(X, np.float32).reshape(-1, self.n_feats)), np.float32).reshape(-1)

    def prob(self, X):
        return 1.0 / (1.0 + np.exp(-self.logit(X)))


def row_softmax(logits: np.ndarray, null_logit: float) -> np.ndarray:
    """(n, m) candidate logits -> P(candidate j is the match | row i), with a 'no match' option per row."""
    if logits.size == 0:
        return logits
    z = np.concatenate([logits, np.full((logits.shape[0], 1), null_logit, np.float32)], axis=1)
    z = z - z.max(axis=1, keepdims=True); e = np.exp(z)
    return (e / e.sum(axis=1, keepdims=True))[:, :-1]


def matrix_softmax(logits: np.ndarray, null_row: float, null_col: float) -> np.ndarray:
    """Dual softmax over a decision matrix (rows = tracks, cols = detections), each side with its own 'no match' logit:
    P(i,j) = P_row(j | i) * P_col(i | j).  High only when track i and detection j prefer each other (SuperGlue-style)."""
    logits = np.asarray(logits, np.float32)
    if logits.size == 0:
        return logits
    return row_softmax(logits, null_row) * row_softmax(np.ascontiguousarray(logits.T), null_col).T


def frame_matrices(X: np.ndarray, y: np.ndarray, g: np.ndarray, t: Optional[np.ndarray], stage: str) -> List[np.ndarray]:
    """Index matrices (rows = decision groups of one frame, cols = their candidates) for matrix-level training.

    Uses the saved frame ids ``t`` when present; older intra-shot pair files (no ``t``) are reconstructed from the group order:
    consecutive groups with the same (n_dets, n_tracks, det_conf tuple, face_q tuple) belong to one frame.  Frames whose groups do
    not all see the same candidates are dropped."""
    g = np.asarray(g); n = len(g)
    if n == 0:
        return []
    if (g < 0).all():
        return _frames_without_groups(X, stage)
    starts = np.r_[0, np.where(np.diff(g) != 0)[0] + 1, n]
    members = [np.arange(s, e) for s, e in zip(starts[:-1], starts[1:]) if g[s] >= 0]
    frames = []
    if t is not None and len(t) == n and (np.asarray(t) >= 0).any():
        t = np.asarray(t); cur_t, cur = None, []
        for m in members:
            if t[m[0]] != cur_t:
                if cur:
                    frames.append(cur)
                cur, cur_t = [], t[m[0]]
            cur.append(m)
        if cur:
            frames.append(cur)
    elif stage == "intra":
        fi = {k: i for i, k in enumerate(INTRA_FEATS)}; cur_key, cur = None, []
        for m in members:
            key = (int(round(X[m[0], fi["n_dets"]] * 1000)), int(round(X[m[0], fi["n_tracks"]] * 1000)),
                   tuple(np.round(X[m, fi["det_conf"]], 5)), tuple(np.round(X[m, fi["face_q"]], 5)))
            if key != cur_key:
                if cur:
                    frames.append(cur)
                cur, cur_key = [], key
            cur.append(m)
        if cur:
            frames.append(cur)
    else:
        return []
    return [np.stack(fr) for fr in frames if all(len(m) == len(fr[0]) for m in fr)]


def _frames_without_groups(X: np.ndarray, stage: str) -> List[np.ndarray]:
    """Rows/frames of an intra-shot pair file written before group ids existed.  The collector appends pairs frame -> track row ->
    detection, so within a frame the per-detection features (det_conf, face_q) repeat with the period = number of labelled detections
    and (n_dets, n_tracks, tsu-per-row) are constant.  Validated on MICKEY_s16: 1,244 of 1,246 reconstructed frames equal the true groups."""
    if stage != "intra" or len(X) == 0:
        return []
    fi = {k: i for i, k in enumerate(INTRA_FEATS)}; n = len(X)
    dc = np.round(X[:, fi["det_conf"]], 5); fq = np.round(X[:, fi["face_q"]], 5); nd = X[:, fi["n_dets"]]; nt = X[:, fi["n_tracks"]]; tsu = X[:, fi["tsu"]]
    frames, i = [], 0
    while i < n:
        m = 1
        while i + m < n and not (dc[i + m] == dc[i] and fq[i + m] == fq[i]) and nd[i + m] == nd[i] and nt[i + m] == nt[i]:
            m += 1
        pat = (tuple(dc[i:i + m]), tuple(fq[i:i + m])); rows = []; j = i
        while j + m <= n and (tuple(dc[j:j + m]), tuple(fq[j:j + m])) == pat and nd[j] == nd[i] and nt[j] == nt[i] and (tsu[j:j + m] == tsu[j]).all():
            rows.append(np.arange(j, j + m)); j += m
        if not rows:
            rows = [np.arange(i, i + m)]; j = i + m
        frames.append(np.stack(rows)); i = j
    return frames


class LearnedScorer:
    def __init__(self, model_path: str):
        d = json.load(open(model_path)); base = os.path.dirname(os.path.abspath(model_path))
        self.models = {s: (GBDT(p, base) if p.get("type") == "gbdt" else MLP(p)) for s, p in d["models"].items()}
        self.mode = {s: p.get("mode", "bce") for s, p in d["models"].items()}            # bce: per pair; row: softmax over a row + null; matrix: dual softmax
        self.null_logit = {s: float(p.get("null_logit", 0.0)) for s, p in d["models"].items()}
        self.null_logit_col = {s: float(p.get("null_logit_col", 0.0)) for s, p in d["models"].items()}
        self.feats = d["feats"]
        self.thresholds = d.get("thresholds", {})   # out-of-fold F1-optimal acceptance probabilities per stage
        # optional monotone calibration of p fitted on out-of-fold predictions (train_assoc.py --calibrate isotonic): {"x": [...], "y": [...]}
        self.calib = {s: p.get("calib") for s, p in d["models"].items() if p.get("calib")}

    def calibrate(self, stage, p: np.ndarray) -> np.ndarray:
        c = self.calib.get(stage)
        if not c:
            return p
        return np.interp(p, np.asarray(c["x"], np.float64), np.asarray(c["y"], np.float64)).astype(np.float32)

    def prob_matrix(self, stage, rows: List[List[dict]]) -> np.ndarray:
        """rows[i][j] = feature dict of (row i, candidate j) -> (n, m) match probabilities under the stage's protocol."""
        n = len(rows); m = len(rows[0]) if n else 0
        if n == 0 or m == 0:
            return np.zeros((n, m), np.float32)
        X = np.asarray([[f.get(k, 0.0) for k in self.feats[stage]] for row in rows for f in row], np.float32)
        logit = self.models[stage].logit(X).reshape(n, m)
        if self.mode.get(stage) == "row":
            return row_softmax(logit, self.null_logit[stage])
        if self.mode.get(stage) == "matrix":
            return matrix_softmax(logit, self.null_logit[stage], self.null_logit_col[stage])
        return self.calibrate(stage, 1.0 / (1.0 + np.exp(-logit)))

    def prob(self, stage, feats_list: List[dict]) -> np.ndarray:
        if not feats_list:
            return np.zeros(0, np.float32)
        X = np.asarray([[float(f.get(k, 0.0)) for k in FEATS[stage]] for f in feats_list], np.float32)
        return self.calibrate(stage, self.models[stage].prob(X))


def cost_from_prob(p: np.ndarray, p_min: float) -> np.ndarray:
    c = -np.log(np.clip(p, 1e-6, 1.0))
    c[p < p_min] = INF
    return c


def shaped_cost(fixed: np.ndarray, p: np.ndarray, kind: str, k: float, gate: str, hungarian_th: float, p_min: float, p_clip: float = 0.02) -> np.ndarray:
    """Hand-set PHALP++ cost re-scaled by the learned scorer (assoc.gate = shape | odds).

    shape:  fixed * exp(-k (p - 0.5))        factor in [e^{-k/2}, e^{k/2}], neutral at p = 0.5
    odds:   fixed * ((1 - p) / p) ** k       Bayesian flavour: the learned odds multiply the hand-set likelihood-ratio-like cost
    Feasibility (``gate``): shaped (shaped cost <= hungarian_th) | fixed (hand-set cost <= hungarian_th) | learned (p >= p_min) | both
    | either (hand-set OR shaped cost <= hungarian_th: never loses a hand-set-feasible pair, rescues blown-up true continuations)
    | either_veto (either, and p >= p_min: the learned scorer may veto any pair).
    Infeasible pairs get INF (min_cost_matching clamps them past max_distance).
    """
    fixed = np.asarray(fixed, dtype=np.float64); p = np.asarray(p, dtype=np.float64).reshape(fixed.shape)
    if kind == "odds":
        pc = np.clip(p, p_clip, 1.0 - p_clip); fac = ((1.0 - pc) / pc) ** k
    else:
        fac = np.exp(-k * (p - 0.5))
    shaped = fixed * fac
    infeasible = {"shaped": shaped > hungarian_th, "fixed": fixed > hungarian_th, "learned": p < p_min,
                  "both": (fixed > hungarian_th) | (p < p_min), "either": (fixed > hungarian_th) & (shaped > hungarian_th),
                  "either_veto": ((fixed > hungarian_th) & (shaped > hungarian_th)) | (p < p_min)}[gate]      # either + learned veto
    if gate != "shaped":          # min_cost_matching rejects any cost above hungarian_th: keep the gate's feasible pairs matchable
        shaped = np.minimum(shaped, hungarian_th)
    return np.where(infeasible | ~np.isfinite(shaped), INF, shaped)


def assign_cost(cost: np.ndarray, max_distance: float, rule: str = "hungarian", levels: int = 3, order=None) -> List[tuple]:
    """(row, col) pairs for a cost matrix under an assignment rule; pairs above ``max_distance`` (or non-finite) are infeasible.

    hungarian            scipy linear_sum_assignment on the clamped matrix (identical to deep_sort min_cost_matching)
    greedy               similarity-priority greedy in global cost order
    track_iter           track-perspective iterative assignment: rows in ``order`` (default: cheapest feasible cost first) take
                         their cheapest free feasible detection; the feasibility threshold is relaxed over ``levels`` geometric
                         levels from max_distance/100 to max_distance (confident matches commit first)
    track_iter_conflict  as track_iter, but within a level a detection wanted by several tracks goes to the cheaper one
    """
    cost = np.asarray(cost, dtype=np.float64); n, m = cost.shape if cost.ndim == 2 else (0, 0)
    if n == 0 or m == 0:
        return []
    ok = np.isfinite(cost) & (cost <= max_distance)
    if rule == "hungarian":
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(np.where(ok, cost, max_distance + 1e-5))
        return [(int(i), int(j)) for i, j in zip(r, c) if ok[i, j]]
    if rule == "greedy":
        rows, cols = np.where(ok); out, ur, uc = [], set(), set()
        for k in np.argsort(cost[rows, cols], kind="stable"):
            i, j = int(rows[k]), int(cols[k])
            if i in ur or j in uc:
                continue
            ur.add(i); uc.add(j); out.append((i, j))
        return out
    if rule not in ("track_iter", "track_iter_conflict"):
        raise ValueError(f"unknown assignment rule {rule!r}")
    best = np.where(ok, cost, np.inf).min(axis=1)
    rows = sorted(range(n), key=(lambda i: (tuple(order[i]) if order is not None else ()) + (float(best[i]),)))
    taus = [max_distance] if int(levels) <= 1 else list(np.geomspace(max_distance / 100.0, max_distance, int(levels)))
    assigned, used = {}, set()
    for tau in taus:
        while True:
            want = {}
            for i in rows:
                if i in assigned:
                    continue
                cands = [j for j in range(m) if j not in used and ok[i, j] and cost[i, j] <= tau]
                if not cands:
                    continue
                j = min(cands, key=lambda j: cost[i, j])
                if rule == "track_iter":
                    assigned[i] = j; used.add(j)
                else:
                    want.setdefault(j, []).append(i)
            if rule == "track_iter" or not want:
                break
            for j, cand_rows in want.items():
                i = min(cand_rows, key=lambda i: cost[i, j]); assigned[i] = j; used.add(j)
    return sorted(assigned.items())


# --------------------------------------------------------------------------- feature helpers
def xywh_iou(a, b):
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]; bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    return inter / max(1e-6, a[2] * a[3] + b[2] * b[3] - inter)


def intra_features(raw, base_cost_row, face_sim_row, track, dets, det_indices, n_tracks):
    """One dict per detection for a given track row of the intra-shot cost."""
    out = []
    last = track.track_data["history"][-1]; lb = np.asarray(last["bbox"], np.float64)
    size = np.asarray(last["size"], np.float64); diag = float(np.hypot(size[0], size[1]))
    for c, di in enumerate(det_indices):
        dd = dets[di].detection_data; db = np.asarray(dd["bbox"], np.float64)
        f = {"base_cost": float(np.log1p(min(base_cost_row[c], 1e6))) if base_cost_row is not None else 0.0,
             "face_sim": float(face_sim_row[c]) if face_sim_row is not None and np.isfinite(face_sim_row[c]) else -1.0,
             "face_q": float((dd.get("extra_data") or {}).get("face_quality", 0.0) or 0.0) if isinstance(dd.get("extra_data"), dict) else 0.0,
             "det_conf": float(dd.get("conf", 1.0)), "tsu": float(track.time_since_update), "iou_last": xywh_iou(lb, db),
             "size_ratio": float(np.log(max(1e-3, db[3]) / max(1e-3, lb[3]))),
             "dist_norm": float(np.hypot(db[0] + db[2] / 2 - lb[0] - lb[2] / 2, db[1] + db[3] / 2 - lb[1] - lb[3] / 2) / max(1.0, diag)),
             "n_dets": float(len(det_indices)), "n_tracks": float(n_tracks)}
        if raw is not None:
            for k in ("texture", "pose", "loc", "n_log"):
                v = np.asarray(raw[k], np.float64)
                col = v[:, c] if v.ndim == 2 else v
                col = col[np.isfinite(col)]
                f[k] = float(np.log1p(np.abs(col).min())) if col.size else 10.0
            f["c_xy"] = float(np.mean(raw["c_xy"])); f["c_nlog"] = float(np.mean(raw["c_nlog"]))
        else:
            for k in ("texture", "pose", "loc", "n_log", "c_xy", "c_nlog"):
                f[k] = 0.0
        out.append(f)
    return out


def mem_features(track, dd, frame_t, is_cut, setup_prior, n_dets, n_cands, det_face_emb, det_face_q, det_face_size, det_appe):
    """Memory-bank pair features (cuts and re-id)."""
    bank = getattr(track, "memory", None)
    f = {"face_max": -1.0, "face_top3": -1.0, "face_q": float(det_face_q), "n_faces": 0.0, "appe_max": -1.0, "n_appe": 0.0,
         "gap": float(np.log1p(max(0, int(frame_t) - int(getattr(track, "last_update_t", frame_t))))),
         "det_conf": float(dd.get("conf", 1.0)), "iou_last": 0.0, "setup_iou": 0.0, "setup_appe": -1.0,
         "track_hits": float(np.log1p(track.hits)), "is_retired": float(bool(getattr(track, "retired", False))),
         "is_dormant": float(bool(getattr(track, "dormant", False))), "is_cut": float(is_cut), "n_dets": float(n_dets), "n_cands": float(n_cands)}
    hist = track.track_data.get("history")
    if hist:
        f["iou_last"] = xywh_iou(np.asarray(hist[-1]["bbox"], np.float64), np.asarray(dd["bbox"], np.float64))
    if bank is not None:
        if bank.has_face() and det_face_q > 0:
            sims = bank.face_all_sims(det_face_emb)
            f["face_max"] = float(sims.max()); f["face_top3"] = float(np.sort(sims)[::-1][:3].mean())
        f["n_faces"] = float(bank.n_faces())
        if bank.has_appe() and det_appe is not None:
            f["appe_max"] = float(bank.appe_max_sim(det_appe)); f["n_appe"] = float(len(bank.appe))
    if setup_prior and int(track.track_id) in setup_prior:
        pb, pa = setup_prior[int(track.track_id)]
        f["setup_iou"] = xywh_iou(pb, np.asarray(dd["bbox"], np.float64))
        sa = dd.get("setup_appe")
        if sa is not None:
            f["setup_appe"] = float(np.dot(pa, sa) / (np.linalg.norm(pa) * np.linalg.norm(sa) + 1e-9))
    return f


def merge_features(young, old, frame_t, top_n=3):
    S = young.memory.face.embeddings() @ old.memory.face.embeddings().T
    f = {"bank_sim": float(young.memory.face_bank_sim(old.memory, top_n=top_n)), "bank_sim_max": float(S.max()),
         "n_faces_y": float(young.memory.n_faces()), "n_faces_o": float(old.memory.n_faces()),
         "appe_sim": -1.0, "gap": float(np.log1p(max(0, int(young.time_init) - int(old.last_update_t)))),
         "young_age": float(int(frame_t) - int(young.time_init)), "old_hits": float(np.log1p(old.hits)), "old_retired": float(bool(old.retired))}
    if young.memory.has_appe() and old.memory.has_appe():
        A = young.memory.appe.embeddings(); B = old.memory.appe.embeddings()
        f["appe_sim"] = float(np.median((A @ B.T).max(axis=1)))
    return f
