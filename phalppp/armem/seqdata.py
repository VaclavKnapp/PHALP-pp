"""Cut / re-id decision matrices from the observation streams of build_sequences.py (memory reader).

A *decision* is one labelled detection (query) at frame t that PHALP++'s memory stage would have to explain: the frame
is a shot cut, or the query's identity was not observed at t - 1 (re-entry after a gap, or a brand-new person).  Its
candidates are every identity history that has at least one observation before t; the label of a candidate is 1 when
it is the query's GT identity.  Two keyings of "identity history":

  gt   histories keyed by the GT identity (clean memories; every GT re-entry is a decision)
  trk  histories keyed by the tracker's own ids as written to the pkl (contaminated / fragmented memories, i.e. the
       deployment distribution); a history's label = majority GT vote of its observations before t (>= 3 votes, purity >= 0.7)

For every candidate the PHALP++ memory bank is re-simulated exactly (phalp.trackers.memory_bank: best-in / worst-out face
bank of 30 with tau_q 0.1 and dedup 0.9, FIFO appearance bank of 20, appearance skipped for detections overlapping another
detection by IoU >= 0.6), so the hand-set statistics (max / top-3 over the bank, PHALP++'s face-then-appearance rule)
and the learned readers see the same memory.  The full observation stream is kept as well for the sequence models.

Everything is index based: a decision stores observation indices into its clip's arrays; tokens are computed at batch
time (collate_*), so token features can change without rebuilding.
"""
from __future__ import annotations

import glob, json, os
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from phalppp.paths import work_dir
from phalppp.phalp.trackers.memory_bank import AppearanceBank, FaceBank

SEQS = work_dir("armem", "seqs")                       # training/build_sequences.py output (override with --seqs)
FACE_PCA_PATH = work_dir("armem", "face_pca.npz")      # face PCA basis (stream readers only)
HANNAH_PREFIXES = ("01min", "02min", "03min", "05min", "07min", "10min", "hannahfull")
# PHALP++ defaults (phalp/configs/base.py MemoryConfig / FaceConfig)
FACE_CAP, APPE_CAP, TAU_Q, DEDUP, APPE_OVERLAP = 30, 20, 0.1, 0.9, 0.6
MAX_AGE = 200                 # phalp.max_age_track: a track lost for longer is retired and its per-frame history (last box, camera) is dropped
STREAM_MAX_LEN = 64            # last 64 observations of a history feed the recurrent readers offline (online the state has consumed every observation)
TAU_FACE_CUT, TAU_FACE_REID, TAU_Q_REID, TAU_APPE_CUT = 0.30, 0.40, 0.20, 0.50
FACE_PCA_DIM = 128


def dataset_of(clip):
    p = clip.split("/")[0]
    return "hannah" if p in HANNAH_PREFIXES else p


def _unit(x, axis=-1):
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), 1e-8)


def xywh_iou_matrix(a, b):
    a = np.asarray(a, np.float64).reshape(-1, 4); b = np.asarray(b, np.float64).reshape(-1, 4)
    ax2, ay2 = (a[:, 0] + a[:, 2])[:, None], (a[:, 1] + a[:, 3])[:, None]
    bx2, by2 = (b[:, 0] + b[:, 2])[None], (b[:, 1] + b[:, 3])[None]
    iw = np.maximum(0, np.minimum(ax2, bx2) - np.maximum(a[:, 0][:, None], b[:, 0][None]))
    ih = np.maximum(0, np.minimum(ay2, by2) - np.maximum(a[:, 1][:, None], b[:, 1][None]))
    inter = iw * ih
    return inter / np.maximum(1e-6, (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter)


# --------------------------------------------------------------------------- clip
class ClipSeq:
    def __init__(self, path):
        d = np.load(path, allow_pickle=False)
        self.path = path
        self.meta = json.loads(str(d["meta"]))
        self.clip = self.meta["clip"]; self.dataset = self.meta.get("dataset", dataset_of(self.clip))
        self.t = d["t"].astype(np.int64); self.tid = d["tid"].astype(np.int64); self.gt = d["gt"].astype(np.int64)
        self.bbox = d["bbox"].astype(np.float32); self.conf = d["conf"].astype(np.float32)
        self.face_q = d["face_q"].astype(np.float32); self.face_q_det = d["face_q_det"].astype(np.float32)
        self.face_size = d["face_size"].astype(np.float32); self.face_frontal = d["face_frontal"].astype(np.float32)
        self.face16 = d["face"]                       # (N, 512) f16, un-normalised ArcFace
        self.appe16 = d["appe"]                       # (N, 96) f16, PCA of HMAR texture
        self.cam = d["cam"].astype(np.float32)
        self.ft = d["ft"].astype(np.int64); self.fshot = d["fshot"].astype(np.int64); self.fgt = d["fgt"].astype(np.int64)
        self.n = len(self.t)
        # cuts: shot flag on a frame that is not the first processed frame
        self.cuts = set(int(t) for t, s in zip(self.ft[1:], self.fshot[1:]) if int(s) == 1)
        shot_of = {}; sid = 0
        for i, t in enumerate(self.ft):
            if i > 0 and int(self.fshot[i]) == 1:
                sid += 1
            shot_of[int(t)] = sid
        self.shot_of = shot_of
        self.shot = np.asarray([shot_of.get(int(t), 0) for t in self.t], np.int64)
        self.labelled_frames = set(int(t) for t, g in zip(self.ft, self.fgt) if g >= 0)
        self.has_face = self.face_q > 0
        # appearance admission as the tracker does it: skip detections overlapping another detection of the frame
        self.skip_appe = np.zeros(self.n, bool)
        starts = np.r_[0, np.where(np.diff(self.t) != 0)[0] + 1, self.n]
        for s, e in zip(starts[:-1], starts[1:]):
            if e - s > 1:
                iou = xywh_iou_matrix(self.bbox[s:e], self.bbox[s:e]); np.fill_diagonal(iou, 0.0)
                self.skip_appe[s:e] = iou.max(axis=1) >= APPE_OVERLAP
        self._face_n = None; self._appe_n = None; self._face_pca = None
        img_hw = self.meta.get("img_hw") or [1, 1]
        self.diag = float(np.hypot(img_hw[0], img_hw[1])) or 1.0

    # normalised embeddings (float32, lazily)
    @property
    def face_n(self):
        if self._face_n is None:
            f = self.face16.astype(np.float32); self._face_n = _unit(f); self._face_n[~self.has_face] = 0.0
        return self._face_n

    @property
    def appe_n(self):
        if self._appe_n is None:
            self._appe_n = _unit(self.appe16.astype(np.float32))
        return self._appe_n

    def face_pca(self, pca):
        """(N, FACE_PCA_DIM) projection of the normalised face embeddings (zero rows for faceless observations)."""
        if self._face_pca is None:
            self._face_pca = pca(self.face_n).astype(np.float32); self._face_pca[~self.has_face] = 0.0
        return self._face_pca


class FacePCA:
    def __init__(self, path=FACE_PCA_PATH):
        self.path = path; self.mu = None; self.W = None
        if os.path.isfile(path):
            d = np.load(path); self.mu, self.W = d["mu"].astype(np.float32), d["W"].astype(np.float32)

    def ready(self):
        return self.W is not None

    def fit(self, clips: List[ClipSeq], dim=FACE_PCA_DIM, per_clip=600, seed=0):
        rng = np.random.RandomState(seed); X = []
        for c in clips:
            idx = np.where(c.has_face)[0]
            if len(idx):
                X.append(c.face_n[rng.choice(idx, min(per_clip, len(idx)), replace=False)])
        X = np.concatenate(X, 0); mu = X.mean(0)
        _, s, vt = np.linalg.svd(X - mu, full_matrices=False)
        self.mu, self.W = mu, vt[:dim].T.astype(np.float32)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        np.savez(self.path, mu=self.mu, W=self.W, explained=float((s[:dim] ** 2).sum() / (s ** 2).sum()), n=len(X))
        return float((s[:dim] ** 2).sum() / (s ** 2).sum())

    def __call__(self, X):
        return (np.asarray(X, np.float32) - self.mu) @ self.W


# --------------------------------------------------------------------------- decisions
@dataclass
class Candidate:
    key: int                    # identity key (gt id or tracker id)
    label: int                  # 1 same identity, 0 different, -1 unknown (tracker history without a majority identity)
    hist: np.ndarray            # observation indices before t (time ordered)
    bank_face: np.ndarray       # observation indices of the re-simulated face-bank entries
    bank_appe: np.ndarray       # observation indices of the re-simulated appearance-bank entries
    linked: bool = False        # trk keying: the tracker itself linked the query to this history


@dataclass
class Decision:
    clip: str
    dataset: str
    t: int
    q: int                      # query observation index
    kind: str                   # "cut" | "reid"
    gap: int                    # frames since the query identity's last observation under this keying (-1 = new identity)
    keying: str
    mem_stage: bool = True      # the decision reaches PHALP++'s memory stage (cut frame, new track, revival after > MAX_AGE, or a cut
                                # between the last observation and t); False = a spatial (intra-shot) continuation after a short miss
    virtual: bool = False       # synthetic decision (training only): a long gap cut out of the stream, banks frozen at the cut-out
    cands: List[Candidate] = field(default_factory=list)

    @property
    def n_pos(self):
        return sum(1 for c in self.cands if c.label == 1)


def _majority_after(gts, min_votes=3, purity=0.7):
    """Running majority identity of a history: out[i] = label after observations 0..i (-1 when undecided)."""
    out = -np.ones(len(gts), np.int64); c = Counter(); n = 0
    for i, g in enumerate(gts):
        if g >= 0:
            c[int(g)] += 1; n += 1
        if n >= min_votes:
            k, m = c.most_common(1)[0]
            if m / n >= purity:
                out[i] = k
    return out


def build_decisions(seq: ClipSeq, keying: str, max_cands: Optional[int] = None, rng: Optional[np.random.RandomState] = None,
                    min_hist: int = 1) -> List[Decision]:
    ident = seq.gt if keying == "gt" else seq.tid
    keys = np.unique(ident[ident >= 0])
    hist = {int(k): np.where(ident == k)[0] for k in keys}                       # time ordered (observations are)
    hist_t = {k: seq.t[h] for k, h in hist.items()}
    first_t = {k: int(ht[0]) for k, ht in hist_t.items()}
    maj = {k: _majority_after(seq.gt[h]) for k, h in hist.items()} if keying == "trk" else None
    # queries: labelled observations grouped by frame
    q_idx = np.where(seq.gt >= 0)[0]
    frames = sorted(set(int(t) for t in seq.t[q_idx]))
    # decision frames need bank snapshots of every alive identity -> replay banks frame by frame
    dec_frames = []
    pending = {}                                                                   # t -> list of (q, kind, gap, mem_stage)
    cut_list = np.asarray(sorted(seq.cuts), np.int64)
    for t in frames:
        is_cut = t in seq.cuts
        for q in q_idx[seq.t[q_idx] == t]:
            k = int(ident[q])
            if k < 0:
                continue
            ht = hist_t[k]; pos = int(np.searchsorted(ht, t))
            last_t = int(ht[pos - 1]) if pos > 0 else None
            if not is_cut and last_t is not None and last_t == t - 1:
                continue                                                           # intra-shot continuation
            gap = -1 if last_t is None else t - last_t
            cut_between = last_t is not None and bool(np.searchsorted(cut_list, last_t, side="right") != np.searchsorted(cut_list, t, side="right"))
            mem_stage = is_cut or last_t is None or gap > MAX_AGE or cut_between
            pending.setdefault(t, []).append((int(q), "cut" if is_cut else "reid", gap, mem_stage))
    dec_frames = sorted(pending)
    if not dec_frames:
        return []
    # bank replay
    snaps: Dict[int, Dict[int, tuple]] = {k: {} for k in hist}
    face_n = seq.face_n; appe_n = seq.appe_n
    for k, h in hist.items():
        fb = FaceBank(FACE_CAP, TAU_Q, DEDUP); ab = AppearanceBank(APPE_CAP); key2idx = {}
        p = 0; ht = hist_t[k]
        for t in dec_frames:
            if first_t[k] >= t:
                continue
            while p < len(h) and ht[p] < t:
                i = int(h[p]); tt = int(ht[p])
                if seq.has_face[i]:
                    fq = float(seq.face_q[i])
                    if fb.admit(face_n[i], fq, tt, size_min=float(seq.face_size[i])):
                        key2idx[(round(fq, 6), tt)] = i
                if not seq.skip_appe[i]:
                    ab.admit(appe_n[i], float(seq.conf[i]), tt)
                p += 1
            bf = np.asarray([key2idx.get((round(e.quality, 6), int(e.time)), -1) for e in fb.entries()], np.int64)
            bf = bf[bf >= 0]
            # appearance entries map back by time (one observation per identity per frame; duplicates -> first)
            t2i = {}
            for i in h[:p]:
                t2i.setdefault(int(seq.t[i]), int(i))
            ba = np.asarray([t2i.get(int(e.time), -1) for e in ab.entries()], np.int64); ba = ba[ba >= 0]
            snaps[k][t] = (p, bf, ba)
    out = []
    at_t = {}                                                                      # identities observed at frame t (by another detection)
    for i in q_idx:
        at_t.setdefault(int(seq.t[i]), set()).add(int(ident[i]))
    for i in np.where(ident >= 0)[0]:
        at_t.setdefault(int(seq.t[i]), set()).add(int(ident[i]))
    for t in dec_frames:
        alive = [k for k in hist if first_t[k] < t]
        for q, kind, gap, mem_stage in pending[t]:
            gq = int(seq.gt[q]); kq = int(ident[q])
            cands = []
            for k in alive:
                p, bf, ba = snaps[k][t]
                if p < min_hist:
                    continue
                if kind != "cut" and k != kq and k in at_t.get(t, ()):
                    continue                                                       # matched to another detection this frame: not a re-id candidate
                if keying == "gt":
                    lab = int(k == gq)
                else:
                    m = int(maj[k][p - 1]); lab = -1 if m < 0 else int(m == gq)
                cands.append(Candidate(key=k, label=lab, hist=hist[k][:p], bank_face=bf, bank_appe=ba, linked=(keying == "trk" and k == kq)))
            if max_cands is not None and len(cands) > max_cands:
                pos = [c for c in cands if c.label == 1]; neg = [c for c in cands if c.label != 1]
                r = rng or np.random.RandomState(0)
                keep = r.choice(len(neg), max(0, max_cands - len(pos)), replace=False) if len(neg) > max_cands - len(pos) else range(len(neg))
                cands = pos + [neg[i] for i in sorted(keep)]
            out.append(Decision(clip=seq.clip, dataset=seq.dataset, t=t, q=int(q), kind=kind, gap=gap, keying=keying, mem_stage=bool(mem_stage), cands=cands))
    return out


def synthetic_gap_decisions(seq: ClipSeq, n_per_identity: int = 4, gap_s=(5.0, 60.0), fps: float = 24.0, rng=None,
                            keying: str = "gt", min_hist: int = 8) -> List[Decision]:
    """Synthetic long absences (training only): for a GT identity observed at frame t_q, every history is frozen at the cut-out
    frame t_c = t_q - gap (gap ~ U(gap_s) seconds) -- the identity is dormant across the gap, nothing is admitted in between -- and the
    observation at t_q is the query.  Candidates = every identity with >= min_hist observations before t_c; label 1 for the query's
    identity.  Populates the >= 5 s / >= 30 s buckets that real streams rarely contain.  Marked virtual: never evaluated."""
    rng = rng or np.random.RandomState(0)
    ident = seq.gt if keying == "gt" else seq.tid
    keys = np.unique(ident[ident >= 0])
    hist = {int(k): np.where(ident == k)[0] for k in keys}; hist_t = {k: seq.t[h] for k, h in hist.items()}
    maj = {k: _majority_after(seq.gt[h]) for k, h in hist.items()} if keying == "trk" else None
    # sample (query, cut-out) pairs
    samples = []                                                                  # (t_c, q)
    for k, h in hist.items():
        if len(h) < 2 * min_hist:
            continue
        for _ in range(n_per_identity):
            gap = int(round(rng.uniform(*gap_s) * fps))
            cands_q = h[np.searchsorted(hist_t[k], int(hist_t[k][0]) + gap + 1):]       # queries late enough for the gap to fit
            if len(cands_q) == 0:
                continue
            q = int(rng.choice(cands_q)); t_c = int(seq.t[q]) - gap
            if int(np.searchsorted(hist_t[k], t_c)) < min_hist:
                continue
            samples.append((t_c, q))
    if not samples:
        return []
    cut_frames = sorted(set(t for t, _ in samples))
    # bank replay with snapshots at the cut-out frames
    snaps = {k: {} for k in hist}; face_n = seq.face_n; appe_n = seq.appe_n
    for k, h in hist.items():
        fb = FaceBank(FACE_CAP, TAU_Q, DEDUP); ab = AppearanceBank(APPE_CAP); key2idx = {}; p = 0; ht = hist_t[k]
        for t in cut_frames:
            while p < len(h) and ht[p] < t:
                i = int(h[p]); tt = int(ht[p])
                if seq.has_face[i]:
                    fq = float(seq.face_q[i])
                    if fb.admit(face_n[i], fq, tt, size_min=float(seq.face_size[i])):
                        key2idx[(round(fq, 6), tt)] = i
                if not seq.skip_appe[i]:
                    ab.admit(appe_n[i], float(seq.conf[i]), tt)
                p += 1
            if p >= min_hist:
                bf = np.asarray([key2idx.get((round(e.quality, 6), int(e.time)), -1) for e in fb.entries()], np.int64); bf = bf[bf >= 0]
                t2i = {}
                for i in h[:p]:
                    t2i.setdefault(int(seq.t[i]), int(i))
                ba = np.asarray([t2i.get(int(e.time), -1) for e in ab.entries()], np.int64); ba = ba[ba >= 0]
                snaps[k][t] = (p, bf, ba)
    out = []
    for t_c, q in samples:
        gq = int(seq.gt[q]); kq = int(ident[q]); cands = []
        for k in hist:
            sn = snaps[k].get(t_c)
            if sn is None:
                continue
            p, bf, ba = sn
            if keying == "gt":
                lab = int(k == gq)
            else:
                m = int(maj[k][p - 1]); lab = -1 if m < 0 else int(m == gq)
            cands.append(Candidate(key=k, label=lab, hist=hist[k][:p], bank_face=bf, bank_appe=ba, linked=False))
        if cands:
            out.append(Decision(clip=seq.clip, dataset=seq.dataset, t=int(seq.t[q]), q=q, kind="reid", gap=int(seq.t[q]) - int(seq.t[hist[kq][np.searchsorted(hist_t[kq], t_c) - 1]]),
                                keying=keying, mem_stage=True, virtual=True, cands=cands))
    return out


def gap_bucket(d: Decision, fps: float = 24.0) -> str:
    if d.kind == "cut":
        return "cut"
    if d.gap < 0:
        return "new"
    s = d.gap / fps
    b = "reid<1s" if s < 1 else ("reid1-5s" if s < 5 else ("reid5-30s" if s < 30 else "reid>=30s"))
    return ("syn_" + b) if d.virtual else b


# --------------------------------------------------------------------------- tokens
FACE_TOK, APPE_TOK, STATE_TOK = 7, 3, 16
HAND_FEATS = ["face_max", "face_top3", "face_mean", "face_q5max", "n_faces", "appe_max", "appe_mean", "n_appe", "log_gap", "is_cut", "iou_last",
              "det_face_q", "same_shot", "log_hist", "rule"]       # face_q5max: max over the 5 best-quality entries (memory.face_top_k=5, cues bench)
STREAM_TOK = FACE_PCA_DIM + 96 + 7


def state_token(n_hist, gap_c, is_cut, same_shot, last_bbox, last_cam_z, q_bbox, q_cam_z, q_face_q, q_conf, n_face, n_appe, q_face_size, q_frontal, q_has_face):
    """Geometry / time / query state token shared by the offline builder and the online scorer.  ``last_bbox`` is None when the
    history's per-frame state is gone (PHALP++ drops it when a track is retired after MAX_AGE missed frames)."""
    qb = np.asarray(q_bbox, np.float32)
    if last_bbox is None:
        iou, dist, lsize, dz, diag = 0.0, 10.0, 0.0, 0.0, 1.0
        far = np.log1p(2000.0 / 100.0) / 3.0
    else:
        lb = np.asarray(last_bbox, np.float32)
        iou = float(xywh_iou_matrix(lb, qb)[0, 0]); diag = max(1.0, float(np.hypot(lb[2], lb[3])))
        dist = float(np.hypot(qb[0] + qb[2] / 2 - lb[0] - lb[2] / 2, qb[1] + qb[3] / 2 - lb[1] - lb[3] / 2)) / diag
        lsize = float(np.log(max(1e-3, qb[3]) / max(1e-3, lb[3])))
        dz = float(np.log(max(1e-3, q_cam_z) / max(1e-3, last_cam_z))) if q_cam_z > 0 and last_cam_z > 0 else 0.0
        far = np.log1p(min(dist * diag, 2000.0) / 100.0) / 3.0
    return np.array([np.log1p(n_hist) / 6.0, np.log1p(max(1, gap_c)) / 8.0, float(is_cut), float(same_shot), iou, min(dist, 10.0) / 10.0, lsize,
                     float(np.clip(dz, -3, 3)) / 3.0, float(q_face_q), float(q_conf), n_face / FACE_CAP, n_appe / APPE_CAP, min(float(q_face_size), 200.0) / 200.0,
                     float(q_frontal), float(q_has_face), far], np.float32)


def _state(seq: ClipSeq, c: Candidate, q: int, t: int, is_cut: bool):
    last = int(c.hist[-1]); gap_c = max(1, t - int(seq.t[last]))
    lost = gap_c > MAX_AGE
    return state_token(len(c.hist), gap_c, is_cut, seq.shot[last] == seq.shot[q], None if lost else seq.bbox[last], float(seq.cam[last, 2]), seq.bbox[q],
                       float(seq.cam[q, 2]), seq.face_q[q], seq.conf[q], len(c.bank_face), len(c.bank_appe), seq.face_size[q], seq.face_frontal[q], seq.has_face[q])


def virtual_cut(F: np.ndarray, A: np.ndarray, St: np.ndarray):
    """Augmentation: the same pair as if seen across a cut -- geometry and shot continuity carry no information."""
    F = F.copy(); A = A.copy(); St = St.copy()
    if len(F):
        F[:, 5] = 0.0
    if len(A):
        A[:, 2] = 0.0
    St[2] = 1.0; St[3] = 0.0; St[4] = 0.0; St[5] = 1.0; St[6] = 0.0; St[7] = 0.0; St[15] = np.log1p(2000.0 / 100.0) / 3.0
    return F, A, St


def pair_tokens(seq: ClipSeq, d: Decision, c: Candidate, source: str = "bank", max_face: int = FACE_CAP, max_appe: int = APPE_CAP):
    """Typed tokens of one (candidate, query) pair.  source = bank (re-simulated PHALP++ bank) | hist (full history, most recent first)."""
    q, t = d.q, d.t; is_cut = d.kind == "cut"
    fq = seq.face_n[q]; aq = seq.appe_n[q]; has_fq = bool(seq.has_face[q])
    if source == "bank":
        fi, ai = c.bank_face, c.bank_appe
    else:
        fi = c.hist[seq.has_face[c.hist]][-max_face:]; ai = c.hist[~seq.skip_appe[c.hist]][-max_appe:]
    if len(fi):
        sims = seq.face_n[fi] @ fq if has_fq else np.zeros(len(fi), np.float32)
        sz = seq.face_size[fi]; qs = float(seq.face_size[q])
        ratio = np.where((sz > 0) & (qs > 0), np.minimum(sz, qs) / np.maximum(np.maximum(sz, qs), 1e-6), 0.5)
        F = np.stack([sims, seq.face_q[fi], np.full(len(fi), seq.face_q[q], np.float32), np.log1p(t - seq.t[fi]) / 8.0, ratio,
                      (seq.shot[fi] == seq.shot[q]).astype(np.float32), np.full(len(fi), float(has_fq), np.float32)], 1).astype(np.float32)
    else:
        F = np.zeros((0, FACE_TOK), np.float32)
    if len(ai):
        A = np.stack([seq.appe_n[ai] @ aq, np.log1p(t - seq.t[ai]) / 8.0, (seq.shot[ai] == seq.shot[q]).astype(np.float32)], 1).astype(np.float32)
    else:
        A = np.zeros((0, APPE_TOK), np.float32)
    return F, A, _state(seq, c, q, t, is_cut)


def hand_features(seq: ClipSeq, d: Decision, c: Candidate, S: Optional[np.ndarray] = None):
    """Hand-set bank statistics + PHALP++'s rule score (face first, appearance fallback at cuts only)."""
    q, t = d.q, d.t; is_cut = d.kind == "cut"
    S = _state(seq, c, q, t, is_cut) if S is None else S
    fq = seq.face_n[q]; has_fq = bool(seq.has_face[q])
    f = dict(face_max=-1.0, face_top3=-1.0, face_mean=-1.0, face_q5max=-1.0, n_faces=float(len(c.bank_face)), appe_max=-1.0, appe_mean=-1.0, n_appe=float(len(c.bank_appe)),
             log_gap=float(S[1]), is_cut=float(is_cut), iou_last=float(S[4]), det_face_q=float(seq.face_q[q]), same_shot=float(S[3]), log_hist=float(S[0]))
    if len(c.bank_face) and has_fq:
        sims = seq.face_n[c.bank_face] @ fq; s = np.sort(sims)[::-1]
        f["face_max"], f["face_top3"], f["face_mean"] = float(s[0]), float(s[:3].mean()), float(s.mean())
        q5 = np.argsort(-seq.face_q[c.bank_face])[:5]; f["face_q5max"] = float(sims[q5].max())
    if len(c.bank_appe):
        s = seq.appe_n[c.bank_appe] @ seq.appe_n[q]
        f["appe_max"], f["appe_mean"] = float(s.max()), float(s.mean())
    # PHALP++ Eq. 6-8 as a score: faces on both sides -> face similarity (accepted at tau); else appearance fallback at cuts (ranked below)
    tau_q = TAU_Q if is_cut else TAU_Q_REID; tau_f = TAU_FACE_CUT if is_cut else TAU_FACE_REID
    if len(c.bank_face) and seq.face_q[q] >= tau_q:
        f["rule"] = f["face_max"] if f["face_max"] >= tau_f else -2.0 + f["face_max"]          # below every accepted score
    elif is_cut and len(c.bank_appe) and f["appe_max"] >= TAU_APPE_CUT:
        f["rule"] = -1.0 + 0.5 * f["appe_max"]                                                 # accepted, below any face match
    else:
        f["rule"] = -3.0
    return f


def stream_tokens(seq: ClipSeq, c: Candidate, t: int, pca: FacePCA, max_len: int = STREAM_MAX_LEN):
    """Observation sequence of a history for the autoregressive readers: (L, STREAM_TOK), most recent last; the last max_len
    observations (online the state has consumed every observation; a recurrent state forgets by itself)."""
    h = c.hist[-max_len:]
    fp = seq.face_pca(pca)[h]; ap = seq.appe_n[h]
    tt = seq.t[h]; dt_prev = np.r_[0, np.diff(tt)].astype(np.float32)
    cut_between = np.r_[0, (np.diff(seq.shot[h]) != 0)].astype(np.float32)
    X = np.concatenate([fp, ap, np.stack([seq.has_face[h].astype(np.float32), seq.face_q[h], np.minimum(seq.face_size[h], 200) / 200.0,
                                           seq.face_frontal[h], np.log1p(dt_prev) / 8.0, cut_between, seq.conf[h]], 1)], 1).astype(np.float32)
    return X


def query_token(seq: ClipSeq, q: int, pca: FacePCA):
    return np.concatenate([seq.face_pca(pca)[q], seq.appe_n[q], [float(seq.has_face[q]), seq.face_q[q], min(seq.face_size[q], 200) / 200.0,
                                                                  seq.face_frontal[q], 0.0, 0.0, seq.conf[q]]]).astype(np.float32)


# --------------------------------------------------------------------------- loading
def load_clips(paths=None, seqs_dir=SEQS) -> Dict[str, ClipSeq]:
    paths = paths or sorted(glob.glob(os.path.join(seqs_dir, "*.npz")))
    out = {}
    for p in paths:
        c = ClipSeq(p); out[c.clip] = c
    return out


def decisions_for(clips: Dict[str, ClipSeq], keying: str, max_cands: Optional[int] = None, seed: int = 0) -> List[Decision]:
    rng = np.random.RandomState(seed); out = []
    for name in sorted(clips):
        out += build_decisions(clips[name], keying, max_cands=max_cands, rng=rng)
    return out


def summarize(decs: List[Decision], fps_of=lambda d: 24.0, mem_only=False):
    c = Counter(); pos = Counter(); pairs = Counter(); ppos = Counter()
    for d in decs:
        if mem_only and not d.mem_stage:
            continue
        b = gap_bucket(d, fps_of(d)); c[(d.dataset, b)] += 1; pos[(d.dataset, b)] += int(d.n_pos > 0)
        for cd in d.cands:
            if cd.label >= 0:
                pairs[(d.dataset, b)] += 1; ppos[(d.dataset, b)] += int(cd.label == 1)
    rows = []
    for k in sorted(c):
        rows.append((k[0], k[1], c[k], pos[k], pairs[k], ppos[k]))
    return rows
