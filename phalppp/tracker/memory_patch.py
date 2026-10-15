"""Let the memory bank store a dedicated appearance vector (``appe_mem``).

Subclasses of PHALP's Track / Tracker that read ``detection_data['appe_mem']``
(falling back to ``appe``) wherever the *memory bank* consumes appearance:
admission into the bank and the detection side of ``memory_cost``.  The
intra-shot nearest-neighbour cost is untouched.
"""
from __future__ import annotations

import logging
import numpy as np
log = logging.getLogger(__name__)

from phalppp.phalp.external.deep_sort_ import diagnostics as diag_mod
from phalppp.phalp.external.deep_sort_.track import Track, _extract_face_from_detection, _is_face_enabled
from phalppp.phalp.external.deep_sort_.tracker import Tracker


def _mem_appe(detection_data):
    v = detection_data.get("appe_mem")
    return detection_data["appe"] if v is None else v


class MemAppeTrack(Track):
    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        from .memory_designs import install_bank
        install_bank(self, cfg)                  # memx.face_agg != max: switchable face-bank aggregation

    def _memory_update_from(self, detection_data, skip_appe=False):
        if self.memory is None:
            return
        f_emb, f_q, f_size = None, 0.0, 0.0
        if _is_face_enabled(self.cfg):
            f_emb, f_q, f_size = _extract_face_from_detection(detection_data, int(self.cfg.face.embedding_dim))
        self.memory.update(
            face_emb=f_emb if f_q > 0 else None,
            face_quality=f_q,
            appe_emb=None if skip_appe else _mem_appe(detection_data),
            appe_quality=float(detection_data.get("conf", 1.0)),
            time=int(detection_data["time"]),
            face_size_min=f_size,
        )


class MemAppeTracker(Tracker):
    def _gated_metric(self, tracks, dets, track_indices, detection_indices):
        # At shot frames the metric bypasses to memory_cost (bank appearance); hand it the
        # memory embedding there, and HMAR's appe everywhere else (intra-shot NN cost).
        cross = self._plus and int(self.cfg.phalp.shot) == 1
        appe_emb = np.array([(_mem_appe(dets[i].detection_data) if cross else dets[i].detection_data["appe"])
                             for i in detection_indices])
        loca_emb = np.array([dets[i].detection_data["loca"] for i in detection_indices])
        pose_emb = np.array([dets[i].detection_data["pose"] for i in detection_indices])
        uv_maps = np.array([dets[i].detection_data["uv"] for i in detection_indices])
        _, face_emb, face_q, face_size = self._det_identity_features(dets, detection_indices)
        targets = np.array([tracks[i].track_id for i in track_indices])
        track_objs = [tracks[i] for i in track_indices]
        return self.metric.distance([appe_emb, loca_emb, pose_emb, uv_maps, face_emb, face_q, face_size], targets,
                                    dims=[self.A_dim, self.P_dim, self.L_dim], phalp_tracker=self.phalp_tracker,
                                    tracks=track_objs)

    def _det_identity_features(self, detections, detection_indices):
        face_dim = self._face_dim
        appe = np.array([_mem_appe(detections[i].detection_data) for i in detection_indices])
        triples = [self._face_of(detections[i].detection_data) for i in detection_indices]
        face = (np.stack([p[0] for p in triples], axis=0) if triples
                else np.zeros((0, face_dim), dtype=np.float32))
        face_q = np.array([p[1] for p in triples], dtype=np.float32)
        face_size = np.array([p[2] for p in triples], dtype=np.float32)
        return appe, face, face_q, face_size

    def _initiate_track(self, detection, detection_id):
        new_track = MemAppeTrack(self.cfg, self._next_id, self.n_init, self.max_age,
                                 detection_data=detection.detection_data, detection_id=detection_id,
                                 dims=[self.A_dim, self.P_dim, self.L_dim])
        new_track.add_predicted()
        self.tracks.append(new_track)
        self._next_id += 1


# The per-frame diagnostic record stores the detection appearance used for the
# cross-shot replay (offline tuning); make it the memory embedding
# so offline replays compare like with like.  Process-local patch of the base
# module's function; nothing on disk changes.
_orig_det_snapshot = diag_mod._detection_snapshot


def _detection_snapshot_mem(det, is_shot, face_dim):
    row = _orig_det_snapshot(det, is_shot, face_dim)
    data = det.detection_data
    if is_shot and data.get("appe_mem") is not None:
        row["appe_emb"] = np.asarray(data["appe_mem"], dtype=np.float32).reshape(-1)
    return row


diag_mod._detection_snapshot = _detection_snapshot_mem


# ---------------------------------------------------------------------------
# Online association extensions (camera-set-up prior, ratio test at cuts)
# ---------------------------------------------------------------------------
from phalppp.phalp.external.deep_sort_ import linear_assignment as _la, nn_matching as _nm
from phalppp.phalp.external.deep_sort_.tracker import MEMORY_MATCH_MAX_DISTANCE as _MEM_CAP


def _setup_appe(detection_data):
    v = detection_data.get("setup_appe")
    return _mem_appe(detection_data) if v is None else v


def _xywh_iou(a, b):
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    return inter / max(1e-6, a[2] * a[3] + b[2] * b[3] - inter)


class _ExclusiveAdmissionMixin:
    """Applies face_guard.exclusive_face_admission on the matches of this frame (before Track.update)."""

    def _apply_matches_hook(self, detections, matches):
        m = float(getattr(self.cfg.facefix, "exclusive_margin", 0.0))
        if m > 0 and matches:
            from .face_guard import exclusive_face_admission
            self.face_vetoes += exclusive_face_admission(self, detections, matches, margin=m,
                                                         min_sim=float(self.cfg.facefix.exclusive_min_sim))


from .memory_designs import LateBindMixin


class SOTATracker(_ExclusiveAdmissionMixin, LateBindMixin, MemAppeTracker):
    """MemAppeTracker + camera-setup memory at cuts + ratio test at cuts (+ memx.* late binding).

    Camera-setup memory (shot-reverse-shot): the tracker keeps, for every shot,
    a global frame embedding and where each track was when that shot ended.
    When a new shot's frame embedding matches an earlier shot (same camera
    set-up), the tracks of that set-up get a spatial prior: a detection at the
    old position with compatible appearance is linked even when no face is
    usable.  Identity evidence (face / appearance memory) always wins: the
    prior's cost sits above every identity cost but below the match cap.
    """

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        a = cfg.assoc
        self.setup_enabled = bool(a.setup_memory)
        self.setup_sim_th, self.setup_iou_th, self.setup_appe_th = float(a.setup_sim_th), float(a.setup_iou_th), float(a.setup_appe_th)
        self.cut_margin = float(a.cut_margin)
        self._pending_frame_embedding = None     # set by the PHALP subclass before update() at shot frames
        self._shots = []                         # [{"start": t, "emb": e, "tracks": {tid: (bbox_xywh, appe_mem)}}]
        self._cur = {"start": 0, "emb": None, "tracks": {}}
        self._setup_prior = None                 # {track_id: (bbox, appe)} for the current shot, if a set-up matched
        self.setup_events = []                   # (frame, matched_shot_start, sim, n_prior_tracks, n_links)
        self._lb_init(cfg)                       # memx.late_bind_*: deferred identity decisions at cuts

    # ---- bookkeeping of shots --------------------------------------------
    def _snapshot_tracks(self):
        snap = {}
        for t in self.tracks:
            if (t.is_confirmed() or t.is_tentative()) and t.time_since_update <= 3 and not t.dormant:
                h = t.track_data["history"][-1]
                snap[int(t.track_id)] = (np.asarray(h["bbox"], np.float64).copy(), _setup_appe(h))
        return snap

    def _begin_shot(self, frame_t):
        self._cur["tracks"] = self._snapshot_tracks()          # how the previous shot ended
        self._shots.append(self._cur)
        emb = self._pending_frame_embedding
        self._cur = {"start": int(frame_t), "emb": emb, "tracks": {}}
        self._setup_prior = None
        if emb is None or not self.setup_enabled:
            return
        best, bs = None, self.setup_sim_th
        for s in self._shots[:-1]:                              # skip the shot we just left
            if s["emb"] is None or not s["tracks"]:
                continue
            sim = float(np.dot(emb, s["emb"]) / (np.linalg.norm(emb) * np.linalg.norm(s["emb"]) + 1e-9))
            if sim >= bs:
                best, bs = s, sim
        if best is not None:
            self._setup_prior = dict(best["tracks"])
            self._last_setup_event = [int(frame_t), best["start"], bs, len(best["tracks"]), 0]
            self.setup_events.append(self._last_setup_event)

    def update(self, detections, frame_t, image_name, shot):
        if hasattr(self.metric, "_last_components"):
            self.metric._last_components = None            # stale side-channel would mislead the offline tuner
        self.face_vetoes = 0
        self._lb_pending = {}
        from .memory_designs import set_bank_time
        set_bank_time(self, frame_t)             # memx.appe_decay_T: banks need the current frame for the appearance decay
        self._cur_frame = int(frame_t)           # memx.soft_cut_*: the re-id stage checks whether this frame is a soft cut
        if self._plus and int(shot) == 1:
            self._begin_shot(frame_t)
        elif self._cur["emb"] is None and self._pending_frame_embedding is not None:
            self._cur["emb"] = self._pending_frame_embedding   # first shot of the video
        self._pending_frame_embedding = None
        res = super().update(detections, frame_t, image_name, shot)
        self._lb_resolve(frame_t)                # young tracks with hypotheses: decide once the evidence is in
        return res

    def _initiate_track(self, detection, detection_id):
        n = len(self.tracks)
        super()._initiate_track(detection, detection_id)
        if len(self.tracks) > n:                 # a birth veto upstream (assoc.tai_iou) appends nothing
            self._lb_attach(detection_id)        # a deferred cut detection carries its candidate identities

    # ---- matching at shot frames -----------------------------------------
    def _match(self, detections, detection_indices=None):
        is_cross_shot = self._plus and int(self.cfg.phalp.shot) == 1
        if not is_cross_shot:
            res = super()._match(detections, detection_indices)
            self._apply_matches_hook(detections, res[0])
            return res
        if detection_indices is None:
            detection_indices = list(range(len(detections)))
        confirmed_tracks = [i for i, t in enumerate(self.tracks) if t.is_confirmed() or t.is_tentative()]
        if not confirmed_tracks or not detection_indices:
            return super()._match(detections, detection_indices)

        cost = np.asarray(self._gated_metric(self.tracks, detections, confirmed_tracks, detection_indices), dtype=np.float64)

        # camera-set-up prior: same set-up as an earlier shot -> old positions are informative
        n_links = 0
        if self._setup_prior:
            for r, ti in enumerate(confirmed_tracks):
                prior = self._setup_prior.get(int(self.tracks[ti].track_id))
                if prior is None:
                    continue
                pb, pa = prior
                for c, di in enumerate(detection_indices):
                    dd = detections[di].detection_data
                    iou = _xywh_iou(pb, np.asarray(dd["bbox"], np.float64))
                    if iou < self.setup_iou_th:
                        continue
                    da = _setup_appe(dd)
                    sim = float(np.dot(pa, da) / (np.linalg.norm(pa) * np.linalg.norm(da) + 1e-9))
                    if sim < self.setup_appe_th:
                        continue
                    cost[r, c] = min(cost[r, c], 1.0 + (1.0 - iou))     # above identity costs, below the cap
                    n_links += 1
            if self.setup_events:
                self.setup_events[-1][4] = n_links

        pairs = _la.greedy_match_from_cost(cost, _MEM_CAP)
        # ratio test: a cut match must beat the runner-up for that detection by a margin
        ambiguous = set()
        if self.cut_margin > 0 and cost.shape[0] > 1:
            kept = []
            for r, c in pairs:
                col = cost[:, c].copy(); best = col[r]; col[r] = np.inf
                if best < 1.0 and (col.min() - best) < self.cut_margin:    # identity-evidence matches only
                    ambiguous.add(c)
                    if not (self.lb_on and self.lb_ambiguous):             # late binding keeps it as hypotheses instead
                        continue
                kept.append((r, c))
            pairs = kept
        # late binding (memx): uncertain cut matches are deferred to bank-level evidence
        pairs = self._lb_split_pairs(cost, pairs, confirmed_tracks, detections, detection_indices, ambiguous)
        matches = [(confirmed_tracks[r], detection_indices[c]) for r, c in pairs]
        self._apply_matches_hook(detections, matches)
        mt, md = {t for t, _ in matches}, {d for _, d in matches}
        unmatched_tracks = [t for t in confirmed_tracks if t not in mt]
        unmatched_detections = [d for d in detection_indices if d not in md]
        track_gt = [t.track_data["history"][-1]["ground_truth"] for t in self.tracks if t.is_confirmed() or t.is_tentative()]
        detect_gt = [d.detection_data["ground_truth"] for d in detections]
        return matches, unmatched_tracks, unmatched_detections, [cost, track_gt, detect_gt, confirmed_tracks, list(range(len(detections)))]


# ---------------------------------------------------------------------------
# Learned association (collect / score) on top of SOTATracker
# ---------------------------------------------------------------------------
from . import learned_assoc as LA


class LearnedTracker(SOTATracker):
    """SOTATracker whose intra-shot / cut / re-id / merge decisions can be
    (a) logged with ground-truth labels (``assoc.collect_pairs``) or
    (b) replaced by the learned scorers (``assoc.learned_model``)."""

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        a = cfg.assoc
        self.oracle = LA.GTOracle(str(a.gt_pkl)) if a.gt_pkl else None
        self.collector = LA.PairCollector(str(a.collect_pairs), str(getattr(cfg, "video_seq", "") or "")) if a.collect_pairs else None
        self.scorer = LA.LearnedScorer(str(a.learned_model)) if a.learned_model else None
        self._use = lambda stage: self.scorer is not None and stage in self.scorer.models   # per-stage: model selected on train
        th = dict(intra=0.3, cut=0.5, reid=0.6, merge=0.6)           # fallbacks when neither cfg nor model says
        if self.scorer is not None:
            th.update({k: float(v) for k, v in self.scorer.thresholds.items() if v is not None})
        pick = lambda v, k: float(v) if v is not None else th[k]
        self.p_intra, self.p_cut, self.p_reid, self.p_merge = pick(a.p_intra, "intra"), pick(a.p_cut, "cut"), pick(a.p_reid, "reid"), pick(a.p_merge, "merge")
        if self.scorer is not None:
            log.info("LearnedTracker: scorer=%s  acceptance p: intra %.2f  cut %.2f  reid %.2f  merge %.2f  gate=%s (shape_k %.2f, shape_gate %s)",
                     a.learned_model, self.p_intra, self.p_cut, self.p_reid, self.p_merge, str(getattr(a, "gate", "learned")),
                     float(getattr(a, "shape_k", 2.0)), str(getattr(a, "shape_gate", "shaped")))
        self._frame_name = None
        self._frame_t = 0
        self.assign_rule = str(getattr(a, "assign", "hungarian")); self.assign_levels = int(getattr(a, "assign_levels", 3))
        self.tai_iou = float(getattr(a, "tai_iou", 0.0)); self.tai_max_tsu = int(getattr(a, "tai_max_tsu", 30)); self.tai_vetoes = 0
        # 2-D motion rescue
        self.rescue_iou = float(getattr(a, "rescue_iou", 0.0)); self.rescue_max_tsu = int(getattr(a, "rescue_max_tsu", 30)); self.rescue_low = bool(getattr(a, "rescue_low", True))
        self._kf = {}                      # track_id -> {"box": cx,cy,w,h, "vel": d/dt, "t": frame}
        self.rescue_events = 0; self.rescue_low_events = 0

    # ---- constant-velocity 2-D box state ------------------------------
    @staticmethod
    def _to_c(b):
        b = np.asarray(b, np.float64); return np.array([b[0] + b[2] / 2, b[1] + b[3] / 2, b[2], b[3]])

    def _kf_update(self, frame_t):
        live = {int(t.track_id) for t in self.tracks if not t.is_deleted()}
        for tid in [k for k in self._kf if k not in live]:
            self._kf.pop(tid, None)
        for t in self.tracks:
            if t.is_deleted() or t.time_since_update != 0 or not t.track_data.get("history"):
                continue
            box = self._to_c(t.track_data["history"][-1]["bbox"]); s = self._kf.get(int(t.track_id))
            if s is None:
                self._kf[int(t.track_id)] = {"box": box, "vel": np.zeros(4), "t": int(frame_t)}; continue
            dt = max(1, int(frame_t) - s["t"])
            v = (box - s["box"]) / dt if dt <= self.rescue_max_tsu else np.zeros(4)
            s["vel"] = 0.5 * s["vel"] + 0.5 * v; s["box"] = box; s["t"] = int(frame_t)

    def _predict_box(self, track, frame_t):
        s = self._kf.get(int(track.track_id))
        if s is None:
            b = np.asarray(track.track_data["history"][-1]["bbox"], np.float64); return b
        c = s["box"] + s["vel"] * (int(frame_t) - s["t"]); w, h = max(1.0, c[2]), max(1.0, c[3])
        return np.array([c[0] - w / 2, c[1] - h / 2, w, h])

    def _rescue_pairs(self, detections, det_indices, track_indices, frame_t):
        """(track_idx, det_idx) pairs: Hungarian on 1 - IoU(predicted box, detection) with IoU >= rescue_iou; live, non-dormant tracks only."""
        cands = [i for i in track_indices if not self.tracks[i].is_deleted() and not self.tracks[i].dormant
                 and (self.tracks[i].is_confirmed() or self.tracks[i].is_tentative()) and self.tracks[i].time_since_update <= self.rescue_max_tsu
                 and self.tracks[i].track_data.get("history")]
        if not cands or not det_indices:
            return []
        cost = np.ones((len(cands), len(det_indices)))
        for r, ti in enumerate(cands):
            pb = self._predict_box(self.tracks[ti], frame_t)
            for c, di in enumerate(det_indices):
                cost[r, c] = 1.0 - _xywh_iou(pb, np.asarray(detections[di].detection_data["bbox"], np.float64))
        return [(cands[r], det_indices[c]) for r, c in LA.assign_cost(cost, 1.0 - self.rescue_iou + 1e-9, "hungarian")]

    # ---- (e) assignment rule / track-aware initialisation -------------------
    def _assign(self, cost, max_distance, track_indices):
        order = [(int(self.tracks[i].time_since_update), -int(self.tracks[i].hits)) for i in track_indices]
        return LA.assign_cost(cost, max_distance, self.assign_rule, self.assign_levels, order=order)

    def _match_intra_custom(self, detections, detection_indices):
        """Tracker._match for in-shot frames with the assignment rule of assoc.assign (hungarian handled by the base class)."""
        if detection_indices is None:
            detection_indices = list(range(len(detections)))
        confirmed = [i for i, t in enumerate(self.tracks) if (t.is_confirmed() or t.is_tentative()) and not t.dormant]
        cost = np.zeros((len(confirmed), len(detection_indices)), dtype=np.float64); matches = []
        if confirmed and detection_indices:
            cost = np.asarray(self._gated_metric(self.tracks, detections, confirmed, detection_indices), dtype=np.float64)
            matches = [(confirmed[r], detection_indices[c]) for r, c in self._assign(cost, float(self.metric.matching_threshold), confirmed)]
        self._apply_matches_hook(detections, matches)
        mt, md = {t for t, _ in matches}, {d for _, d in matches}
        unmatched_tracks = [t for t in confirmed if t not in mt]; unmatched_detections = [d for d in detection_indices if d not in md]
        track_gt = [t.track_data["history"][-1]["ground_truth"] for t in self.tracks if t.is_confirmed() or t.is_tentative()]
        detect_gt = [d.detection_data["ground_truth"] for d in detections]
        track_idt = [i for i, t in enumerate(self.tracks) if t.is_confirmed() or t.is_tentative()]
        return matches, unmatched_tracks, unmatched_detections, [cost, track_gt, detect_gt, track_idt, list(range(len(detections)))]

    def _match_low(self, detections, low_idx, unmatched_tracks):
        if self.rescue_iou > 0 and self.rescue_low:       # BYTE step: low-score boxes only by 2-D IoU against leftover tracks (no PHALP cost)
            if self._plus and int(self.cfg.phalp.shot) == 1:
                return [], unmatched_tracks
            for di in low_idx:                              # low-score boxes never feed the face bank (tracker-level guard; PHALPPP also skips their faces)
                ed = detections[di].detection_data.get("extra_data")
                if isinstance(ed, dict):
                    ed["face_quality"] = 0.0
            pairs = self._rescue_pairs(detections, list(low_idx), [i for i in unmatched_tracks if self.tracks[i].is_active()], self._frame_t)
            self.rescue_low_events += len(pairs); taken = {t for t, _ in pairs}
            return pairs, [i for i in unmatched_tracks if i not in taken]
        if self.assign_rule == "hungarian":
            return super()._match_low(detections, low_idx, unmatched_tracks)
        cand = [i for i in unmatched_tracks if self.tracks[i].is_active()]
        if not cand or not low_idx:
            return [], unmatched_tracks
        cost = np.asarray(self._gated_metric(self.tracks, detections, cand, list(low_idx)), dtype=np.float64)
        matches = [(cand[r], list(low_idx)[c]) for r, c in self._assign(cost, float(self.metric.matching_threshold), cand)]
        taken = {t for t, _ in matches}
        return matches, [i for i in unmatched_tracks if i not in taken]

    def _initiate_track(self, detection, detection_id):
        if self.tai_iou > 0:
            db = np.asarray(detection.detection_data["bbox"], np.float64)
            for t in self.tracks:
                if t.is_deleted() or t.dormant or not (t.is_confirmed() or t.is_tentative()) or t.time_since_update > self.tai_max_tsu:
                    continue
                hist = t.track_data.get("history")
                if hist and _xywh_iou(np.asarray(hist[-1]["bbox"], np.float64), db) >= self.tai_iou:
                    self.tai_vetoes += 1
                    return                                    # an existing track claims this region: no new identity
        return super()._initiate_track(detection, detection_id)

    # ---- bookkeeping ----------------------------------------------------
    def update(self, detections, frame_t, image_name, shot):
        self._frame_name, self._frame_t = image_name, int(frame_t)
        res = super().update(detections, frame_t, image_name, shot)
        if self.rescue_iou > 0:
            self._kf_update(frame_t)
        if self.oracle is not None:                       # GT identity votes for tracks matched this frame
            for t in self.tracks:
                if t.time_since_update == 0 and not t.is_deleted():
                    self.oracle.vote(t.track_id, self.oracle.det_gt(image_name, t.track_data["history"][-1]["bbox"]))
        return res

    def _det_gt(self, det):
        return self.oracle.det_gt(self._frame_name, det.detection_data["bbox"]) if self.oracle is not None else None

    # ---- intra-shot --------------------------------------------------------
    def _gated_metric(self, tracks, dets, track_indices, detection_indices):
        cost = super()._gated_metric(tracks, dets, track_indices, detection_indices)
        if self._plus and int(self.cfg.phalp.shot) == 1:
            return cost                                   # cut frames are handled in _match
        if self.collector is None and self.scorer is None:
            return cost
        comp = getattr(self.metric, "_last_components", None) or {}
        raw_pt = comp.get("raw_per_track") or [None] * len(track_indices)
        base = comp.get("base_cost"); fsim = comp.get("face_sim")
        feats_rows = []
        for r, ti in enumerate(track_indices):
            feats_rows.append(LA.intra_features(raw_pt[r] if r < len(raw_pt) else None, base[r] if base is not None else None,
                                                fsim[r] if fsim is not None else None, tracks[ti], dets, detection_indices, len(track_indices)))
        if self.collector is not None:
            for r, ti in enumerate(track_indices):
                tg = self.oracle.track_gt(tracks[ti].track_id)
                for c, di in enumerate(detection_indices):
                    lab = LA.pair_label(tg, self._det_gt(dets[di]))
                    if lab >= 0:
                        self.collector.add("intra", feats_rows[r][c], lab, meta=(self._frame_t, int(tracks[ti].track_id)))
        if self._use("intra"):
            p = self.scorer.prob_matrix("intra", feats_rows)
            gate = str(getattr(self.cfg.assoc, "gate", "learned"))
            if gate in ("shape", "odds"):                                                 # hand-set cost x learned factor
                cost = LA.shaped_cost(np.asarray(cost, dtype=np.float64), p, gate, float(self.cfg.assoc.shape_k), str(self.cfg.assoc.shape_gate),
                                      float(self.cfg.phalp.hungarian_th), self.p_intra, float(self.cfg.assoc.shape_p_clip))
                return cost
            learned = LA.cost_from_prob(p, 0.0 if gate in ("fixed", "learned_either") else self.p_intra)   # -log p, INF below the learned gate
            if gate in ("fixed", "both"):                                                 # keep the hand-set feasibility decision
                learned = np.where(np.asarray(cost) > float(self.cfg.phalp.hungarian_th), LA.INF, learned)
            if gate == "learned_either":                                                  # union gate: hand-set feasible OR p >= p_intra
                learned = np.where((np.asarray(cost) > float(self.cfg.phalp.hungarian_th)) & (p < self.p_intra), LA.INF, learned)
            if gate == "rank_fixed":                                                      # learned feasibility, hand-set ranking
                learned = np.where(p < self.p_intra, LA.INF, np.asarray(cost, dtype=np.float64))
            cost = learned
        return cost

    # ---- cuts ----------------------------------------------------------
    def _mem_feats_matrix(self, cands, detections, det_indices, is_cut):
        _, face, face_q, face_size = self._det_identity_features(detections, det_indices)
        feats = []
        for t in cands:
            row = []
            for c, di in enumerate(det_indices):
                dd = detections[di].detection_data
                row.append(LA.mem_features(t, dd, self._frame_t, is_cut, self._setup_prior if is_cut else None, len(det_indices), len(cands),
                                           face[c], float(face_q[c]), float(face_size[c]), _mem_appe(dd)))
            feats.append(row)
        return feats

    def _match(self, detections, detection_indices=None):
        is_cross_shot = self._plus and int(self.cfg.phalp.shot) == 1
        if not is_cross_shot and self.assign_rule != "hungarian":
            return self._match_intra_custom(detections, detection_indices)
        if not is_cross_shot or (self.collector is None and self.scorer is None):
            return super()._match(detections, detection_indices)
        if detection_indices is None:
            detection_indices = list(range(len(detections)))
        confirmed_tracks = [i for i, t in enumerate(self.tracks) if t.is_confirmed() or t.is_tentative()]
        if not confirmed_tracks or not detection_indices:
            return super()._match(detections, detection_indices)
        cands = [self.tracks[i] for i in confirmed_tracks]
        feats = self._mem_feats_matrix(cands, detections, detection_indices, True)
        if self.collector is not None:
            for r, t in enumerate(cands):
                tg = self.oracle.track_gt(t.track_id)
                for c, di in enumerate(detection_indices):
                    lab = LA.pair_label(tg, self._det_gt(detections[di]))
                    if lab >= 0:
                        self.collector.add("mem", feats[r][c], lab, meta=(self._frame_t, int(t.track_id)))
        if not self._use("mem"):
            return super()._match(detections, detection_indices)
        p = self.scorer.prob_matrix("mem", feats)
        cost = LA.cost_from_prob(p, self.p_cut)
        pairs = _la.greedy_match_from_cost(cost, _MEM_CAP + 20.0)
        # late binding on the learned cut path too (a no-op unless memx late binding is on)
        if getattr(self, "lb_on", False):
            pairs = self._lb_split_pairs(cost, pairs, confirmed_tracks, detections, detection_indices)
        matches = [(confirmed_tracks[r], detection_indices[c]) for r, c in pairs]
        self._apply_matches_hook(detections, matches)
        mt, md = {t for t, _ in matches}, {d for _, d in matches}
        unmatched_tracks = [t for t in confirmed_tracks if t not in mt]
        unmatched_detections = [d for d in detection_indices if d not in md]
        track_gt = [t.track_data["history"][-1]["ground_truth"] for t in self.tracks if t.is_confirmed() or t.is_tentative()]
        detect_gt = [d.detection_data["ground_truth"] for d in detections]
        return matches, unmatched_tracks, unmatched_detections, [cost, track_gt, detect_gt, confirmed_tracks, list(range(len(detections)))]

    # ---- re-identification ----------------------------------------------
    def _reid_memory(self, detections, unmatched_detections, unmatched_tracks, is_shot):
        res = self._reid_memory_learned(detections, unmatched_detections, unmatched_tracks, is_shot)
        if self.rescue_iou <= 0 or is_shot:
            return res
        reid_live, reid_retired, ut, ud, cost = res          # 2-D motion rescue for what the hand-set cost and the memory left unmatched
        pairs = self._rescue_pairs(detections, list(ud), list(ut), self._frame_t)
        if not pairs:
            return res
        self.rescue_events += len(pairs); tk = {t for t, _ in pairs}; dk = {d for _, d in pairs}
        return list(reid_live) + pairs, reid_retired, [i for i in ut if i not in tk], [d for d in ud if d not in dk], cost

    def _reid_memory_learned(self, detections, unmatched_detections, unmatched_tracks, is_shot):
        if self.collector is None and self.scorer is None:
            return super()._reid_memory(detections, unmatched_detections, unmatched_tracks, is_shot)
        mem = self.mem
        use_appe = bool(mem.reid_use_appe)

        def _usable(t):
            return t.memory is not None and (t.memory.has_face() or (use_appe and t.memory.has_appe()))
        cand_live = [] if is_shot else [i for i in unmatched_tracks if self.tracks[i].is_confirmed() and _usable(self.tracks[i])]
        cand_ret = [t for t in self.retired_tracks if _usable(t)]
        cands = [self.tracks[i] for i in cand_live] + cand_ret
        if not cands or not unmatched_detections:
            return [], [], unmatched_tracks, unmatched_detections, None
        feats = self._mem_feats_matrix(cands, detections, unmatched_detections, False)
        if self.collector is not None:
            for r, t in enumerate(cands):
                tg = self.oracle.track_gt(t.track_id)
                for c, di in enumerate(unmatched_detections):
                    lab = LA.pair_label(tg, self._det_gt(detections[di]))
                    if lab >= 0:
                        self.collector.add("mem", feats[r][c], lab, meta=(self._frame_t, int(t.track_id)))
        if not self._use("mem"):
            return super()._reid_memory(detections, unmatched_detections, unmatched_tracks, is_shot)
        p = self.scorer.prob_matrix("mem", feats)
        cost = LA.cost_from_prob(p, self.p_reid)
        pairs = _la.greedy_match_from_cost(cost, _MEM_CAP + 20.0)
        reid_live, reid_retired = [], []
        for r, c in pairs:
            det_idx = unmatched_detections[c]
            if r < len(cand_live):
                reid_live.append((cand_live[r], det_idx))
            else:
                reid_retired.append((cand_ret[r - len(cand_live)], det_idx))
        taken_t = {t for t, _ in reid_live}
        taken_d = {d for _, d in reid_live} | {d for _, d in reid_retired}
        return (reid_live, reid_retired, [i for i in unmatched_tracks if i not in taken_t],
                [d for d in unmatched_detections if d not in taken_d], cost)

    # ---- young-track absorption ---------------------------------------------
    def _merge_young_tracks(self, frame_t, matched_idx):
        if self.collector is None and self.scorer is None:
            return super()._merge_young_tracks(frame_t, matched_idx)
        th = float(self.mem.merge_face_sim_threshold); max_age = int(self.mem.merge_max_age); top_n = int(self.mem.merge_top_n)
        young = [t for i, t in enumerate(self.tracks) if i in matched_idx and not t.is_deleted()
                 and (frame_t - t.time_init) <= max_age and t.memory is not None and t.memory.has_face()]
        if not young:
            return []
        olds = [t for i, t in enumerate(self.tracks) if i not in matched_idx and t.is_confirmed() and t.time_since_update >= 1
                and t.memory is not None and t.memory.has_face()]
        olds += [t for t in self.retired_tracks if t.memory is not None and t.memory.has_face()]
        if not olds:
            return []
        merges = []
        for y in sorted(young, key=lambda t: t.time_init):
            cands = [o for o in olds if not (o.time_init >= y.time_init or o.last_update_t >= y.time_init)]
            if not cands:
                continue
            feats = [LA.merge_features(y, o, frame_t, top_n) for o in cands]
            if self.collector is not None:
                yg = self.oracle.track_gt(y.track_id)
                for o, f in zip(cands, feats):
                    lab = LA.pair_label(yg, self.oracle.track_gt(o.track_id))
                    if lab >= 0:
                        self.collector.add("merge", f, lab, meta=(int(frame_t), int(y.track_id)))
            if self._use("merge"):
                p = self.scorer.prob_matrix("merge", [feats])[0]; k = int(np.argmax(p)); best, best_s = cands[k], float(p[k])
                if best_s < self.p_merge:
                    continue
            else:
                scores = [f["bank_sim"] for f in feats]; k = int(np.argmax(scores)); best, best_s = cands[k], float(scores[k])
                if best_s < th:
                    continue
            since_t = int(y.time_init)
            young_id, old_id = y.absorb(best)
            olds.remove(best)
            if best.retired:
                self.retired_tracks.remove(best)
            self.metric.rename_target(young_id, old_id)
            if self.oracle is not None:
                self.oracle.rename(young_id, old_id)
            self.id_merges.append((int(young_id), int(old_id), since_t))
            merges.append({"young_id": int(young_id), "old_id": int(old_id), "since": since_t, "sim": float(best_s), "old_was_retired": bool(best.retired)})
        return merges

    def finish(self):
        if self.collector is not None:
            return self.collector.save()
        return None
