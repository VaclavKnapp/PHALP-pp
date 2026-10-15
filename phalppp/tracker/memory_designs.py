"""Experimental memory designs for PHALP++ (switched by ``memx.*`` in config.py; used in ablations).

1. ``SOTAMemoryBank``: TrackMemoryBank whose face similarity (read by nn_matching.memory_cost at
   cuts and in re-identification) can aggregate the bank differently from PHALP++'s "max over
   stored faces" (Eq. 6): mean of the top-k cosines, a contamination-purged max, or a
   max/centroid mix.  The admission policy and the bank-to-bank merge score are unchanged.

2. ``LateBindMixin``: multi-hypothesis identity at cuts.  PHALP++ commits a cut match on one
   face (tau_face 0.30 corresponds to P(same) ~ 0.45 on TV footage).
   With late binding, an uncertain cut match (face similarity below tau_face + band, an
   appearance-only match, or an ambiguous one under the ratio test) is *deferred*: the
   detection starts a new track that remembers the candidate identities (every track with a
   finite cut cost for that detection, ordered by cost).  Once the young track holds K faces
   (or reaches a deadline) the bank-to-bank similarity decides among the hypotheses, and the
   winner is applied exactly like PHALP++'s young-track absorption (id, memory and frames
   already written are taken over), so the output is the same as a correct cut match.  Rejected
   hypotheses leave the young track as a new identity.  Everything stays online.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

from phalppp.phalp.trackers.memory_bank import TrackMemoryBank, _l2_normalize

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. face-bank aggregation
# ---------------------------------------------------------------------------
class SOTAMemoryBank(TrackMemoryBank):
    """TrackMemoryBank with a switchable face similarity (memx.face_agg)."""

    def __init__(self, cfg_mem, memx):
        super().__init__(cfg_mem)
        self.agg = str(memx.face_agg)
        self.k = max(1, int(memx.face_agg_k))
        self.purge_sim = float(memx.purge_sim)
        self.purge_min = max(2, int(memx.purge_min_entries))
        if self.agg not in ("max", "topk", "purge", "mix", "prototype"):
            raise ValueError(f"memx.face_agg={self.agg!r}: expected max | topk | purge | mix | prototype")
        # time-aware appearance confidence: the appearance similarity read at the memory stage is
        # multiplied by exp(-gap / T), gap = frames since the newest appearance entry; faces never decay.
        self.decay_T = float(getattr(memx, "appe_decay_T", 0.0))        # seconds; <= 0 = off
        self.decay_fps = float(getattr(memx, "appe_decay_fps", 24.0))
        self.now = None                                                  # current frame, set by the tracker each frame

    def appe_decay(self) -> float:
        if self.decay_T <= 0 or self.now is None or self.appe.is_empty():
            return 1.0
        gap = max(0, int(self.now) - max(e.time for e in self.appe.entries()))
        return float(np.exp(-gap / (self.decay_T * self.decay_fps)))

    def appe_max_sim(self, q_emb):
        s = super().appe_max_sim(q_emb)
        return s if s <= -1.0 else s * self.appe_decay()

    # -- helpers ------------------------------------------------------------
    def _purge_mask(self, E: np.ndarray) -> Optional[np.ndarray]:
        """Entries that agree with the rest of the bank (mean cosine to the others >= purge_sim)."""
        n = len(E)
        if n < self.purge_min:
            return None
        S = E @ E.T
        np.fill_diagonal(S, 0.0)
        keep = (S.sum(axis=1) / (n - 1)) >= self.purge_sim
        return keep if keep.any() else None

    def purged_entries(self) -> int:
        """Number of entries the purge rule currently ignores (diagnostics)."""
        if self.face.is_empty():
            return 0
        m = self._purge_mask(self.face.embeddings())
        return 0 if m is None else int((~m).sum())

    def face_sim_agg(self, q_emb: np.ndarray) -> float:
        if self.face.is_empty():
            return -1.0
        E = self.face.embeddings()
        q = _l2_normalize(q_emb)
        if self.agg == "purge":
            m = self._purge_mask(E)
            if m is not None:
                E = E[m]
            return float(np.max(E @ q))
        sims = E @ q
        if self.agg == "topk":
            k = min(self.k, sims.size)
            return float(np.sort(sims)[::-1][:k].mean())
        if self.agg == "mix":
            w = np.array([e.quality for e in self.face.entries()], dtype=np.float32)
            c = _l2_normalize((E * w[:, None]).sum(axis=0))
            return 0.5 * float(np.max(sims)) + 0.5 * float(c @ q)
        if self.agg == "prototype":           # cosine to the quality-weighted bank centroid (face aggregation study: TPR@1 % 0.87 vs 0.53 for max
            w = np.array([e.quality for e in self.face.entries()], dtype=np.float32)   # on 30-face banks; its taus live on a different scale -> memory.*face_sim_threshold re-tuned)
            w = w / max(1e-6, float(w.sum()))
            return float(_l2_normalize((E * w[:, None]).sum(axis=0)) @ q)
        return float(np.max(sims))

    # -- the hooks memory_cost reads -----------------------------------------
    def face_max_sim(self, q_emb, top_k):
        if self.agg == "max":
            return super().face_max_sim(q_emb, top_k)
        return self.face_sim_agg(q_emb)

    def face_size_aware_sim(self, q_emb, q_size_min, top_k=5, size_weight=1.0):
        if self.agg == "max":
            return super().face_size_aware_sim(q_emb, q_size_min, top_k=top_k, size_weight=size_weight)
        return self.face_sim_agg(q_emb)       # the aggregations use every entry; size ranking is a top-k device


def install_bank(track, cfg) -> None:
    """Replace a freshly seeded track's TrackMemoryBank by a SOTAMemoryBank when memx asks for one."""
    memx = getattr(cfg, "memx", None)
    if track.memory is None or memx is None or (str(memx.face_agg) == "max" and float(getattr(memx, "appe_decay_T", 0.0)) <= 0):
        return
    bank = SOTAMemoryBank(cfg.memory, memx)
    bank.bind_face_threshold(cfg.face.quality_threshold)
    bank.merge_from(track.memory)             # re-admit what the seed detection contributed
    track.memory = bank


def set_bank_time(tracker, frame_t) -> None:
    """Give every decaying bank the current frame (appearance decay needs the gap since its newest entry)."""
    for t in list(tracker.tracks) + list(tracker.retired_tracks):
        m = t.memory
        if m is not None and getattr(m, "decay_T", 0.0) > 0:
            m.now = int(frame_t)


# ---------------------------------------------------------------------------
# 2. multi-hypothesis identity at cuts (late binding)
# ---------------------------------------------------------------------------
def appe_bank_sim(a: TrackMemoryBank, b: TrackMemoryBank) -> float:
    """Median over a's appearance entries of their best cosine in b (same statistic as learned_assoc.merge_features)."""
    if not (a.has_appe() and b.has_appe()):
        return -1.0
    A, B = a.appe.embeddings(), b.appe.embeddings()
    return float(np.median((A @ B.T).max(axis=1)))


def mutual_best_pairs(cost, pairs):
    """Keep the pairs (r, c) where r is the cheapest row of column c AND c the cheapest column of row r
    (GHOST / McByte++ style mutual nearest neighbour; greedy's first pick always qualifies)."""
    kept = []
    for r, c in pairs:
        if int(np.argmin(cost[:, c])) == r and int(np.argmin(cost[r, :])) == c:
            kept.append((r, c))
    return kept


class LateBindMixin:
    """Deferred (multi-hypothesis) identity decisions at cuts.  Host: a Tracker subclass whose
    cut-frame ``_match`` calls ``_lb_split_pairs`` and whose ``update`` calls ``_lb_resolve``.
    Also hosts idea 6: ``memx.reid_mutual`` (mutual best match in the re-identification stage) and
    ``memx.birth_reid`` (birth-time re-identification of young tracks against the dormant / lost /
    retired bank with mutual best match and delete-on-match, McByte++ / GHOST style)."""

    # ---- idea 6: birth-time re-identification against the dead-track bank -------------------------
    def _merge_young_tracks(self, frame_t, matched_idx):
        """Replaces PHALP++'s young-track absorption when memx.birth_reid is on.

        Every track younger than ``birth_window`` frames that was matched this frame (a *genuine* new
        track: the TAI veto in _initiate_track has already removed re-births of still-tracked people)
        is scored against every identity lost before it was born: lost or dormant confirmed tracks and
        the retired gallery (multi-exemplar banks).  Score = bank-to-bank face similarity (mean of the
        top-n per-face best cosines) when both sides hold faces, else -- with ``birth_use_appe`` -- the
        appearance-bank similarity (median per-entry best cosine).  A pair binds only if it passes its
        modality threshold AND is a mutual best match (the young track's best identity and that
        identity's best young track); the identity is then absorbed into the young track (frames
        already written are relabelled) and leaves the bank (delete-on-match)."""
        x = getattr(self.cfg, "memx", None)
        if x is None or not bool(getattr(x, "birth_reid", False)):
            return super()._merge_young_tracks(frame_t, matched_idx)
        window = int(x.birth_window); face_th = float(x.birth_face_th); appe_th = float(x.birth_appe_th)
        use_appe = bool(x.birth_use_appe); top_n = int(self.mem.merge_top_n)

        def _has_evidence(t):
            return t.memory is not None and (t.memory.has_face() or (use_appe and t.memory.has_appe()))
        young = [t for i, t in enumerate(self.tracks) if i in matched_idx and not t.is_deleted()
                 and (int(frame_t) - int(t.time_init)) <= window and _has_evidence(t)
                 and not getattr(t, "birth_refused", False)]   # one birth-time decision per track (see below)
        if not young:
            return []
        olds = [t for i, t in enumerate(self.tracks) if i not in matched_idx and t.is_confirmed()
                and t.time_since_update >= 1 and _has_evidence(t)]
        olds += [t for t in self.retired_tracks if _has_evidence(t)]
        if not olds:
            return []
        S = np.full((len(young), len(olds)), -np.inf)
        how = np.full((len(young), len(olds)), "", dtype=object)
        for i, y in enumerate(young):
            for j, o in enumerate(olds):
                if o.time_init >= y.time_init or o.last_update_t >= y.time_init:
                    continue                                 # the identity was still being tracked when the young track was born
                if y.memory.has_face() and o.memory.has_face():
                    s, th, md = y.memory.face_bank_sim(o.memory, top_n=top_n), face_th, "face"
                elif use_appe and y.memory.has_appe() and o.memory.has_appe():
                    s, th, md = appe_bank_sim(y.memory, o.memory), appe_th, "appe"
                else:
                    continue
                if s >= th:
                    S[i, j] = s; how[i, j] = md
        merges = []
        S0 = S.copy(); done = set()                                  # mutual best is judged on the full matrix, not after deletions
        while np.isfinite(S).any():
            i, j = np.unravel_index(int(np.argmax(S)), S.shape)
            if int(np.argmax(S0[i, :])) != j or int(np.argmax(S0[:, j])) != i:
                S[i, j] = -np.inf; continue                          # not a mutual best match: the young track stays a new identity
            y, o, s, md = young[i], olds[j], float(S[i, j]), str(how[i, j])
            since_t = int(y.time_init)
            young_id, old_id = y.absorb(o)
            if o.retired:
                self.retired_tracks.remove(o)
            self.metric.rename_target(young_id, old_id)
            oracle = getattr(self, "oracle", None)
            if oracle is not None:
                oracle.rename(young_id, old_id)
            self.id_merges.append((int(young_id), int(old_id), since_t))
            merges.append({"young_id": int(young_id), "old_id": int(old_id), "since": since_t, "sim": s,
                           "old_was_retired": bool(o.retired), "birth_reid": md})
            S[i, :] = -np.inf; S[:, j] = -np.inf                     # delete-on-match: both leave the pool
            done.add(i)
        for i, y in enumerate(young):
            if i not in done and np.isfinite(S0[i, :]).any():
                y.birth_refused = True        # evidence existed and the mutual rule refused it: decided once, no later second-best binding
        return merges

    # ---- idea 6: mutual best match in re-identification -------------------------------------
    def _reid_memory(self, detections, unmatched_detections, unmatched_tracks, is_shot):
        x = getattr(self.cfg, "memx", None)
        mutual = x is not None and bool(getattr(x, "reid_mutual", False))
        birth_only = x is not None and bool(getattr(x, "retired_birth_only", False))   # retired banks only through birth-time re-id
        # soft cut: this (non-cut) frame has a boundary probability in [soft_cut_lo, soft_cut_hi): the detections the
        # intra-shot assignment left unmatched may link to lost / dormant / retired banks with the lenient *cut* thresholds
        soft = (not is_shot and getattr(self, "soft_cut_frames", None) is not None
                and int(getattr(self, "_cur_frame", -1)) in self.soft_cut_frames)
        if not (mutual or birth_only or soft):
            return super()._reid_memory(detections, unmatched_detections, unmatched_tracks, is_shot)
        from phalppp.phalp.external.deep_sort_ import linear_assignment, nn_matching
        from phalppp.phalp.external.deep_sort_.tracker import MEMORY_MATCH_MAX_DISTANCE
        mem = self.mem; use_appe = True if soft else bool(mem.reid_use_appe)

        def _usable(t):
            return t.memory is not None and (t.memory.has_face() or (use_appe and t.memory.has_appe()))
        cand_live = [] if is_shot else [i for i in unmatched_tracks if self.tracks[i].is_confirmed() and _usable(self.tracks[i])]
        cand_ret = [] if birth_only else [t for t in self.retired_tracks if _usable(t)]
        cands = [self.tracks[i] for i in cand_live] + cand_ret
        if not cands or not unmatched_detections:
            return [], [], unmatched_tracks, unmatched_detections, None
        appe, face, face_q, face_size = self._det_identity_features(detections, unmatched_detections)
        if soft:
            cost = nn_matching.memory_cost(self.cfg, cands, appe, face, face_q, b_face_size=face_size,
                                           tau_face=float(mem.face_sim_threshold), tau_appe=float(mem.appe_sim_threshold),
                                           use_appe=True, tau_q=float(self.cfg.face.quality_threshold))
        else:
            cost = nn_matching.memory_cost(self.cfg, cands, appe, face, face_q, b_face_size=face_size,
                                           tau_face=float(mem.reid_face_sim_threshold), tau_appe=float(mem.reid_appe_sim_threshold),
                                           use_appe=use_appe, tau_q=float(mem.reid_min_face_quality))
        pairs = linear_assignment.greedy_match_from_cost(cost, MEMORY_MATCH_MAX_DISTANCE)
        if mutual:
            pairs = mutual_best_pairs(cost, pairs)
        reid_live, reid_retired = [], []
        for r, c in pairs:
            det_idx = unmatched_detections[c]
            (reid_live.append((cand_live[r], det_idx)) if r < len(cand_live) else reid_retired.append((cand_ret[r - len(cand_live)], det_idx)))
        taken_t = {t for t, _ in reid_live}; taken_d = {d for _, d in reid_live} | {d for _, d in reid_retired}
        return (reid_live, reid_retired, [i for i in unmatched_tracks if i not in taken_t],
                [d for d in unmatched_detections if d not in taken_d], cost)

    def _lb_init(self, cfg):
        x = getattr(cfg, "memx", None)
        self.lb_band = float(x.late_bind_band) if x is not None else 0.0
        self.lb_appe = bool(x.late_bind_appe) if x is not None else False
        self.lb_ambiguous = bool(x.late_bind_ambiguous) if x is not None else False
        self.lb_on = self.lb_band > 0 or self.lb_appe
        if x is not None:
            self.lb_k, self.lb_max_age = max(1, int(x.late_bind_k)), int(x.late_bind_max_age)
            self.lb_th, self.lb_margin, self.lb_appe_th = float(x.late_bind_th), float(x.late_bind_margin), float(x.late_bind_appe_th)
            rt = float(getattr(x, "late_bind_reject_th", -1.0))
            self.lb_reject_th = self.lb_th if rt < 0 else rt     # default: any face similarity below late_bind_th rejects
        self._lb_pending: Dict[int, List[Tuple[int, float]]] = {}   # detection index -> [(track_id, cut_cost)] this frame
        self.late_bind_events: List[dict] = []                      # decisions, for the ledger / tests

    # -- at the cut ----------------------------------------------------------
    def _lb_split_pairs(self, cost, pairs, confirmed_tracks, detections, detection_indices, ambiguous_cols=()):
        """Return the pairs to commit; the others are deferred with their hypotheses."""
        if not self.lb_on:
            return pairs
        tau_q = float(self.cfg.face.quality_threshold)
        band_cost = 1.0 - (float(self.cfg.memory.face_sim_threshold) + self.lb_band)
        kept = []
        for r, c in pairs:
            t = self.tracks[confirmed_tracks[r]]
            dd = detections[detection_indices[c]].detection_data
            ed = dd.get("extra_data")
            det_face = isinstance(ed, dict) and float(ed.get("face_quality", 0.0) or 0.0) >= tau_q
            face_pair = det_face and t.memory is not None and t.memory.has_face()
            cst = float(cost[r, c])
            if cst >= 1.0:                       # camera-set-up prior (no identity evidence): keep as the prior intends
                defer = False
            elif face_pair:
                defer = self.lb_band > 0 and cst > band_cost + 1e-9        # face sim < tau_face + band
            else:
                defer = self.lb_appe                                       # appearance-only cut match
            if c in ambiguous_cols and self.lb_ambiguous:
                defer = True
            if not defer:
                kept.append((r, c))
                continue
            col = cost[:, c]
            rows = [rr for rr in np.argsort(col) if np.isfinite(col[rr]) and col[rr] < 1.0]   # identity-evidence candidates
            self._lb_pending[int(detection_indices[c])] = [(int(self.tracks[confirmed_tracks[rr]].track_id), float(col[rr])) for rr in rows]
        return kept

    def _lb_attach(self, detection_id):
        """Called after a track was initiated from detection ``detection_id``."""
        hyps = self._lb_pending.pop(int(detection_id), None) if self._lb_pending else None
        if hyps:
            t = self.tracks[-1]
            t.late_hyps = hyps
            t.late_born_id = int(t.track_id)

    # -- later ------------------------------------------------------------------
    def _lb_find(self, track_id):
        for t in self.tracks:
            if int(t.track_id) == track_id and not t.merged:
                return t
        for t in self.retired_tracks:
            if int(t.track_id) == track_id:
                return t
        return None

    def _lb_absorb(self, young, old, frame_t, sim):
        since_t = int(young.time_init)
        young_id, old_id = young.absorb(old)
        if old.retired:
            self.retired_tracks.remove(old)
        self.metric.rename_target(young_id, old_id)
        oracle = getattr(self, "oracle", None)
        if oracle is not None:
            oracle.rename(young_id, old_id)
        self.id_merges.append((int(young_id), int(old_id), since_t))
        rec = {"young_id": int(young_id), "old_id": int(old_id), "since": since_t, "sim": float(sim),
               "old_was_retired": bool(old.retired), "late_bind": True}
        diag = self.tracked_memory_diag.get(int(frame_t)) if isinstance(getattr(self, "tracked_memory_diag", None), dict) else None
        if diag is not None:
            diag.setdefault("merges", []).append(rec)
        return rec

    def _lb_resolve(self, frame_t):
        """Decide the pending hypotheses of young tracks that gathered enough evidence (or hit the deadline)."""
        if not self.lb_on:
            return
        for y in list(self.tracks):
            hyps = getattr(y, "late_hyps", None)
            if not hyps:
                continue
            if y.is_deleted() or int(y.track_id) != int(getattr(y, "late_born_id", y.track_id)):
                y.late_hyps = None               # died, or the standard young-track merge already bound it
                self.late_bind_events.append({"frame": int(frame_t), "young_id": int(getattr(y, "late_born_id", y.track_id)),
                                              "decision": "died" if y.is_deleted() else "merged_by_bank_rule",
                                              "old_id": None if y.is_deleted() else int(y.track_id), "n_hyps": len(hyps)})
                continue
            age = int(frame_t) - int(y.time_init)
            n_faces = y.memory.n_faces() if y.memory is not None else 0
            if n_faces < self.lb_k and age < self.lb_max_age:
                continue                         # keep collecting evidence
            scored = []
            for tid, cut_cost in hyps:
                o = self._lb_find(int(tid))
                if o is None or o is y or o.memory is None or (o.is_deleted() and not o.retired):
                    continue
                if o.time_init >= y.time_init or o.last_update_t >= y.time_init:
                    continue                     # the candidate was seen again since: it is somebody else now
                if y.memory.has_face() and o.memory.has_face():
                    s, th, how = y.memory.face_bank_sim(o.memory, top_n=self.lb_k), self.lb_th, "face"
                    if s < th and s >= self.lb_reject_th:
                        # faces neither confirm nor clearly refute: fall back to the appearance evidence (base rule)
                        s, th, how = appe_bank_sim(y.memory, o.memory), self.lb_appe_th, "appe_fallback"
                else:
                    s, th, how = appe_bank_sim(y.memory, o.memory), self.lb_appe_th, "appe"
                if s > -1.0:
                    scored.append((float(s), float(th), how, o, float(cut_cost)))
            y.late_hyps = None
            ev = {"frame": int(frame_t), "young_id": int(y.track_id), "age": age, "n_faces": int(n_faces), "n_hyps": len(hyps),
                  "decision": "reject", "sim": None, "old_id": None, "how": None}
            if scored:
                scored.sort(key=lambda z: -z[0])
                s, th, how, best, _ = scored[0]
                second = scored[1][0] if len(scored) > 1 else -1.0
                ev.update(sim=s, old_id=int(best.track_id), how=how, runner_up=second)
                if s >= th and (s - second) >= self.lb_margin:
                    self._lb_absorb(y, best, frame_t, s)
                    ev["decision"] = "bind"
            self.late_bind_events.append(ev)
