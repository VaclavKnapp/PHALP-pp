"""
Modified code from https://github.com/nwojke/deep_sort

PHALP++ association pipeline (per frame)
----------------------------------------
1. Spatial association (unchanged PHALP cost: appearance x pose x location
   x nearness, times the bounded face term) between *active* tracks and
   high-confidence detections.  At a shot-change frame this is replaced by
   memory-bank cosine matching (Sec. 3.3 of the paper).
1b. Optional ByteTrack-style second pass: tracks left over from (1) are
   matched against low-confidence detections (``cfg.phalp.byte_low_th``).
   Low-confidence detections never start new tracks.
2. Memory re-identification: detections still unmatched are compared, via
   their face (and optionally appearance) memory, with tracks that were
   lost -- either live tracks that missed this frame (including tracks made
   *dormant* by a cut) or *retired* tracks that already exceeded
   ``max_age``.  A hit revives the old identity instead of minting a new
   one.  This is what makes the tracker long-range: a character who walks
   off screen for a minute, or returns three scenes later, keeps their id.
3. Young-track absorption: a track created in the last ``merge_max_age``
   frames whose face bank matches a lost/retired track's bank is merged
   into that identity (the frames it already emitted are relabelled by the
   caller through ``pop_id_merges``).  This repairs fragments that were
   created before any usable face was visible.
4. Expired confirmed tracks with a face memory are *retired* to a gallery
   (bounded by ``retired_max``) rather than deleted.
"""

from __future__ import absolute_import

import numpy as np
import torch

from . import linear_assignment
from . import nn_matching
from .diagnostics import build_frame_diag
from .track import Track

np.set_printoptions(formatter={'float': '{: 0.3f}'.format})

# Memory-bank costs are cosine distances in [0, 1.5]; anything finite below
# this cap is an accepted pair, INF_COST is a rejected one.
MEMORY_MATCH_MAX_DISTANCE = 2.0


def detection_overlap(detections):
    """Per-detection maximum IoU with any other detection in the frame."""
    n = len(detections)
    out = np.zeros(n, dtype=np.float32)
    if n < 2:
        return out
    b = np.array([d.tlwh for d in detections], dtype=np.float64)
    x1, y1 = b[:, 0], b[:, 1]
    x2, y2 = x1 + b[:, 2], y1 + b[:, 3]
    iw = np.maximum(0.0, np.minimum(x2[:, None], x2[None, :]) - np.maximum(x1[:, None], x1[None, :]))
    ih = np.maximum(0.0, np.minimum(y2[:, None], y2[None, :]) - np.maximum(y1[:, None], y1[None, :]))
    inter = iw * ih
    area = b[:, 2] * b[:, 3]
    iou = inter / np.maximum(area[:, None] + area[None, :] - inter, 1e-9)
    np.fill_diagonal(iou, 0.0)
    return iou.max(axis=1).astype(np.float32)


class Tracker:
    """
    This is the multi-target tracker.

    Parameters
    ----------
    metric : nn_matching.NearestNeighborDistanceMetric
        A distance metric for measurement-to-track association.
    max_age : int
        Maximum number of missed misses before a track is deleted.
    n_init : int
        Number of consecutive detections before the track is confirmed. The
        track state is set to `Deleted` if a miss occurs within the first
        `n_init` frames.

    Attributes
    ----------
    metric : nn_matching.NearestNeighborDistanceMetric
        The distance metric used for measurement to track association.
    max_age : int
        Maximum number of missed misses before a track is deleted.
    n_init : int
        Number of frames that a track remains in initialization phase.
    tracks : List[Track]
        The list of active tracks at the current time step.
    retired_tracks : List[Track]
        PHALP++: expired tracks kept (face memory only) for long-term re-id.

    """

    def __init__(self, cfg, metric, max_age=30, n_init=3, phalp_tracker=None, dims=None):
        self.cfg              = cfg
        self.metric           = metric
        self.max_age          = max_age
        self.n_init           = n_init
        self.tracks           = []
        self.retired_tracks   = []
        self._next_id         = 1
        self.tracked_cost     = {}
        self.phalp_tracker    = phalp_tracker
        # PHALP++: per-frame diagnostic records (cfg.memory.save_diag); the
        # output writer pops them frame by frame.
        self.tracked_memory_diag = {}
        # PHALP++: (young_id, old_id, since_frame) merge events not yet
        # consumed by the output writer (see ``pop_id_merges``).
        self.id_merges = []

        if(dims is not None):
            self.A_dim = dims[0]
            self.P_dim = dims[1]
            self.L_dim = dims[2]

    # ------------------------------------------------------------ config
    @property
    def mem(self):
        return self.cfg.memory

    @property
    def _plus(self):
        return str(self.cfg.phalp.mode) == "phalp_plus"

    @property
    def _face_dim(self):
        return int(self.cfg.face.embedding_dim)

    def pop_id_merges(self):
        """Return and clear the pending (young_id, old_id, since_frame) events."""
        out, self.id_merges = self.id_merges, []
        return out

    def predict(self):
        """Propagate track state distributions one time step forward.
        This function should be called once every time step, before `update`.
        """
        for track in self.tracks:
            track.predict(self.phalp_tracker, increase_age=True)

    # ------------------------------------------------------------ update
    def update(self, detections, frame_t, image_name, shot):
        """Perform measurement update and track management.

        Parameters
        ----------
        detections : List[deep_sort.detection.Detection]
            A list of detections at the current time step.

        """
        plus     = self._plus
        is_shot  = plus and int(shot) == 1
        features = self.cfg.phalp.predict

        # ---- detections split by confidence (ByteTrack-style) -------------
        high_idx, low_idx = self._split_detections(detections)

        # ---- stage 1: spatial association / shot-frame memory matching ----
        matches, unmatched_tracks, unmatched_detections, statistics = self._match(detections, high_idx)
        # Dormant tracks sit out of spatial matching, but they are lost
        # tracks all the same: they age, can expire, and are candidates for
        # memory re-identification.
        seen = set(unmatched_tracks) | {t for t, _ in matches}
        unmatched_tracks = list(unmatched_tracks) + [i for i, t in enumerate(self.tracks)
                                                     if t.dormant and i not in seen]

        # ---- stage 1b: low-confidence detections for leftover tracks ------
        low_matches = []
        if low_idx and not is_shot:
            low_matches, unmatched_tracks = self._match_low(detections, low_idx, unmatched_tracks)

        # ---- stage 2: memory re-identification --------------------------
        reid_live, reid_retired, reid_cost = [], [], None
        if plus and bool(self.mem.reid_enabled) and unmatched_detections:
            reid_live, reid_retired, unmatched_tracks, unmatched_detections, reid_cost = \
                self._reid_memory(detections, unmatched_detections, unmatched_tracks, is_shot)

        if self.cfg.use_gt:
            self.tracked_cost[frame_t] = [statistics[0], matches, unmatched_tracks, unmatched_detections,
                                          statistics[1], statistics[2], statistics[3], statistics[4]]
        if(self.cfg.verbose): print(np.round(np.array(statistics[0]), 2))

        # ---- apply matches ------------------------------------------------
        # Appearance embeddings of heavily overlapped (part of the texture is
        # somebody else's) or low-confidence (partially visible) detections
        # must not enter the memory bank.
        skip_appe = set(low_idx)
        if plus:
            overlap = detection_overlap(detections)
            skip_appe |= {i for i in range(len(detections)) if overlap[i] >= float(self.mem.appe_max_overlap)}

        matched_idx = []
        for track_idx, detection_idx in matches + low_matches:
            self.tracks[track_idx].update(detections[detection_idx], detection_idx, shot,
                                          skip_appe=detection_idx in skip_appe)
            matched_idx.append(track_idx)
        for track_idx, detection_idx in reid_live:
            # A re-identified track's location history belongs to before the
            # gap: re-anchor it exactly like the shot-change path does.
            self.tracks[track_idx].update(detections[detection_idx], detection_idx, 1,
                                          skip_appe=detection_idx in skip_appe)
            matched_idx.append(track_idx)
        self.accumulate_vectors(matched_idx, features=features)

        revived_ids = []
        for track, detection_idx in reid_retired:
            track.reactivate(detections[detection_idx], frame_t)
            track.add_predicted()
            self.retired_tracks.remove(track)
            self.tracks.append(track)
            revived_ids.append(int(track.track_id))

        # ---- misses -------------------------------------------------------
        dormant_after_shot = plus and bool(self.mem.dormant_after_shot)
        for track_idx in unmatched_tracks:
            track = self.tracks[track_idx]
            track.mark_missed()
            if is_shot and dormant_after_shot and track.is_confirmed():
                track.dormant = True
        self.accumulate_vectors(
            [i for i in unmatched_tracks if self.tracks[i].is_active()], features=features)

        # ---- births (high-confidence detections only) ---------------------
        for detection_idx in unmatched_detections:
            self._initiate_track(detections[detection_idx], detection_idx)

        # ---- stage 3: young-track absorption ----------------------------
        merges = []
        if plus and bool(self.mem.merge_young_tracks):
            merges = self._merge_young_tracks(frame_t, set(matched_idx))

        # ---- retire / delete --------------------------------------------
        self._retire_or_delete(frame_t)

        # ---- sample buffer for the NN metric ----------------------------
        self._partial_fit()

        # ---- PHALP++ diagnostics (off by default) -------------------------
        if bool(self.mem.save_diag):
            self.tracked_memory_diag[frame_t] = build_frame_diag(
                self, frame_t, shot, statistics, matches + low_matches,
                unmatched_tracks, unmatched_detections, detections,
                reid_live=reid_live, revived_ids=revived_ids,
                merges=merges, reid_cost=reid_cost)

        return matches

    # ------------------------------------------------------------ helpers
    def _split_detections(self, detections):
        """Indices of high- and low-confidence detections.

        ``cfg.phalp.byte_low_th < 0`` (default) disables the split: every
        detection the detector stage let through is "high".
        """
        byte_low = float(self.cfg.phalp.byte_low_th)
        if byte_low < 0:
            return list(range(len(detections))), []
        high_th = float(self.cfg.phalp.low_th_c)
        high, low = [], []
        for i, d in enumerate(detections):
            conf = float(d.detection_data.get("conf", 1.0))
            (high if conf >= high_th else low).append(i)
        return high, low

    def _face_of(self, detection_data):
        """Returns (emb, quality, size_min) for a detection-data dict.

        ``size_min`` is the smaller side of the face crop in pixels --
        propagated to nn_matching so the cross-shot match can prefer
        bank entries with similar resolution.
        """
        face_dim = self._face_dim
        ed = detection_data.get("extra_data")
        if isinstance(ed, dict):
            emb = ed.get("face_emb")
            q = ed.get("face_quality", 0.0)
            s = float(ed.get("face_min_side", 0.0) or 0.0)
            if s == 0.0:
                fb = ed.get("face_bbox")
                if fb is not None:
                    fb = np.asarray(fb, dtype=np.float32).flatten()
                    if fb.size == 4:
                        s = float(min(fb[2] - fb[0], fb[3] - fb[1]))
            if emb is not None and np.asarray(emb).size == face_dim:
                return np.asarray(emb, dtype=np.float32), float(q), float(max(0.0, s))
        return np.zeros(face_dim, dtype=np.float32), 0.0, 0.0

    def _det_identity_features(self, detections, detection_indices):
        """(appe, face, face_q, face_size) arrays for a set of detections."""
        face_dim = self._face_dim
        appe = np.array([detections[i].detection_data['appe'] for i in detection_indices])
        triples = [self._face_of(detections[i].detection_data) for i in detection_indices]
        face = (np.stack([p[0] for p in triples], axis=0) if triples
                else np.zeros((0, face_dim), dtype=np.float32))
        face_q = np.array([p[1] for p in triples], dtype=np.float32)
        face_size = np.array([p[2] for p in triples], dtype=np.float32)
        return appe, face, face_q, face_size

    def _gated_metric(self, tracks, dets, track_indices, detection_indices):
        appe_emb = np.array([dets[i].detection_data['appe'] for i in detection_indices])
        loca_emb = np.array([dets[i].detection_data['loca'] for i in detection_indices])
        pose_emb = np.array([dets[i].detection_data['pose'] for i in detection_indices])
        uv_maps  = np.array([dets[i].detection_data['uv'] for i in detection_indices])
        _, face_emb, face_q, face_size = self._det_identity_features(dets, detection_indices)

        targets    = np.array([tracks[i].track_id for i in track_indices])
        # PHALP++: pass the Track objects themselves so nn_matching can
        # reach per-track memory banks for cross-shot matching.
        track_objs = [tracks[i] for i in track_indices]

        return self.metric.distance(
            [appe_emb, loca_emb, pose_emb, uv_maps, face_emb, face_q, face_size],
            targets,
            dims=[self.A_dim, self.P_dim, self.L_dim],
            phalp_tracker=self.phalp_tracker,
            tracks=track_objs,
        )

    # ------------------------------------------------------------ stage 1
    def _match(self, detections, detection_indices=None):
        if detection_indices is None:
            detection_indices = list(range(len(detections)))

        is_cross_shot = self._plus and int(self.cfg.phalp.shot) == 1

        # Tracks taking part in this frame's association.  Dormant tracks
        # (alive across a cut, not re-identified at the cut) have no valid
        # spatial state in the current shot: they only compete at shot
        # frames (memory matching) and through the re-id stage.
        confirmed_tracks = [i for i, t in enumerate(self.tracks)
                            if (t.is_confirmed() or t.is_tentative()) and (is_cross_shot or not t.dormant)]

        # At shot frames the cost matrix is built from d_mem (Eqs. 6-8),
        # which already gates sub-threshold pairs to INF; the cap only has
        # to sit above every reachable cosine cost.
        th = MEMORY_MATCH_MAX_DISTANCE if is_cross_shot else self.metric.matching_threshold

        # PHALP++: at shot frames (Sec. 3.3 of the paper) we use the
        # memory-bank cosine matching -- per-pair cosine similarity with a
        # threshold gate -- NOT Hungarian.  Set cfg.memory.cross_shot_match
        # to 'hungarian' to opt into the global one-to-one assignment
        # (kept for ablations / strict reading of Algorithm 1).
        cross_shot_match = str(self.mem.cross_shot_match).lower()
        if is_cross_shot and cross_shot_match in ("cosine", "greedy", "memory_bank"):
            matches, unmatched_tracks, unmatched_detections, cost_matrix = \
                linear_assignment.cosine_match(
                    self._gated_metric, th, self.tracks, detections, confirmed_tracks, detection_indices)
        else:
            matches, unmatched_tracks, unmatched_detections, cost_matrix = \
                linear_assignment.matching_simple(
                    self._gated_metric, th, self.max_age, self.tracks, detections, confirmed_tracks, detection_indices)

        track_gt   = [t.track_data['history'][-1]['ground_truth'] for i, t in enumerate(self.tracks) if t.is_confirmed() or t.is_tentative()]
        detect_gt  = [d.detection_data['ground_truth'] for i, d in enumerate(detections)]

        track_idt  = [i for i, t in enumerate(self.tracks) if t.is_confirmed() or t.is_tentative()]
        detect_idt = [i for i, d in enumerate(detections)]

        if(self.cfg.use_gt):
            matches = []
            for t_, t_gt in enumerate(track_gt):
                for d_, d_gt in enumerate(detect_gt):
                    if(t_gt==d_gt): matches.append([t_, d_])
            t_pool = [t_ for (t_, _) in matches]
            d_pool = [d_ for (_, d_) in matches]
            unmatched_tracks     = [t_ for t_ in track_idt if t_ not in t_pool]
            unmatched_detections = [d_ for d_ in detect_idt if d_ not in d_pool]
            return matches, unmatched_tracks, unmatched_detections, [cost_matrix, track_gt, detect_gt, track_idt, detect_idt]

        return matches, unmatched_tracks, unmatched_detections, [cost_matrix, track_gt, detect_gt, track_idt, detect_idt]

    # ------------------------------------------------------------ stage 1b
    def _match_low(self, detections, low_idx, unmatched_tracks):
        """Associate low-confidence detections with tracks left over from
        the first pass (ByteTrack).  Returns (matches, remaining_unmatched)."""
        cand = [i for i in unmatched_tracks if self.tracks[i].is_active()]
        if not cand:
            return [], unmatched_tracks
        matches, _, _, _ = linear_assignment.matching_simple(
            self._gated_metric, self.metric.matching_threshold, self.max_age,
            self.tracks, detections, cand, list(low_idx))
        taken = {t for t, _ in matches}
        return matches, [i for i in unmatched_tracks if i not in taken]

    # ------------------------------------------------------------ stage 2
    def _reid_memory(self, detections, unmatched_detections, unmatched_tracks, is_shot):
        """Face-first memory matching of unmatched detections against lost
        live tracks (non-shot frames) and the retired gallery (always).

        Returns ``(reid_live, reid_retired, unmatched_tracks,
        unmatched_detections, cost)`` where ``reid_live`` holds
        ``(track_idx, det_idx)`` and ``reid_retired`` holds
        ``(Track, det_idx)``.
        """
        mem      = self.mem
        use_appe = bool(mem.reid_use_appe)

        def _usable(t):
            return t.memory is not None and (t.memory.has_face() or (use_appe and t.memory.has_appe()))

        # At a shot frame every live track already went through the lenient
        # cross-shot pass; only the gallery is new evidence.
        cand_live = [] if is_shot else [i for i in unmatched_tracks
                                        if self.tracks[i].is_confirmed() and _usable(self.tracks[i])]
        cand_ret  = [t for t in self.retired_tracks if _usable(t)]
        cands     = [self.tracks[i] for i in cand_live] + cand_ret
        if not cands:
            return [], [], unmatched_tracks, unmatched_detections, None

        appe, face, face_q, face_size = self._det_identity_features(detections, unmatched_detections)
        cost = nn_matching.memory_cost(self.cfg, cands, appe, face, face_q,
                                       b_face_size=face_size,
                                       tau_face=float(mem.reid_face_sim_threshold),
                                       tau_appe=float(mem.reid_appe_sim_threshold),
                                       use_appe=use_appe,
                                       tau_q=float(mem.reid_min_face_quality))
        pairs = linear_assignment.greedy_match_from_cost(cost, MEMORY_MATCH_MAX_DISTANCE)

        reid_live, reid_retired = [], []
        for r, c in pairs:
            det_idx = unmatched_detections[c]
            if r < len(cand_live):
                reid_live.append((cand_live[r], det_idx))
            else:
                reid_retired.append((cand_ret[r - len(cand_live)], det_idx))

        taken_t = {t for t, _ in reid_live}
        taken_d = {d for _, d in reid_live} | {d for _, d in reid_retired}
        unmatched_tracks     = [i for i in unmatched_tracks if i not in taken_t]
        unmatched_detections = [d for d in unmatched_detections if d not in taken_d]
        return reid_live, reid_retired, unmatched_tracks, unmatched_detections, cost

    # ------------------------------------------------------------ stage 3
    def _merge_young_tracks(self, frame_t, matched_idx):
        """Absorb young tracks into lost / retired identities whose face bank
        they match (see module docstring).  Returns a list of merge dicts."""
        th      = float(self.mem.merge_face_sim_threshold)
        max_age = int(self.mem.merge_max_age)
        top_n   = int(self.mem.merge_top_n)

        young = [t for i, t in enumerate(self.tracks)
                 if i in matched_idx and not t.is_deleted()
                 and (frame_t - t.time_init) <= max_age
                 and t.memory is not None and t.memory.has_face()]
        if not young:
            return []

        olds = [t for i, t in enumerate(self.tracks)
                if i not in matched_idx and t.is_confirmed() and t.time_since_update >= 1
                and t.memory is not None and t.memory.has_face()]
        olds += [t for t in self.retired_tracks if t.memory is not None and t.memory.has_face()]
        if not olds:
            return []

        merges = []
        for y in sorted(young, key=lambda t: t.time_init):
            best, best_s = None, -1.0
            for o in olds:
                # The old identity must already have been lost when the
                # young track was born -- two tracks matched in the same
                # frame are two people, whatever their faces say.
                if o.time_init >= y.time_init or o.last_update_t >= y.time_init:
                    continue
                s = y.memory.face_bank_sim(o.memory, top_n=top_n)
                if s > best_s:
                    best, best_s = o, s
            if best is None or best_s < th:
                continue
            since_t = int(y.time_init)
            young_id, old_id = y.absorb(best)
            olds.remove(best)
            if best.retired:
                self.retired_tracks.remove(best)
            self.metric.rename_target(young_id, old_id)
            self.id_merges.append((int(young_id), int(old_id), since_t))
            merges.append({"young_id": int(young_id), "old_id": int(old_id),
                           "since": since_t, "sim": float(best_s),
                           "old_was_retired": bool(best.retired)})
        return merges

    # ------------------------------------------------------------ stage 4
    def _retire_or_delete(self, frame_t):
        retire    = self._plus and bool(self.mem.retire_tracks)
        min_faces = int(self.mem.retired_min_faces)
        max_kept  = int(self.mem.retired_max)
        keep = []
        for t in self.tracks:
            if not t.is_deleted():
                keep.append(t)
                continue
            if (retire and not t.merged and t.ever_confirmed
                    and t.memory is not None and t.memory.n_faces() >= min_faces):
                t.retire(frame_t)
                self.retired_tracks.append(t)
        self.tracks = keep
        if len(self.retired_tracks) > max_kept:
            self.retired_tracks.sort(key=lambda t: t.retired_at)
            self.retired_tracks = self.retired_tracks[-max_kept:]

    def _partial_fit(self):
        """Append every active track's latest prediction (and last face) to
        the metric's sample buffer."""
        face_dim = self._face_dim
        active = [t for t in self.tracks if t.is_active()]

        appe_features, loca_features, pose_features, uv_maps, targets = [], [], [], [], []
        face_features, face_qualities = [], []
        for track in active:
            pred = track.track_data['prediction']
            appe_features.append(pred['appe'][-1])
            loca_features.append(pred['loca'][-1])
            pose_features.append(pred['pose'][-1])
            uv_maps.append(pred['uv'][-1])
            targets.append(track.track_id)
            # PHALP++: the last face observation gives the intra-shot face
            # term (Eq. 5) something to compare against without a memory bank.
            emb, q, _ = self._face_of(track.track_data['history'][-1])
            face_features.append(emb)
            face_qualities.append(q)

        self.metric.partial_fit(
            np.asarray(appe_features),
            np.asarray(loca_features),
            np.asarray(pose_features),
            np.asarray(uv_maps),
            np.asarray(face_features) if face_features else np.zeros((0, face_dim), dtype=np.float32),
            np.asarray(face_qualities, dtype=np.float32),
            np.asarray(targets),
            [t.track_id for t in active],
        )

    def _initiate_track(self, detection, detection_id):
        new_track = Track(self.cfg, self._next_id, self.n_init, self.max_age,
                          detection_data=detection.detection_data,
                          detection_id=detection_id,
                          dims=[self.A_dim, self.P_dim, self.L_dim])
        new_track.add_predicted()
        self.tracks.append(new_track)
        self._next_id += 1

    def accumulate_vectors(self, track_ids, features="APL"):
        """Run the pose / location predictors for ``track_ids`` and append the
        predictions to each track."""
        if not track_ids:
            return
        n_hist = self.cfg.phalp.track_history
        t_features, l_time, p_features, l_features, confidence, p_data = [], [], [], [], [], []
        for track_idx in track_ids:
            track = self.tracks[track_idx]
            history = track.track_data['history']
            t_features.append([history[i]['time'] for i in range(n_hist)])
            l_time.append(track.time_since_update)
            if "L" in features:
                l_features.append(np.array([history[i]['loca'] for i in range(n_hist)]))
                confidence.append(np.array([history[i]['conf'] for i in range(n_hist)]))
            if "P" in features:
                p_features.append(np.array([history[i]['pose'] for i in range(n_hist)]))
                p_data.append([[d['xy'][0], d['xy'][1], d['scale'], d['scale'], d['time'], track.track_id]
                               for d in history])

        l_time     = np.array(l_time)
        t_features = np.array(t_features)
        p_pred = l_pred = None
        with torch.no_grad():
            if "P" in features:
                p_pred = self.phalp_tracker.forward_for_tracking(
                    [np.array(p_features), np.array(p_data), t_features], "P", l_time)
            if "L" in features:
                l_pred = self.phalp_tracker.forward_for_tracking(
                    [np.array(l_features), t_features, np.array(confidence)], "L", l_time)

        for p_id, track_idx in enumerate(track_ids):
            self.tracks[track_idx].add_predicted(pose=p_pred[p_id] if p_pred is not None else None,
                                                 loca=l_pred[p_id] if l_pred is not None else None)
