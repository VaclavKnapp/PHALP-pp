"""
Modified code from https://github.com/nwojke/deep_sort
"""

import copy
from collections import deque

import numpy as np
import scipy.signal as signal
from scipy.ndimage import gaussian_filter1d

from phalppp.phalp.trackers.memory_bank import TrackMemoryBank


def _is_memory_enabled(cfg) -> bool:
    """True iff the PHALP++ memory bank should be populated for this run."""
    return bool(cfg.memory.enabled) or str(cfg.phalp.mode) == "phalp_plus"


def _is_face_enabled(cfg) -> bool:
    """True iff face embeddings are being produced for each detection."""
    return bool(cfg.face.enabled) or str(cfg.phalp.mode) in ("face", "phalp_plus")


def _extract_face_from_detection(detection_data, face_dim):
    """Return (face_emb, face_quality, face_size_min) from a detection_data dict.

    Reads the extra_data channel written by PHALPPlus.run_additional_models.
    Falls back to zero embedding + 0 quality + 0 size when the detection has
    no face.  ``face_size_min`` is the smaller side of the face crop in
    pixels; used by the size-aware memory-bank matching.
    """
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


class TrackState:
    """
    Enumeration type for the single target track state. Newly created tracks are
    classified as `tentative` until enough evidence has been collected. Then,
    the track state is changed to `confirmed`. Tracks that are no longer alive
    are classified as `deleted` to mark them for removal from the set of active
    tracks.

    """

    Tentative = 1
    Confirmed = 2
    Deleted   = 3


class Track:
    """A single tracked person.

    PHALP++ lifecycle additions
    ---------------------------
    * ``dormant`` -- the track was alive across a shot cut but could not be
      re-identified at the cut.  Its spatial state (location / pose
      predictions) belongs to the previous shot and is meaningless now, so
      the tracker keeps it out of the spatial (intra-shot) association and
      only lets identity evidence (face / appearance memory) revive it.
    * ``retired`` -- the track exceeded ``max_age`` but holds a face memory.
      The tracker keeps it in a gallery for long-term re-identification;
      ``reactivate`` re-seeds it from a new detection, keeping its id.
    * ``pending_backfill`` -- set when a tentative track is promoted by a
      merge, so the output writer can back-fill the frames it already lived.
    """

    def __init__(self, cfg, track_id, n_init, max_age, detection_data, detection_id=None, dims=None):
        self.cfg               = cfg
        self.track_id          = track_id
        self.hits              = 1
        self.age               = 1
        self.time_since_update = 0
        self.state             = TrackState.Tentative

        self._n_init           = n_init
        self._max_age          = max_age

        if(dims is not None):
            self.A_dim = dims[0]
            self.P_dim = dims[1]
            self.L_dim = dims[2]

        # The seed detection dict is shared with the Detection object (and
        # therefore with whatever the caller recorded for this frame); the
        # shot-change path rewrites ``loca`` in place, so own a copy.
        detection_data         = copy.deepcopy(detection_data)
        self.time_init         = detection_data["time"]
        self.last_update_t     = int(detection_data["time"])

        # ---- PHALP++ lifecycle flags ---------------------------------------
        self.dormant           = False
        self.retired           = False
        self.retired_at        = None
        self.pending_backfill  = 0
        self.ever_confirmed    = False   # was Confirmed at some point (retirement eligibility)
        self.merged            = False   # absorbed into another identity (never retired)

        self._seed_spatial_state(detection_data)

        # ---- PHALP++: quality-aware memory bank (Sec. 3.3 of the paper) ----
        # The bank is opt-in: only populated when mode='phalp_plus' (or memory.enabled=True)
        # so base PHALP and 'face' mode remain memory-free.
        self.memory = None
        if _is_memory_enabled(self.cfg):
            self.memory = TrackMemoryBank(self.cfg.memory)
            self.memory.bind_face_threshold(self.cfg.face.quality_threshold)
            # Seed with the creating detection (same as history/prediction seeding above).
            self._memory_update_from(detection_data)

        # if the track is initialized by detection with annotation, then we set the track state to confirmed
        if len(detection_data['annotations'])>0:
            self._confirm()

    def _confirm(self):
        self.state = TrackState.Confirmed
        self.ever_confirmed = True

    # ------------------------------------------------------------------ seed
    def _seed_spatial_state(self, detection_data):
        """(Re)initialise the history / prediction buffers from one detection."""
        self.track_data        = {"history": deque(maxlen=self.cfg.phalp.track_history) , "prediction":{}}
        for _ in range(self.cfg.phalp.track_history):
            self.track_data["history"].append(detection_data)

        self.track_data['prediction']['appe'] = deque([detection_data['appe']], maxlen=self.cfg.phalp.n_init+1)
        self.track_data['prediction']['loca'] = deque([detection_data['loca']], maxlen=self.cfg.phalp.n_init+1)
        self.track_data['prediction']['pose'] = deque([detection_data['pose']], maxlen=self.cfg.phalp.n_init+1)
        self.track_data['prediction']['uv']   = deque([copy.deepcopy(detection_data['uv'])], maxlen=self.cfg.phalp.n_init+1)

    def _memory_update_from(self, detection_data, skip_appe=False):
        """Push one associated detection into the memory bank (Eqs. 9, 10).

        ``skip_appe`` withholds the appearance embedding (the detection is
        heavily overlapped by another person, so its texture is not its own).
        """
        if self.memory is None:
            return
        f_emb, f_q, f_size = None, 0.0, 0.0
        if _is_face_enabled(self.cfg):
            f_emb, f_q, f_size = _extract_face_from_detection(detection_data, int(self.cfg.face.embedding_dim))
        self.memory.update(
            face_emb=f_emb if f_q > 0 else None,
            face_quality=f_q,
            appe_emb=None if skip_appe else detection_data['appe'],
            appe_quality=float(detection_data.get('conf', 1.0)),
            time=int(detection_data['time']),
            face_size_min=f_size,
        )

    def predict(self, phalp_tracker, increase_age=True):
        if(increase_age):
            self.age += 1; self.time_since_update += 1

    def add_predicted(self, appe=None, pose=None, loca=None, uv=None):
        appe_predicted = copy.deepcopy(appe.numpy()) if(appe is not None) else copy.deepcopy(self.track_data['history'][-1]['appe'])
        loca_predicted = copy.deepcopy(loca.numpy()) if(loca is not None) else copy.deepcopy(self.track_data['history'][-1]['loca'])
        pose_predicted = copy.deepcopy(pose.numpy()) if(pose is not None) else copy.deepcopy(self.track_data['history'][-1]['pose'])

        self.track_data['prediction']['appe'].append(appe_predicted)
        self.track_data['prediction']['loca'].append(loca_predicted)
        self.track_data['prediction']['pose'].append(pose_predicted)

    def _mix_texture(self, conf):
        """PHALP's running UV-texture estimate: texels seen in both the
        prediction and the new observation are blended with weight
        ``alpha * conf^2``; texels seen on one side only are copied."""
        uv_old = self.track_data['prediction']['uv'][-1]
        uv_new = self.track_data['history'][-1]['uv']
        alpha = self.cfg.phalp.alpha * (conf ** 2)
        ones_old = np.repeat(uv_old[3:, :, :] == 1, 3, 0)
        ones_new = np.repeat(uv_new[3:, :, :] == 1, 3, 0)
        both     = np.logical_and(ones_old, ones_new)
        either   = np.logical_or(ones_old, ones_new)
        old_only = np.logical_and(np.logical_not(both), ones_old)
        new_only = np.logical_and(np.logical_not(both), ones_new)
        rgb  = np.zeros((3, 256, 256))
        mask = np.zeros((1, 256, 256)) - 1
        mask[either[:1, :, :]] = 1.0
        rgb[both]     = (1 - alpha) * uv_old[:3, :, :][both] + alpha * uv_new[:3, :, :][both]
        rgb[old_only] = uv_old[:3, :, :][old_only]
        rgb[new_only] = uv_new[:3, :, :][new_only]
        return np.concatenate((rgb, mask), 0)

    def update(self, detection, detection_id, shot, skip_appe=False):
        """Associate ``detection`` with this track.

        ``shot == 1`` re-anchors the location history on the new detection
        (shot change, or a long gap bridged by re-identification).
        ``skip_appe`` keeps the detection's appearance out of the memory bank
        (occluded or low-confidence detection).
        """
        self.track_data["history"].append(copy.deepcopy(detection.detection_data))
        if(shot==1):
            for tx in range(self.cfg.phalp.track_history):
                self.track_data["history"][-1-tx]['loca'] = copy.deepcopy(detection.detection_data['loca'])

        if("T" in self.cfg.phalp.predict):
            self.track_data['prediction']['uv'].append(self._mix_texture(detection.detection_data['conf']))
        else:
            self.track_data['prediction']['uv'].append(self.track_data['history'][-1]['uv'])

        self.hits += 1
        self.time_since_update = 0
        self.last_update_t = int(detection.detection_data['time'])
        self.dormant = False
        if self.state == TrackState.Tentative and self.hits >= self._n_init:
            self._confirm()

        # if the detection has annotation, then we set the track state to confirmed
        if len(detection.detection_data['annotations'])>0:
            self._confirm()

        # ---- PHALP++: populate the memory bank after each successful association
        # (Eqs. 9 and 10 of the paper).  Unlike the history deque, the memory
        # bank persists the best observations over the track's full lifetime.
        self._memory_update_from(detection.detection_data, skip_appe=skip_appe)

    # ------------------------------------------------------- PHALP++ lifecycle
    def reactivate(self, detection, frame_t):
        """Revive a retired track from a fresh detection.

        Keeps the id and the memory bank; the spatial state (history /
        prediction buffers) is re-seeded from ``detection`` exactly like a
        brand-new track, because the old one is ``max_age`` frames stale.
        The track is immediately Confirmed -- its identity rests on the
        accumulated face evidence, not on ``n_init`` fresh hits.
        """
        detection_data = copy.deepcopy(detection.detection_data)
        self._seed_spatial_state(detection_data)
        self.hits += 1
        self.age += 1
        self.time_since_update = 0
        self.last_update_t = int(detection_data['time'])
        self._confirm()
        self.dormant = False
        self.retired = False
        self.retired_at = None
        self._memory_update_from(detection_data)

    def absorb(self, other):
        """Take over ``other``'s identity.

        ``self`` is a young track that turned out to be the same person as
        the older, currently lost ``other``: ``self`` keeps its (fresh, valid)
        spatial state but adopts ``other``'s id, memory bank and hit count.
        ``other`` is marked Deleted.  Returns ``(young_id, old_id)``.
        """
        young_id, old_id = self.track_id, other.track_id
        self.track_id = other.track_id
        if self.memory is not None and other.memory is not None:
            self.memory.merge_from(other.memory)
        if self.state == TrackState.Tentative:
            # Frames lived as a tentative track were never written out.
            self.pending_backfill = max(0, min(self.hits - 1, self.cfg.phalp.track_history - 1))
        self._confirm()
        self.hits += other.hits
        self.time_init = min(self.time_init, other.time_init)
        self.dormant = False
        other.state = TrackState.Deleted
        other.dormant = False
        other.merged = True
        return young_id, old_id

    def retire(self, frame_t):
        """Move the track to the long-term gallery: keep id + memory, drop the
        (large) per-frame history so thousands of retired identities stay cheap."""
        self.retired = True
        self.retired_at = int(frame_t)
        self.dormant = False
        self.state = TrackState.Deleted
        self.track_data = {"history": deque(maxlen=self.cfg.phalp.track_history), "prediction": {}}

    def mark_missed(self):
        """Mark this track as missed (no association at the current time step).
        """
        if self.state == TrackState.Tentative:
            self.state = TrackState.Deleted
        elif self.time_since_update > self._max_age:
            self.state = TrackState.Deleted

    def is_tentative(self):
        """Returns True if this track is tentative (unconfirmed).
        """
        return self.state == TrackState.Tentative

    def is_confirmed(self):
        """Returns True if this track is confirmed."""
        return self.state == TrackState.Confirmed

    def is_deleted(self):
        """Returns True if this track is dead and should be deleted."""
        return self.state == TrackState.Deleted

    def is_active(self):
        """Live (confirmed or tentative) and taking part in spatial matching."""
        return (self.state in (TrackState.Confirmed, TrackState.Tentative)) and not self.dormant

    def smooth_bbox(self, bbox):
        kernel_size = 5
        sigma       = 3
        bbox        = np.array(bbox)
        smoothed    = np.array([signal.medfilt(param, kernel_size) for param in bbox.T]).T
        out         = np.array([gaussian_filter1d(traj, sigma) for traj in smoothed.T]).T
        return list(out)
