"""
Modified code from https://github.com/nwojke/deep_sort

PHALP++ additions
-----------------
* Face distance as a 5th modality (Eq. 5 of the paper).  When the face
  quality score q_j is below tau_q we set d_face = 0, which is the neutral
  element of the multiplicative cost: the system degrades gracefully to the
  baseline modalities.  When a track has accumulated multiple face
  observations we take the minimum cosine distance over its stored history
  (Eq. 4), which for a track with a memory bank means the whole face bank.
* Memory-bank matching (Eqs. 6, 7, 8 and Algorithm 1).  At a shot boundary
  (cfg.phalp.shot == 1 with mode='phalp_plus') the cost matrix is computed
  at the `distance()` level bypassing the per-track NN-sampling loop: for
  each (track, detection) pair we use the stored memory bank via a
  hierarchical policy:
    - Face primary:    1 - sim_face if sim_face >= tau_face else INF
    - Appearance fallback: 1.5 * (1 - sim_appe) if sim_appe >= tau_appe else INF
  The same cost (`memory_cost`) is reused by the tracker's every-frame
  re-identification of lost / retired tracks, with its own thresholds.

All mode routing is driven by `cfg.phalp.mode`
(``'vanilla' | 'face' | 'phalp_plus'``) plus the per-frame shot flag.
"""

import copy

import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

INF_COST = 1e8

# Baseline PHALP cost recipes: (betas, c, pose_clamp).
_RECIPES = {
    "EQ_010": ([3.8303, 1.5207, 0.4930, 4.5831], 1, 1.2),
    "EQ_019": ([4.0536, 1.3070, 0.3792, 4.1658], 1, 1.5),
}
# EQ_010 at a shot frame: location / nearness are switched off.
_EQ_010_SHOT_BETAS = [7.8303, 1.5207, 1e100, 1e100]

# Ablation modes that return one raw component instead of the full cost.
_SINGLE_COMPONENT = ("A0", "P0", "L0", "LC", "N0", "NC")


def _pdist_l2(a, b):
    """Pair-wise squared L2 distances between row vectors of `a` and `b`."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a2, b2 = np.square(a).sum(axis=1), np.square(b).sum(axis=1)
    r2 = -2.0 * np.dot(a, b.T) + a2[:, None] + b2[None, :]
    r2 = np.clip(r2, 0.0, float(np.inf))
    return r2


def _l2_normalize_rows(x, eps=1e-8):
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    if x.ndim == 1:
        n = float(np.linalg.norm(x))
        return x / n if n > eps else x
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n = np.where(n < eps, 1.0, n)
    return x / n


def _mode(cfg):
    return str(cfg.phalp.mode)


def _face_enabled(cfg):
    return bool(cfg.face.enabled) or _mode(cfg) in ("face", "phalp_plus")


def _face_dim(cfg):
    return int(cfg.face.embedding_dim)


def sanitize_cost(cost):
    """Replace NaN / +-inf entries by INF_COST.

    A NaN cost is *not* "unknown" to the Hungarian solver -- `nan > th` is
    False, so a NaN survives the threshold clip and the assignment treats it
    as the cheapest possible pair.  Upstream PHALP mapped NaN to 0 via
    ``np.nan_to_num``, which turned every numerically broken track (e.g. a
    negative camera depth from a garbage crop makes ``log`` return NaN in the
    location predictor) into a black hole that steals an arbitrary detection
    every frame.  Mapping to INF makes such pairs simply unmatched.
    """
    cost = np.asarray(cost, dtype=np.float64)
    bad = ~np.isfinite(cost)
    if bad.any():
        cost = cost.copy()
        cost[bad] = INF_COST
    return cost


# ---------------------------------------------------------------------------
# Face term -- intra-shot  (replaces the paper's `(1 + beta * d_face)`)
# ---------------------------------------------------------------------------
#
# Why we don't use Eq. 5 verbatim
# -------------------------------
# The paper's intra-shot face term `D_face *= (1 + beta_4 * d_face)` is
# multiplicative on `d_face = 1 - sim`, so it can ONLY raise the cost.  On
# noisy footage where ArcFace embeddings of the same person frequently land
# at sim ~= 0.5 (mid range), the term contributes a ~3x cost multiplier
# even when the spatial / pose / appearance terms agree perfectly -- which
# can push the cost past `hungarian_th`, breaking otherwise-fine intra-shot
# matches.  (Verified by comparing PHALP++ vs Vanilla cost matrices on
# Holly s03 frame 1198.)
#
# What the new term does
# ----------------------
# We turn the face from a one-sided penalty into a SIGNED, BOUNDED, QUALITY
# GATED multiplier:
#
#     sim > 0.5  ->  multiplier < 1   (REWARD, cost shrinks: face confidently
#                                       agrees -> match more strongly)
#     sim < 0.5  ->  multiplier > 1   (PENALTY, cost grows: face confidently
#                                       disagrees -> match less likely)
#     sim ~= 0.5 ->  multiplier ~= 1  (NEUTRAL, no effect)
#     low quality face -> multiplier ~= 1 (no influence)
#     multiplier always clamped to [1 - max_dev, 1 + max_dev]
#
# Effect: noisy faces never break otherwise-good matches.  Confident face
# evidence ADDS information by both rewarding correct matches and
# penalising clearly wrong ones.  This is the "more cues -> better
# predictions" property a multiplicative-only term lacks.


def _sample_face_bank(a_face, a_face_q, tau_q_min):
    """Admissible faces from the NN sample buffer (mode='face', no memory)."""
    if a_face is None:
        return None
    keep = []
    for fe, fq in zip(a_face, a_face_q):
        if fe is None or fq is None or float(fq) < tau_q_min:
            continue
        fe = np.asarray(fe, dtype=np.float32)
        if fe.size == 0 or float(np.linalg.norm(fe)) < 1e-3:
            continue
        keep.append(fe)
    if not keep:
        return None
    return _l2_normalize_rows(np.stack(keep, axis=0))


def _face_multiplier_intra_shot(cfg, track, a_face, a_face_q, b_face_n, b_face_q,
                                 out_sims=None):
    """Per-detection face cost multiplier (n_dets,) in [1-max_dev, 1+max_dev].

    If ``out_sims`` is a ``np.ndarray`` of shape ``(n_dets,)`` it is filled
    in-place with the per-detection face similarity (max cosine vs the
    track's bank), or NaN where no comparison was possible. This lets the
    caller capture the underlying signal so a tuner can replay alternative
    multiplier formulas offline.

    Returns 1.0 (neutral, no effect) when:
      - the detection's face quality is below ``tau_q_min`` (= cfg.face.quality_threshold), OR
      - the track has no usable face history (memory bank empty + no
        admissible faces in the nn_matching sample buffer).

    Otherwise computes:
        quality      = clamp((face_q - tau_q_min) / (tau_q_strong - tau_q_min), 0, 1)
        beta_eff     = beta_face * quality
        sim          = max cosine sim of detection face vs track's stored faces
        d_signed     = sim - sim_neutral             (positive = match, negative = mismatch)
        raw_mult     = 1 - beta_eff * d_signed        (signed, can REDUCE or INCREASE cost)
        multiplier   = clamp(raw_mult, 1-max_dev, 1+max_dev)
    """
    n_dets = b_face_n.shape[0]
    out = np.ones(n_dets, dtype=np.float32)
    if n_dets == 0:
        return out

    face_cfg     = cfg.face
    beta_face    = float(face_cfg.beta_face)
    tau_q_min    = float(face_cfg.quality_threshold)
    tau_q_strong = float(face_cfg.tau_q_strong)
    sim_neutral  = float(face_cfg.face_sim_neutral)
    max_dev      = float(face_cfg.face_max_dev)

    # Memory bank (persistent, mode='phalp_plus'), else the sample buffer.
    bank = getattr(track, "memory", None) if track is not None else None
    has_bank = bank is not None and bank.has_face()
    sample_bank = None if has_bank else _sample_face_bank(a_face, a_face_q, tau_q_min)
    if not has_bank and sample_bank is None:
        return out  # nothing to compare against -> no face contribution

    q_range = max(tau_q_strong - tau_q_min, 1e-6)

    for j in range(n_dets):
        fq = float(b_face_q[j])
        if fq < tau_q_min:
            if out_sims is not None:
                out_sims[j] = np.nan
            continue   # noisy face -> neutral (no contribution)

        # Quality-weighted strength of the face term
        quality  = min(1.0, max(0.0, (fq - tau_q_min) / q_range))
        beta_eff = beta_face * quality

        # sim_face = max cosine sim against the relevant bank
        if has_bank:
            sims = bank.face_all_sims(b_face_n[j])
            sim  = float(np.max(sims)) if sims.size else -1.0
        else:
            sim  = float(np.max(sample_bank @ b_face_n[j]))

        if out_sims is not None:
            out_sims[j] = sim

        if sim < -0.5:
            continue   # no usable evidence

        # Signed contribution: positive when sim > neutral (REWARD),
        # negative when sim < neutral (PENALTY).
        d_signed = sim - sim_neutral
        raw_mult = 1.0 - beta_eff * d_signed
        out[j]   = max(1.0 - max_dev, min(1.0 + max_dev, raw_mult))

    return out


# ---------------------------------------------------------------------------
# Memory-bank cost  (Eqs. 6, 7, 8 + hierarchy)
# ---------------------------------------------------------------------------


def memory_cost(cfg, tracks, b_appe, b_face, b_face_q, b_face_size=None,
                tau_face=None, tau_appe=None, use_appe=True, tau_q=None):
    """Memory-bank distance between ``tracks`` and a set of detections.

    Used at shot-change frames (Algorithm 1, else branch) and for the
    tracker's lost/retired-track re-identification.

    Parameters
    ----------
    tau_face, tau_appe : float or None
        Acceptance thresholds.  ``None`` -> ``cfg.memory.face_sim_threshold``
        / ``cfg.memory.appe_sim_threshold``.
    tau_q : float or None
        Minimum detection face quality for a face comparison.  ``None`` ->
        ``cfg.face.quality_threshold``.
    use_appe : bool
        Allow the appearance fallback (Eq. 8) for pairs where no face
        comparison is possible.  Re-identification of long-lost tracks is
        safer face-only.
    b_face_size : optional (n_dets,) array
        Smaller-side pixel size of each detection's face crop.  When
        supplied, face matching against each track's bank uses
        ``size_aware_max_similarity`` so a query face is compared against
        bank faces of similar resolution.
    """
    n_tracks = len(tracks) if tracks is not None else 0
    n_dets = len(b_appe) if b_appe is not None else 0

    cost = np.full((n_tracks, n_dets), INF_COST, dtype=np.float32)
    if n_tracks == 0 or n_dets == 0:
        return cost

    mem = cfg.memory
    tau_q     = float(cfg.face.quality_threshold if tau_q is None else tau_q)
    tau_face  = float(mem.face_sim_threshold if tau_face is None else tau_face)
    tau_appe  = float(mem.appe_sim_threshold if tau_appe is None else tau_appe)
    appe_mul  = float(mem.appe_distance_scale)
    face_topk = int(mem.face_top_k)
    size_w    = float(mem.face_size_weight)

    b_face_n  = _l2_normalize_rows(b_face)
    b_appe_n  = _l2_normalize_rows(b_appe)
    det_face_valid = (np.asarray(b_face_q, dtype=np.float32) >= tau_q)
    if b_face_size is None:
        b_face_size_arr = np.zeros(n_dets, dtype=np.float32)
    else:
        b_face_size_arr = np.asarray(b_face_size, dtype=np.float32)

    for i, track in enumerate(tracks):
        bank = getattr(track, "memory", None)
        if bank is None:
            continue
        track_has_face = bank.has_face()
        track_has_appe = bank.has_appe() and use_appe

        for j in range(n_dets):
            # 1. Face primary -- Eq. 7 of the paper, with size-aware ranking
            if track_has_face and det_face_valid[j]:
                if b_face_size_arr[j] > 0:
                    sim_f = bank.face_size_aware_sim(
                        b_face_n[j],
                        q_size_min=float(b_face_size_arr[j]),
                        top_k=face_topk,
                        size_weight=size_w,
                    )
                else:
                    sim_f = bank.face_max_sim(b_face_n[j], top_k=face_topk)
                if sim_f >= tau_face:
                    cost[i, j] = max(0.0, 1.0 - sim_f)
                    continue
                # Strict hierarchy: a face exists on both sides but the
                # similarity is too low -- do NOT fall through to
                # appearance.  Eq. 7 says "infinity" in this case.
                cost[i, j] = INF_COST
                continue

            # 2. Appearance fallback -- Eq. 8 of the paper
            if track_has_appe:
                sim_a = bank.appe_max_sim(b_appe_n[j])
                if sim_a >= tau_appe:
                    cost[i, j] = appe_mul * max(0.0, 1.0 - sim_a)
                    continue

            # 3. Neither modality crosses threshold -- INF (new track)
            cost[i, j] = INF_COST

    return cost


# Backwards-compatible name used by the tuning scripts.
_cross_shot_cost = memory_cost


# ---------------------------------------------------------------------------
# Intra-shot pairwise distance -- building blocks
# ---------------------------------------------------------------------------


def _unpack_samples(a):
    """Track-side sample buffer -> (appe, loca, pose, uv, face list, face_q list).

    Each sample is ``[appe, loca, pose, uv, face?, face_q?]``; the face slots
    are PHALP++ additions and may be missing in legacy buffers.
    """
    appe, loca, pose, uv, face, face_q = [], [], [], [], [], []
    for s in a:
        appe.append(s[0])
        loca.append(s[1])
        pose.append(s[2])
        uv.append(s[3])
        face.append(s[4] if len(s) >= 5 else None)
        face_q.append(s[5] if len(s) >= 6 else 0.0)
    return np.asarray(appe), np.asarray(loca), np.asarray(pose), np.asarray(uv), face, face_q


def _unpack_detections(cfg, b):
    """Detection bundle -> (appe, loca, pose, uv, face, face_q); zero faces for
    legacy callers that pass only the first four slots."""
    appe, loca, pose, uv = (np.asarray(b[k]) for k in range(4))
    if len(b) >= 6:
        face, face_q = np.asarray(b[4]), np.asarray(b[5])
    else:
        face   = np.zeros((len(appe), _face_dim(cfg)), dtype=np.float32)
        face_q = np.zeros(len(appe), dtype=np.float32)
    return appe, loca, pose, uv, face, face_q


def _location_terms(a_loca, b_loca):
    """PHALP's location / nearness terms between samples and detections.

    Returns ``(loc_distance, c_xy, n_log, c_nlog)``, each (n_s, n_d):
      loc_distance -- image-plane distance of the root joint,
      c_xy         -- the track's location prediction interval (per sample),
      n_log        -- |log depth ratio| between sample and detection,
      c_nlog       -- the track's depth prediction interval (per sample).
    """
    n_d = len(b_loca)
    track_loc  = np.reshape(a_loca[:, :-9], (-1, 45, 2))[:, 44, :]
    detect_loc = np.reshape(b_loca[:, :-9], (-1, 45, 2))[:, 44, :]
    loc_distance = np.sqrt(_pdist_l2(track_loc, detect_loc))

    al = np.reshape(a_loca[:, -9:], (-1, 3, 3))
    bl = np.reshape(b_loca[:, -9:], (-1, 3, 3))
    c_xy = np.sqrt(al[:, [1], 0] ** 2 + al[:, [1], 1] ** 2)
    c_xy = np.tile(c_xy, (1, n_d))

    al_nearness = al[:, [0], -1]
    bl_nearness = bl[:, [0], -1]
    cl_nearness = al[:, [1], -1]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        nearness       = np.matmul(al_nearness, 1.0 / bl_nearness.T)
        far            = nearness > 1
        nearness[far]  = 1.0 / nearness[far]
        n_log          = -np.log(nearness)
        cn_log         = np.abs(np.log(1.0 / cl_nearness))
    c_nlog = np.tile(cn_log, (1, n_d))
    return loc_distance, c_xy, n_log, c_nlog


def _texture_distance(cfg, phalp_tracker, a_uv, b_uv):
    """(n_s, n_d) HMAR texture distance between track samples and detections.

    Uses the tracker's batched autoencoder path when available (one forward
    pass per track instead of one per (sample, detection) pair), and falls
    back to the original per-pair loop for custom trackers that only expose
    ``get_uv_distance``.
    """
    n_s, n_d = len(a_uv), len(b_uv)
    r_texture = np.zeros((n_s, n_d))
    if n_s == 0 or n_d == 0:
        return r_texture
    eq_021 = cfg.phalp.distance_type == "EQ_021"

    batch_fn = getattr(phalp_tracker, "get_uv_distance_batch", None)
    if batch_fn is not None:
        ii, jj = np.meshgrid(np.arange(n_s), np.arange(n_d), indexing="ij")
        dist, cov = batch_fn(a_uv, b_uv, ii.ravel(), jj.ravel())
        r_texture = np.asarray(dist, dtype=np.float64).reshape(n_s, n_d)
        if eq_021:
            r_texture = r_texture * np.exp((1 - np.asarray(cov, dtype=np.float64).reshape(n_s, n_d)) / 2)
        return r_texture

    for ix in range(n_s):
        for iy in range(n_d):
            accc = copy.deepcopy(a_uv[ix])
            bccc = copy.deepcopy(b_uv[iy])
            xu, yu, cu = phalp_tracker.get_uv_distance(accc, bccc)
            r_texture[ix, iy] = np.sum((xu - yu) ** 2) * 100
            if eq_021:
                r_texture[ix, iy] *= np.exp((1 - cu) / 2)
    return r_texture


def _recipe(cfg):
    """(betas, c, pose_clamp) for ``cfg.phalp.distance_type`` with the
    optional per-component overrides from cfg.phalp applied."""
    try:
        betas, c, pose_clamp = _RECIPES[cfg.phalp.distance_type]
    except KeyError:
        raise Exception("Unknown distance type: {}".format(cfg.phalp.distance_type))
    betas = list(betas)
    if cfg.phalp.distance_type == "EQ_010" and int(cfg.phalp.shot) == 1:
        betas = list(_EQ_010_SHOT_BETAS)
    for k, key in enumerate(("beta_appe", "beta_pose", "beta_loc", "beta_near")):
        override = getattr(cfg.phalp, key, None)
        if override is not None:
            betas[k] = float(override)
    pc = getattr(cfg.phalp, "pose_clamp", None)
    if pc is not None:
        pose_clamp = float(pc)
    return betas, c, pose_clamp


def _pdist(cfg, a, b, dims, phalp_tracker, track=None, out_components=None):
    """Pairwise cost between a single track's sample history and all detections.

    `a`     -- list of sample entries, each a list `[appe, loca, pose, uv, face?]`.
    `b`     -- detection bundle `[appe, loca, pose, uv, face, face_q]`
               (the last two are introduced by PHALP++; legacy callers may
               pass only the first four).
    `track` -- Track object for this row (for the PHALP++ memory bank).

    If ``out_components`` is a dict, this populates two keys before applying
    the PHALP++ face multiplier:
      * ``base_min``: shape (n_dets,) -- ``ruv2.min(axis=0)`` BEFORE the
        face term.  This is the unmultiplied per-detection cost component.
      * ``face_sim``: shape (n_dets,) -- per-detection face cosine sim used
        by the multiplier (NaN where no comparison was possible).
    Both are downstream side-channels for offline tuning.
    """
    a_appe, a_loca, a_pose, a_uv, a_face, a_face_q = _unpack_samples(a)
    b_appe, b_loca, b_pose, b_uv, b_face, b_face_q = _unpack_detections(cfg, b)
    n_dets = len(b_appe)

    # ---------------- baseline PHALP components --------------------------
    pose_distance = phalp_tracker.get_pose_distance(a_pose, b_pose)
    loc_distance, c_xy, n_log, c_nlog = _location_terms(a_loca, b_loca)

    if "T" in cfg.phalp.predict:
        r_texture = _texture_distance(cfg, phalp_tracker, a_uv, b_uv)
    elif "A" in cfg.phalp.predict:
        r_texture = _pdist_l2(a_appe / 10**3, b_appe / 10**3)
    else:
        r_texture = np.zeros((len(a_appe), n_dets))

    # Single-component return paths (used only by the ablation scripts).
    dtype = cfg.phalp.distance_type
    if dtype in _SINGLE_COMPONENT:
        component = {"A0": r_texture, "P0": pose_distance, "L0": loc_distance,
                     "LC": c_xy, "N0": n_log, "NC": c_nlog}[dtype]
        return sanitize_cost(component)

    betas, c, pose_clamp = _recipe(cfg)
    if dtype == "EQ_010" and int(cfg.phalp.shot) == 1:
        r_texture = _pdist_l2(a_appe / 10**3, b_appe / 10**3)
    pose_distance[pose_distance > pose_clamp] = pose_clamp

    with np.errstate(over="ignore", invalid="ignore"):
        xy_cxy_distance   = loc_distance / (0.1 + c * np.tanh(c_xy)) / betas[2]
        n_cn_log_distance = n_log      / (0.1 + c * np.tanh(c_nlog)) / betas[3]
        ruv2 = ((1 + r_texture * betas[0])
                * (1 + pose_distance * betas[1])
                * np.exp(xy_cxy_distance)
                * np.exp(n_cn_log_distance))

    # ---------------- offline-tuning side-channel ------------------------
    # Save the RAW per-sample components (texture, pose, loc, c_xy, n_log,
    # c_nlog) so an offline tuner can replay any choice of betas + face
    # multiplier params.  All arrays are float32 to keep the pkl small.
    if out_components is not None:
        out_components["base_min"] = np.maximum(0.0, sanitize_cost(ruv2).min(axis=0))
        out_components["raw"] = {
            "texture": np.asarray(r_texture,     dtype=np.float32),    # (n_s, n_d)
            "pose":    np.asarray(pose_distance, dtype=np.float32),    # (n_s, n_d)
            "loc":     np.asarray(loc_distance,  dtype=np.float32),    # (n_s, n_d)
            "c_xy":    np.asarray(c_xy[:, 0],    dtype=np.float32),    # (n_s,)
            "n_log":   np.asarray(n_log,         dtype=np.float32),    # (n_s, n_d)
            "c_nlog":  np.asarray(c_nlog[:, 0],  dtype=np.float32),    # (n_s,)
            "betas":   list(map(float, betas)),
            "c":       float(c),
            "distance_type": str(dtype),
            "pose_clamp":    float(pose_clamp),
        }

    # ---------------- PHALP++: face term (replaces Eq. 5's `(1+beta·d_face)`)
    if _face_enabled(cfg) and b_face.size > 0:
        face_sims = (np.full(n_dets, np.nan, dtype=np.float32)
                     if out_components is not None else None)
        face_mult = _face_multiplier_intra_shot(
            cfg, track, a_face, a_face_q, _l2_normalize_rows(b_face), b_face_q,
            out_sims=face_sims,
        )
        if out_components is not None:
            out_components["face_sim"] = face_sims
        # Broadcast across the track-sample axis (min-over-samples later).
        ruv2 = ruv2 * face_mult[None, :]
    elif out_components is not None:
        out_components["face_sim"] = np.full(n_dets, np.nan, dtype=np.float32)

    # NaN / inf never become a free match (see `sanitize_cost`).
    return sanitize_cost(ruv2)


# ---------------------------------------------------------------------------
# NN helper and metric class
# ---------------------------------------------------------------------------


def _nn_euclidean_distance_min(cfg, x, y, dims, phalp_tracker, track=None,
                                out_components=None):
    """Return the minimum `_pdist` value across a track's sample buffer.

    `x` is `self.samples[target]` (list of per-frame sample tuples).
    `y` is the detection bundle.
    `out_components` -- optional dict forwarded to `_pdist` to capture the
    per-detection ``base_min`` and ``face_sim`` arrays (for offline tuning).
    """
    distances_a = _pdist(cfg, x, y, dims, phalp_tracker, track=track,
                          out_components=out_components)
    return np.maximum(0.0, distances_a.min(axis=0))


class NearestNeighborDistanceMetric(object):
    """Nearest-neighbor distance metric with optional PHALP++ extensions.

    Store of per-track sample buffers:

        self.samples : Dict[track_id -> List[[appe, loca, pose, uv, face, face_q]]]

    The face slots are omitted in vanilla PHALP; we keep the metric
    compatible with older NN metrics by defaulting to zero-face samples when
    absent.
    """

    def __init__(self, cfg, matching_threshold, budget=None):
        self.cfg                = cfg
        self._metric            = _nn_euclidean_distance_min
        self.matching_threshold = matching_threshold
        self.budget             = budget
        self.samples            = {}
        # PHALP++ tuning side-channel: populated by `distance()` on the
        # intra-shot path with per-frame (base_cost, face_sim, targets).
        # The cross-shot path leaves this as None.
        self._last_components = None

    def partial_fit(self, appe_features, loca_features, pose_features,
                    uv_maps, face_features, face_qualities,
                    targets, active_targets):
        """Append the latest prediction of every active track to its sample
        buffer (bounded by ``budget``) and drop buffers of inactive tracks.

        ``face_features`` (N, D) / ``face_qualities`` (N,) carry the last
        face observation per track; vanilla-mode call sites can pass empty
        arrays.
        """
        face_features = np.asarray(face_features) if face_features is not None else None
        zero_face = np.zeros(_face_dim(self.cfg), dtype=np.float32)

        for idx, target in enumerate(targets):
            face_feat = face_features[idx] if face_features is not None and len(face_features) > idx else None
            face_q    = float(face_qualities[idx]) if face_qualities is not None and len(face_qualities) > idx else 0.0
            entry = [appe_features[idx], loca_features[idx], pose_features[idx], uv_maps[idx],
                     face_feat if face_feat is not None else zero_face, face_q]
            self.samples.setdefault(target, []).append(entry)
            if self.budget is not None:
                self.samples[target] = self.samples[target][-self.budget:]

        self.samples = {k: self.samples[k] for k in active_targets if k in self.samples}

    def rename_target(self, old_target, new_target):
        """Move a track's sample buffer under a new id (track merge)."""
        buf = self.samples.pop(old_target, None)
        self.samples.pop(new_target, None)
        if buf is not None:
            self.samples[new_target] = buf

    def distance(self, detection_features, targets, dims=None,
                 phalp_tracker=None, tracks=None):
        """Compute the (n_tracks, n_detections) cost matrix.

        `detection_features` -- ``[appe, loca, pose, uv, face, face_q,
        face_size]``.  Legacy callers may omit the trailing slots; we
        synthesise zero fallbacks for whatever's missing.
        `tracks` -- optional list of Track objects (one per target), required
                    for PHALP++ cross-shot mode so we can reach memory banks.
        """
        # --- PHALP++: cross-shot bypass ----------------------------------
        if _mode(self.cfg) == "phalp_plus" and int(self.cfg.phalp.shot) == 1 and tracks is not None:
            appe_emb = np.asarray(detection_features[0])
            n_dets = len(appe_emb)
            if len(detection_features) >= 6:
                face_emb = np.asarray(detection_features[4])
                face_q   = np.asarray(detection_features[5])
            else:
                face_emb = np.zeros((n_dets, _face_dim(self.cfg)), dtype=np.float32)
                face_q   = np.zeros(n_dets, dtype=np.float32)
            face_size = (np.asarray(detection_features[6])
                         if len(detection_features) >= 7
                         else np.zeros(n_dets, dtype=np.float32))
            self._last_components = None  # cross-shot has no base/face_sim
            return memory_cost(self.cfg, tracks, appe_emb, face_emb, face_q,
                               b_face_size=face_size)

        # --- Intra-shot: per-track NN loop -------------------------------
        n_dets = len(detection_features[0])
        n_t   = len(targets)
        cost_matrix_a = np.zeros((n_t, n_dets))

        # Side-channel: capture per-track (base_cost, face_sim, raw
        # components) so the diagnostics can stash them in the pkl for
        # offline tuning of ALL weights.
        base_cost_mat = np.full((n_t, n_dets), np.nan, dtype=np.float32)
        face_sim_mat  = np.full((n_t, n_dets), np.nan, dtype=np.float32)
        raw_per_track = []
        recipe = None

        for i, target in enumerate(targets):
            track = tracks[i] if tracks is not None and i < len(tracks) else None
            comps = {}
            cost_matrix_a[i, :] = self._metric(
                self.cfg, self.samples[target], detection_features, dims,
                phalp_tracker, track=track, out_components=comps,
            )
            if "base_min" in comps:
                base_cost_mat[i, :] = comps["base_min"]
            if "face_sim" in comps:
                face_sim_mat[i, :] = comps["face_sim"]
            raw_per_track.append(comps.get("raw"))
            if recipe is None and comps.get("raw") is not None:
                recipe = {k: comps["raw"][k] for k in
                          ("betas", "c", "distance_type", "pose_clamp")}

        self._last_components = {
            "base_cost": base_cost_mat,
            "face_sim":  face_sim_mat,
            "targets":   list(targets),
            "raw_per_track": raw_per_track,   # one dict per target row
            "recipe":    recipe,              # betas + c + distance_type
        }
        return cost_matrix_a
