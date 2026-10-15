"""Per-frame diagnostic records for offline analysis / tuning (PHALP++).

Enabled with ``cfg.memory.save_diag=True``.  Each record is self-contained:
the matching decision, the cost matrix, every active track's memory-bank
metadata, and -- on shot-change frames only -- the full bank embeddings and
per-detection face / appearance embeddings needed to replay a cross-shot
decision offline (offline replay / tuning tools).

Storage policy
--------------
* Every frame: per-track bank metadata only -- (quality, time, size) per
  face / appearance entry, no embeddings.
* Shot-change frames: full embeddings of the face and appearance banks plus
  detection-side face and appearance embeddings.
On a long video even the per-frame records dominate RAM and pkl size, which
is why the switch defaults to off.
"""

from __future__ import annotations

import numpy as np


def _track_snapshot(track, is_shot, face_dim):
    snap = {
        "track_id": int(track.track_id),
        "state": int(track.state),
        "hits": int(track.hits),
        "time_since_update": int(track.time_since_update),
        "is_confirmed": bool(track.is_confirmed()),
        "dormant": bool(track.dormant),
    }
    bank = getattr(track, "memory", None)
    if bank is None:
        return snap
    face_entries = bank.face.entries()
    appe_entries = bank.appe.entries()
    snap["face_meta"] = [{"q": float(e.quality), "t": int(e.time), "size_min": float(e.size_min)}
                         for e in face_entries]
    snap["appe_meta"] = [{"q": float(e.quality), "t": int(e.time)} for e in appe_entries]
    snap["face_count"] = len(face_entries)
    snap["appe_count"] = len(appe_entries)
    if is_shot:
        snap["face_embs"] = (np.stack([e.emb for e in face_entries], axis=0) if face_entries
                             else np.zeros((0, face_dim), dtype=np.float32))
        snap["appe_embs"] = (np.stack([e.emb for e in appe_entries], axis=0) if appe_entries
                             else np.zeros((0, 0), dtype=np.float32))
    return snap


def _detection_snapshot(det, is_shot, face_dim):
    data = det.detection_data
    row = {"face_quality": 0.0, "face_min_side": 0.0, "face_bbox": None,
           "bbox": np.asarray(det.tlwh, dtype=np.float32),
           "conf": float(data.get("conf", 1.0))}
    ed = data.get("extra_data")
    if isinstance(ed, dict):
        row["face_quality"]  = float(ed.get("face_quality", 0.0))
        row["face_min_side"] = float(ed.get("face_min_side", 0.0) or 0.0)
        fb = ed.get("face_bbox")
        if fb is not None:
            row["face_bbox"] = np.asarray(fb, dtype=np.float32)
        if is_shot:
            f_emb = ed.get("face_emb")
            if f_emb is not None and np.asarray(f_emb).size == face_dim:
                row["face_emb"] = np.asarray(f_emb, dtype=np.float32)
    if is_shot and data.get("appe") is not None:
        ap_arr = np.asarray(data["appe"], dtype=np.float32).reshape(-1)
        if ap_arr.size:
            row["appe_emb"] = ap_arr
    return row


def build_frame_diag(tracker, frame_t, shot, statistics, matches,
                     unmatched_tracks, unmatched_detections, detections,
                     reid_live=(), revived_ids=(), merges=(), reid_cost=None):
    """Build the diagnostic record of one frame (see module docstring)."""
    cfg = tracker.cfg
    is_shot = bool(int(shot))
    face_dim = int(cfg.face.embedding_dim)

    track_snaps = {int(t.track_id): _track_snapshot(t, is_shot, face_dim)
                   for t in tracker.tracks if t.is_confirmed() or t.is_tentative()}
    det_snaps = [_detection_snapshot(d, is_shot, face_dim) for d in detections]

    # Intra-shot tuning side-channel left on the metric by distance();
    # None at shot frames.
    comp = getattr(tracker.metric, "_last_components", None) if not is_shot else None
    comp = comp or {}

    def _arr(key):
        v = comp.get(key)
        return np.asarray(v, dtype=np.float32) if v is not None else None

    return {
        "frame_t": int(frame_t),
        "shot": int(is_shot),
        "matches": [(int(t), int(d)) for t, d in matches],
        "unmatched_tracks": [int(x) for x in unmatched_tracks],
        "unmatched_detections": [int(x) for x in unmatched_detections],
        "cost_matrix": (np.asarray(statistics[0], dtype=np.float32)
                        if statistics and statistics[0] is not None else None),
        "tracks": track_snaps,
        "detections": det_snaps,
        "n_detections": len(detections),
        "mode": str(cfg.phalp.mode),
        "base_cost": _arr("base_cost"),
        "face_sim": _arr("face_sim"),
        "metric_targets": list(comp["targets"]) if comp.get("targets") is not None else None,
        "raw_per_track": comp.get("raw_per_track"),
        "recipe": comp.get("recipe"),
        # PHALP++ long-range stages
        "reid_matches": [(int(t), int(d)) for t, d in reid_live],
        "revived_ids": [int(x) for x in revived_ids],
        "merges": list(merges),
        "reid_cost": (np.asarray(reid_cost, dtype=np.float32) if reid_cost is not None else None),
        "n_retired": len(tracker.retired_tracks),
        "thresholds": {
            "tau_q":        float(cfg.face.quality_threshold),
            "tau_face":     float(cfg.memory.face_sim_threshold),
            "tau_appe":     float(cfg.memory.appe_sim_threshold),
            "appe_mul":     float(cfg.memory.appe_distance_scale),
            "face_topk":    int(cfg.memory.face_top_k),
            "size_w":       float(cfg.memory.face_size_weight),
            "hungarian_th": float(cfg.phalp.hungarian_th),
            "reid_face":    float(cfg.memory.reid_face_sim_threshold),
            "merge_face":   float(cfg.memory.merge_face_sim_threshold),
        },
    }
