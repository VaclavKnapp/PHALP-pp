"""Simple exports of a PHALP++ results pkl.

The pkl (joblib) maps every frame key to a record with, among others, ``time`` (frame index), ``shot`` (1 at a cut),
``tid`` / ``bbox`` / ``tracked_time`` (all confirmed tracks; ``tracked_time == 0`` = observed in this frame, ``> 0`` =
frames since the track was last observed), ``conf``, and the PHALP fields (``smpl``, ``camera``, ``3d_joints``,
``2d_joints``, ``mask``, ``extra_data`` with the face fields).  Boxes are ``[x, y, w, h]`` in pixels.
"""
from __future__ import annotations

import csv
import json
from typing import Dict, List

import joblib
import numpy as np


def load_tracks(pkl_path: str) -> List[Dict]:
    """Observed track boxes, one row per (frame, track): frame, track_id, x, y, w, h, conf, shot_cut."""
    data = joblib.load(pkl_path)
    rows = []
    for rec in sorted(data.values(), key=lambda r: int(r["time"])):
        t = int(rec["time"]); confs = rec.get("conf") or [None] * len(rec["tid"])
        for tid, box, tsu, c in zip(rec["tid"], rec["bbox"], rec["tracked_time"], confs):
            if int(tsu) != 0:
                continue
            x, y, w, h = [float(v) for v in np.asarray(box, np.float64).reshape(-1)[:4]]
            rows.append({"frame": t, "track_id": int(tid), "x": round(x, 2), "y": round(y, 2), "w": round(w, 2), "h": round(h, 2),
                         "conf": None if c is None else round(float(c), 4), "shot_cut": int(rec.get("shot", 0))})
    return rows


def write_csv(rows: List[Dict], path: str) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "track_id", "x", "y", "w", "h", "conf", "shot_cut"])
        w.writeheader(); w.writerows(rows)


def write_json(rows: List[Dict], path: str) -> None:
    frames: Dict[int, Dict] = {}
    for r in rows:
        fr = frames.setdefault(r["frame"], {"frame": r["frame"], "shot_cut": r["shot_cut"], "tracks": []})
        fr["tracks"].append({"id": r["track_id"], "bbox_xywh": [r["x"], r["y"], r["w"], r["h"]], "conf": r["conf"]})
    with open(path, "w") as f:
        json.dump([frames[k] for k in sorted(frames)], f)


def render_boxes(pkl_path: str, out_path: str, fps: float = 24.0) -> int:
    """Overlay the observed track boxes and ids on the input frames (frames are read from the paths stored in the pkl)."""
    import cv2
    from phalppp.phalp.utils.io import IO_Manager
    data = joblib.load(pkl_path)
    recs = sorted(data.items(), key=lambda kv: int(kv[1]["time"]))
    writer, n = None, 0
    rng = np.random.RandomState(0); palette = (rng.randint(64, 255, size=(4096, 3))).tolist()
    try:
        for key, rec in recs:
            img = IO_Manager.read_frame(rec.get("frame_path", key))
            if img is None:
                continue
            img = np.ascontiguousarray(img)
            for tid, box, tsu in zip(rec["tid"], rec["bbox"], rec["tracked_time"]):
                if int(tsu) != 0:
                    continue
                x, y, w, h = [int(round(float(v))) for v in np.asarray(box).reshape(-1)[:4]]
                col = tuple(int(c) for c in palette[int(tid) % len(palette)])
                cv2.rectangle(img, (x, y), (x + w, y + h), col, 2)
                cv2.putText(img, str(int(tid)), (x + 3, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
            if int(rec.get("shot", 0)):
                cv2.putText(img, "cut", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
            if writer is None:
                writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (img.shape[1], img.shape[0]))
            writer.write(img); n += 1
    finally:
        if writer is not None:
            writer.release()
    return n
