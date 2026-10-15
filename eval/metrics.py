"""IDF1 / MOTA evaluator (motmetrics) for PHALP++ results pkls, with the GT-only "strict" protocol and optional visualisation.

Scoring protocol
----------------
* GT pkl: keyed by frame filename (``000001.jpg``, ...), values ``{"gt_bbox": (N, 4) [x, y, w, h], "extra_data": {"gt_track_id": [...]}}``.
* Prediction pkl (PHALP / PHALP++ output, or a baseline adapter): keyed by frame path; ``tracked_ids`` (list[int]) and
  ``tracked_bbox`` (list of [x, y, w, h]) are used.  Frames are matched by basename.
* Per-frame association at a threshold (default 0.5) under one of the criteria ``iou`` (MOT Challenge), ``iob_gt`` (GT box covered
  by the prediction: face / upper-body GT vs. full-body predictions, used for Hannah), ``iob_min`` or ``iob_head`` (``iob_gt`` where a
  face-sized GT may only match a prediction in whose head zone it sits; ties broken by head-position plausibility).
* Strict GT-only mode (``--gt-only-strict``): every predicted track is voted to a GT identity over the clip (>= 5 frames, clear
  plurality) and kept only in frames where that identity is annotated; ids are NOT remapped, so fragmentation still costs.
  This is the protocol for sparsely labelled long-range footage (Hannah, TBBT, Titanic) where unannotated people are on screen.

    python -m eval.metrics --pred results/demo_x.pkl --gt gt.pkl [--match-mode iob_gt] [--gt-only-strict] [--json]
    python -m eval.metrics --pred results/demo_x.pkl --gt gt.pkl --viz overlay.mp4 --show-gt
"""
from __future__ import annotations

import argparse
import colorsys
import json
import os
from collections import Counter, defaultdict
from typing import Dict, Iterator, List, Optional, Set, Tuple

import joblib
import numpy as np


# ---------------------------------------------------------------------------
# numpy 1.x  <->  numpy 2.x pickle compat
# ---------------------------------------------------------------------------
# numpy 2.0 renamed the internal C-extension package from ``numpy.core`` to
# ``numpy._core``.  Pickles produced on numpy 2.x reference module paths like
# ``numpy._core.numeric``, which fail to unpickle on numpy 1.x with:
#
#     ModuleNotFoundError: No module named 'numpy._core.numeric'
#
# GT pkls written under numpy 2.x must stay readable under numpy 1.x (the
# tracker environment).  Two-layered fix that catches both standard and
# joblib unpickling paths:
#
#  (1) Pre-populate sys.modules for known numpy._core.* aliases.  Pickle
#      checks sys.modules first in find_class, so this short-circuits the
#      common cases before any import work happens.
#
#  (2) Install a meta-path finder that catches any *other* numpy._core.X
#      import that might be referenced.  __import__ consults sys.meta_path,
#      and our finder rewrites the request to numpy.core.X before importing.
def _install_numpy_core_compat() -> None:
    import importlib
    import importlib.abc
    import importlib.util
    import sys

    # Probe whether numpy._core is genuinely populated (numpy 2.x) or only
    # a stub directory sitting next to numpy.core (seen on some containers
    # where partial wheels or pip overlays left an empty numpy/_core/__init__.py).
    # If the canonical submodule loads, the runtime is fine -- no shim needed.
    # Otherwise we install the shim regardless of `hasattr(np, "_core")`.
    try:
        importlib.import_module("numpy._core.numeric")
        return  # genuine numpy 2.x layout, nothing to do
    except (ImportError, ModuleNotFoundError):
        pass  # missing or stub numpy._core; install the shim below

    PREFIX = "numpy._core"

    # ---- (1) pre-populate sys.modules for known submodules ---------------
    # Force-overwrite, NOT setdefault: a stub `numpy/_core/__init__.py` may
    # already be in sys.modules (seen in some containers).  We want to
    # replace it with the real numpy.core so submodule lookups resolve.
    sys.modules[PREFIX] = importlib.import_module("numpy.core")
    for sub in ("numeric", "multiarray", "umath", "fromnumeric",
                "_methods", "_dtype", "_dtype_ctypes", "_internal",
                "arrayprint", "shape_base", "function_base",
                "getlimits", "memmap", "records",
                "machar", "numerictypes"):
        try:
            sys.modules[f"{PREFIX}.{sub}"] = importlib.import_module(f"numpy.core.{sub}")
        except (ModuleNotFoundError, ImportError):
            pass

    # ---- (2) meta-path finder for any submodule we missed ---------------
    class _CoreLoader(importlib.abc.Loader):
        def create_module(self, spec):
            old = "numpy.core" + spec.name[len(PREFIX):]
            return importlib.import_module(old)
        def exec_module(self, module):
            return None

    class _CoreFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname == PREFIX or fullname.startswith(PREFIX + "."):
                return importlib.util.spec_from_loader(fullname, _CoreLoader())
            return None

    for f in sys.meta_path:
        if isinstance(f, _CoreFinder):
            return  # already registered (e.g. on a re-import)
    sys.meta_path.insert(0, _CoreFinder())


_install_numpy_core_compat()


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------

def _basename_of(key: str) -> str:
    """Map PHALP's full frame path -> bare filename ('000001.jpg')."""
    return os.path.basename(str(key))


def _load_gt(path: str) -> Dict[str, Tuple[np.ndarray, List[int]]]:
    """Returns {frame_filename: (bboxes (N,4) in xywh, track_ids)}."""
    raw = joblib.load(path) if path.endswith(".pkl") else json.load(open(path))
    out = {}
    for k, v in raw.items():
        bb = np.asarray(v["gt_bbox"], dtype=np.float64)
        if bb.ndim == 1:
            bb = bb.reshape(-1, 4)
        tids = list(v.get("extra_data", {}).get("gt_track_id", []))
        if len(tids) != len(bb):
            tids = list(range(len(bb)))
        out[_basename_of(k)] = (bb, tids)
    return out


def _load_pred(path: str) -> Dict[str, Tuple[np.ndarray, List[int]]]:
    """Returns {frame_filename: (bboxes (N,4) in xywh, track_ids)}."""
    raw = joblib.load(path)
    out = {}
    for k, v in raw.items():
        tids = list(v.get("tracked_ids", []))
        boxes = v.get("tracked_bbox", [])
        if len(boxes) == 0:
            bb = np.zeros((0, 4), dtype=np.float64)
        else:
            bb = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        out[_basename_of(k)] = (bb, tids)
    return out


# ---------------------------------------------------------------------------
# Pairwise matching criteria
# ---------------------------------------------------------------------------
# The Hannah annotations are tight on whatever is *visible* of each
# character: a face when the camera is close, head+shoulders, upper body,
# or full body when wider.  PHALP always detects full bodies.  With plain
# IoU=0.5 a face-sized GT inside a body-sized PRED scores ~0.05 even though
# the person was detected and tracked correctly.
#
# We support three modes:
#
#   iou        standard MOT-Challenge: distance = 1 - IoU,
#              accept if IoU >= match_th (default 0.5).
#
#   iob_gt     "is the GT inside the prediction?":
#              distance = 1 - intersection / area(GT),
#              accept if intersection / area(GT) >= match_th.
#              Right answer for face/upper-body GT vs body PRED -- a small
#              face GT fully contained by a body PRED scores 1.0.
#
#   iob_min    "do the two boxes mostly cover the same person?":
#              distance = 1 - intersection / min(area(GT), area(PRED)).
#              Symmetric in size; lenient when boxes differ by scale
#              regardless of which is smaller.

def _bbox_intersection(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise intersection area for arrays of [x, y, w, h] boxes.

    a: (N, 4), b: (M, 4)  ->  (N, M) intersection area.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ax1 = a[:, 0:1]; ay1 = a[:, 1:2]
    ax2 = ax1 + a[:, 2:3]; ay2 = ay1 + a[:, 3:4]
    bx1 = b[:, 0:1].T; by1 = b[:, 1:2].T
    bx2 = bx1 + b[:, 2:3].T; by2 = by1 + b[:, 3:4].T
    iw = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    ih = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    return iw * ih


HEAD_ZONE = 0.45


def _head_plausibility(gt_bb: np.ndarray, pr_bb: np.ndarray) -> np.ndarray:
    """(n_gt, n_pred) in [0, 1]: 1 when the GT centre lies in the head zone of the prediction, decaying below it."""
    cx = (gt_bb[:, 0] + gt_bb[:, 2] / 2)[:, None]; cy = (gt_bb[:, 1] + gt_bb[:, 3] / 2)[:, None]
    px1, py1 = pr_bb[:, 0][None, :], pr_bb[:, 1][None, :]; pw, ph = pr_bb[:, 2][None, :], pr_bb[:, 3][None, :]
    rel_y = (cy - py1) / np.maximum(1e-6, ph); rel_x = (cx - px1) / np.maximum(1e-6, pw)
    vert = np.where(rel_y <= HEAD_ZONE, 1.0, np.clip(1.0 - (rel_y - HEAD_ZONE) / (1.0 - HEAD_ZONE), 0.0, 1.0))
    horiz = ((rel_x >= 0.0) & (rel_x <= 1.0)).astype(float)
    return vert * horiz


def _distance_matrix(gt_bb: np.ndarray, pr_bb: np.ndarray,
                     mode: str, match_th: float) -> np.ndarray:
    """Return a (n_gt, n_pred) cost matrix; entries above ``1 - match_th`` are
    set to NaN so motmetrics treats them as "no match"."""
    if len(gt_bb) == 0 or len(pr_bb) == 0:
        return np.empty((len(gt_bb), len(pr_bb)))

    if mode == "iob_head":
        inter = _bbox_intersection(gt_bb, pr_bb)
        iob = np.clip(inter / np.maximum(1e-9, (gt_bb[:, 2] * gt_bb[:, 3])[:, None]), 0.0, 1.0)
        plaus = _head_plausibility(gt_bb, pr_bb)
        dist = 1.0 - iob * (0.5 + 0.5 * plaus)          # ties at IoB 1 are split by head plausibility
        dist[(iob < match_th) | (plaus < 0.5)] = np.nan
        return dist

    if mode == "iou":
        import motmetrics as mm          # lazy: the loaders / strict filter also run in a TrackEval-only environment
        # mm.distances does the threshold gating in IoU space already.
        return mm.distances.iou_matrix(gt_bb, pr_bb, max_iou=1 - match_th)

    inter = _bbox_intersection(gt_bb, pr_bb)
    area_gt   = (gt_bb[:, 2] * gt_bb[:, 3])[:, None]
    area_pred = (pr_bb[:, 2] * pr_bb[:, 3])[None, :]

    if mode == "iob_gt":
        score = inter / np.maximum(1e-9, area_gt)            # how much of GT is covered
    elif mode == "iob_min":
        score = inter / np.maximum(1e-9, np.minimum(area_gt, area_pred))
    else:
        raise ValueError(f"unknown match-mode: {mode!r}")

    score = np.clip(score, 0.0, 1.0)
    dist = 1.0 - score
    dist[score < match_th] = np.nan
    return dist


# ---------------------------------------------------------------------------
# PRED-track -> GT-char assignment (for --gt-only filtering)
# ---------------------------------------------------------------------------
# When the GT only annotates a subset of visible characters (Hannah's setup:
# 8 named chars, no per-frame "ignore" regions), PHALP detections of all
# *other* people on screen count as FP under standard MOT scoring even
# though they are not really tracking errors.
#
# Strategy: build a mapping ``pred_track_id -> gt_track_id`` by IoB voting
# across the whole clip.  For each frame, every (gt_box, pred_box) pair
# whose pred fully contains gt at >= match_th contributes one vote for
# (pred_track_id -> gt_track_id).  We accept the assignment if it has at
# least ``min_votes`` aggregate votes and a clear plurality.  PRED tracks
# without an assignment are dropped from scoring.

def _build_pred_to_gt_map(gt: Dict[str, Tuple[np.ndarray, List[int]]],
                            pred: Dict[str, Tuple[np.ndarray, List[int]]],
                            mode: str = "iob_gt",
                            match_th: float = 0.5,
                            min_votes: int = 5,
                            margin: float = 0.5,
                            ) -> Dict[int, int]:
    """Return ``{pred_track_id: gt_track_id}`` for tracks confidently
    assignable to a GT character.

    Voting uses the same pairwise criterion as the eval (default ``iob_gt``
    at threshold 0.5).  A track is accepted iff its top-voted GT char beats
    the runner-up by `margin` * top_votes (i.e. plurality margin) and the
    top vote count is >= ``min_votes``.
    """
    if mode == "iob_head":                 # the track -> identity vote uses the plain inside-GT criterion
        mode = "iob_gt"
    votes: Dict[int, Counter] = defaultdict(Counter)
    for fname, (gt_bb, gt_ids) in gt.items():
        if len(gt_bb) == 0:
            continue
        pr_bb, pr_ids = pred.get(fname, (np.zeros((0, 4)), []))
        if len(pr_bb) == 0:
            continue
        # Pairwise IoB matching
        if mode == "iou":
            inter = _bbox_intersection(gt_bb, pr_bb)
            area_gt   = (gt_bb[:, 2] * gt_bb[:, 3])[:, None]
            area_pred = (pr_bb[:, 2] * pr_bb[:, 3])[None, :]
            union = area_gt + area_pred - inter
            score = inter / np.maximum(1e-9, union)
        elif mode == "iob_gt":
            inter = _bbox_intersection(gt_bb, pr_bb)
            area_gt = (gt_bb[:, 2] * gt_bb[:, 3])[:, None]
            score = inter / np.maximum(1e-9, area_gt)
        elif mode == "iob_min":
            inter = _bbox_intersection(gt_bb, pr_bb)
            area_gt   = (gt_bb[:, 2] * gt_bb[:, 3])[:, None]
            area_pred = (pr_bb[:, 2] * pr_bb[:, 3])[None, :]
            score = inter / np.maximum(1e-9, np.minimum(area_gt, area_pred))
        else:
            raise ValueError(f"unknown match-mode: {mode!r}")

        for gi, gid in enumerate(gt_ids):
            # For each GT row, vote the BEST-scoring PRED track (above threshold)
            order = np.argsort(-score[gi])  # descending
            for pi in order:
                if pi >= len(pr_ids):
                    break
                if score[gi, pi] < match_th:
                    break
                votes[int(pr_ids[pi])][int(gid)] += 1
                # Only the top-scoring pred per GT gets a vote per frame
                break

    mapping: Dict[int, int] = {}
    for pred_id, c in votes.items():
        top, top_n = c.most_common(1)[0]
        runner = c.most_common(2)[1][1] if len(c) > 1 else 0
        if top_n >= min_votes and (top_n - runner) >= margin * top_n:
            mapping[pred_id] = int(top)
    return mapping


def _filter_pred_by_mapping(pred: Dict[str, Tuple[np.ndarray, List[int]]],
                              keep_ids: Set[int],
                              ) -> Dict[str, Tuple[np.ndarray, List[int]]]:
    """Return a new pred dict whose per-frame entries keep only tracks
    whose id is in ``keep_ids``."""
    out = {}
    for fname, (bb, ids) in pred.items():
        keep_mask = [tid in keep_ids for tid in ids]
        if any(keep_mask):
            kept_bb = bb[np.asarray(keep_mask, dtype=bool)]
            kept_ids = [tid for tid, k in zip(ids, keep_mask) if k]
        else:
            kept_bb = np.zeros((0, 4), dtype=np.float64)
            kept_ids = []
        out[fname] = (kept_bb, kept_ids)
    return out


def _filter_pred_strict(pred: Dict[str, Tuple[np.ndarray, List[int]]],
                          gt:   Dict[str, Tuple[np.ndarray, List[int]]],
                          mapping: Dict[int, int],
                          remap_ids: bool = False,
                          ) -> Dict[str, Tuple[np.ndarray, List[int]]]:
    """Strict filter: keep PRED detections only in frames where the mapped
    GT char is annotated in GT.

    By default PRED IDs are PRESERVED so that motmetrics correctly counts
    an ID switch whenever a single GT char is tracked under different
    PHALP track ids over time (i.e. true fragmentation surfaces).  Set
    ``remap_ids=True`` to remap PRED ids to their GT char id -- that
    collapses fragments into one "ideal" identity and yields a pure
    detection-quality metric (no fragmentation penalty).
    """
    out = {}
    for fname, (bb, ids) in pred.items():
        gt_bb, gt_ids_here = gt.get(fname, (np.zeros((0, 4)), []))
        gt_present = set(gt_ids_here)
        keep_bb_rows = []
        kept_ids: List[int] = []
        for i, tid in enumerate(ids):
            mapped = mapping.get(tid)
            if mapped is None:
                continue                         # pred not assignable to any GT char
            if mapped not in gt_present:
                continue                         # GT char not visible at this frame
            keep_bb_rows.append(i)
            kept_ids.append(int(mapped) if remap_ids else int(tid))
        if keep_bb_rows:
            kept_bb = bb[np.asarray(keep_bb_rows, dtype=int)]
        else:
            kept_bb = np.zeros((0, 4), dtype=np.float64)
        out[fname] = (kept_bb, kept_ids)
    return out


# ---------------------------------------------------------------------------
# Core metric
# ---------------------------------------------------------------------------

def evaluate(pred_path: str, gt_path: str,
             iou_th: float = 0.5, match_mode: str = "iou",
             gt_only: bool = False,
             gt_only_strict: bool = False,
             gt_only_remap: bool = False,
             gt_only_min_votes: int = 5) -> dict:
    gt = _load_gt(gt_path)
    pred = _load_pred(pred_path)

    extra_info: dict = {}
    if gt_only or gt_only_strict:
        mapping = _build_pred_to_gt_map(gt, pred, mode=match_mode,
                                          match_th=iou_th,
                                          min_votes=gt_only_min_votes)
        extra_info["pred_to_gt_map"] = mapping
        n_pred_total = len({tid for _, ids in pred.values() for tid in ids})
        extra_info["pred_total_tracks"] = n_pred_total
        extra_info["pred_kept_tracks"] = len(mapping)

        # Fragmentation summary: how many PRED tracks map to each GT char?
        frag: Dict[int, List[int]] = defaultdict(list)
        for pid, gid in mapping.items():
            frag[gid].append(pid)
        extra_info["fragmentation"] = {gid: sorted(pids) for gid, pids in frag.items()}

        if gt_only_strict:
            pred = _filter_pred_strict(pred, gt, mapping,
                                         remap_ids=gt_only_remap)
        else:
            pred = _filter_pred_by_mapping(pred, set(mapping.keys()))

    import motmetrics as mm
    acc = mm.MOTAccumulator(auto_id=True)

    frames = sorted(gt.keys())
    for fname in frames:
        gt_bb, gt_ids = gt[fname]
        pr_bb, pr_ids = pred.get(fname, (np.zeros((0, 4)), []))

        dists = _distance_matrix(gt_bb, pr_bb, mode=match_mode, match_th=iou_th)

        acc.update(gt_ids, pr_ids, dists)

    mh = mm.metrics.create()
    summary = mh.compute(
        acc,
        metrics=[
            "num_frames", "num_matches", "num_false_positives",
            "num_misses", "num_switches", "mota", "idf1", "idp", "idr",
            "precision", "recall",
        ],
        name="acc",
    )
    s = summary.iloc[0].to_dict()
    out = {
        "IDF1":   float(s["idf1"]),
        "IDP":    float(s["idp"]),
        "IDR":    float(s["idr"]),
        "MOTA":   float(s["mota"]),
        "IDs":    int(s["num_switches"]),
        "Prec":   float(s["precision"]),
        "Recall": float(s["recall"]),
        "Frames": int(s["num_frames"]),
        "FP":     int(s["num_false_positives"]),
        "FN":     int(s["num_misses"]),
    }
    out.update(extra_info)
    return out


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def _color_for_id(track_id: int) -> Tuple[int, int, int]:
    """Deterministic perceptually-distinct BGR color from an int track id.

    Uses golden-ratio hue rotation so consecutive ids land in different parts
    of the colour wheel.  Saturation/value are fixed so colours are vivid but
    don't blow out the underlying frame.
    """
    h = (int(track_id) * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 0.95)
    return (int(b * 255), int(g * 255), int(r * 255))   # OpenCV is BGR


def _draw_overlay(
    img: np.ndarray,
    pred_data: Tuple[np.ndarray, List[int]],
    gt_data: Optional[Tuple[np.ndarray, List[int]]] = None,
) -> None:
    """Draw GT (thin green, under) then predictions (thick coloured, over)."""
    import cv2
    H, W = img.shape[:2]

    if gt_data is not None:
        gt_bb, gt_ids = gt_data
        for bb, gid in zip(gt_bb, gt_ids):
            x, y, w, h = [int(v) for v in bb]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(W - 1, x + w), min(H - 1, y + h)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(img, f"GT#{gid}", (x1 + 4, y2 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 1, cv2.LINE_AA)

    pr_bb, pr_ids = pred_data
    for bb, tid in zip(pr_bb, pr_ids):
        x, y, w, h = [int(v) for v in bb]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(W - 1, x + w), min(H - 1, y + h)
        color = _color_for_id(tid)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        # Filled label box for legibility against any background
        label = f"#{tid}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        ly2 = max(th + 6, y1)
        ly1 = ly2 - th - 8
        cv2.rectangle(img, (x1, ly1), (x1 + tw + 8, ly2), color, -1)
        cv2.putText(img, label, (x1 + 4, ly2 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)


def _frames_iter(
    pred_raw: dict,
    video_path: Optional[str],
) -> Iterator[Tuple[str, np.ndarray]]:
    """Yield (frame_filename_basename, image_bgr) chronologically.

    If ``video_path`` is given we decode the video directly and number frames
    sequentially as ``000001.jpg``, ``000002.jpg``, ... matching PHALP's
    extracted-frame naming.  Otherwise we read each frame from the path stored
    as a key in the pkl (PHALP's ``frame_path``); these jpgs may have been
    deleted between PHALP run and this script, in which case we warn and skip.
    """
    import cv2
    if video_path is not None:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {video_path}")
        idx = 1
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield f"{idx:06d}.jpg", frame
            idx += 1
        cap.release()
    else:
        # Sort keys by basename so frames come in chronological order even if
        # the pkl iteration order isn't preserved.
        keys_sorted = sorted(pred_raw.keys(), key=lambda k: os.path.basename(str(k)))
        missing = 0
        for k in keys_sorted:
            img = cv2.imread(str(k))
            if img is None:
                missing += 1
                continue
            yield os.path.basename(str(k)), img
        if missing:
            print(f"[viz] warning: {missing} frame paths in the pkl no longer exist on disk; "
                  "pass --video <mp4> to bypass.")


def visualize(
    pred_path: str,
    out_path: str,
    video_path: Optional[str] = None,
    gt_path: Optional[str] = None,
    fps: float = 24.0,
    keep_ids: Optional[Set[int]] = None,
) -> None:
    """Render PHALP(++) tracks onto frames and write an mp4 to ``out_path``.

    If ``keep_ids`` is given, only PRED tracks with id in this set are drawn
    (matches the --gt-only filter applied at scoring time).
    """
    import cv2
    pred_raw = joblib.load(pred_path)
    pred = _load_pred(pred_path)
    if keep_ids is not None:
        pred = _filter_pred_by_mapping(pred, keep_ids)
    gt = _load_gt(gt_path) if gt_path else None

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    writer: Optional[cv2.VideoWriter] = None
    n_written = 0
    for fname, frame in _frames_iter(pred_raw, video_path):
        if writer is None:
            H, W = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_path, fourcc, float(fps), (W, H))
            if not writer.isOpened():
                raise RuntimeError(f"cv2.VideoWriter failed to open {out_path}")

        pr = pred.get(fname, (np.zeros((0, 4)), []))
        gv = gt.get(fname) if gt is not None else None
        _draw_overlay(frame, pr, gv)
        writer.write(frame)
        n_written += 1

    if writer is not None:
        writer.release()
    print(f"[viz] wrote {n_written} frames -> {out_path}  ({fps:g} fps)")
    if n_written == 0:
        print("[viz] no frames were rendered -- check that the pkl frame paths "
              "still exist on disk, or pass --video.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pred", required=True, help="PHALP output .pkl")
    ap.add_argument("--gt",   required=True, help="ground-truth .pkl")
    ap.add_argument("--iou",  type=float, default=0.5,
                    help="match threshold for the chosen --match-mode (default 0.5)")
    ap.add_argument("--match-mode", choices=("iou", "iob_gt", "iob_min", "iob_head"),
                    default="iob_gt",
                    help="pairwise matching criterion. "
                         "'iou' = MOT-Challenge IoU. "
                         "'iob_gt' = intersection / area(GT) -- recommended "
                         "when GT is face-or-body and PRED is full body. "
                         "'iob_min' = intersection / min(area_gt, area_pred). "
                         "'iob_head' = iob_gt restricted to the head zone of the prediction. "
                         "Default: iob_gt.")
    ap.add_argument("--json", action="store_true",
                    help="emit JSON instead of one-line text summary")

    ap.add_argument("--viz", default=None,
                    help="if set, also write an mp4 with predicted bboxes + ids "
                         "to this path")
    ap.add_argument("--video", default=None,
                    help="source video for --viz (else read frames from the "
                         "frame paths stored in the pkl)")
    ap.add_argument("--fps", type=float, default=24.0,
                    help="output fps for --viz (default 24)")
    ap.add_argument("--show-gt", action="store_true",
                    help="overlay GT bboxes (thin green) on the visualization")
    ap.add_argument("--gt-only", action="store_true",
                    help="filter PRED tracks to those assignable to a GT char "
                         "by lifetime IoB voting; removes the FP penalty from "
                         "PHALP detecting unannotated extras")
    ap.add_argument("--gt-only-strict", action="store_true",
                    help="like --gt-only but also drops PRED detections in "
                         "frames where their mapped GT char is not annotated. "
                         "PRED ids are PRESERVED so motmetrics counts ID "
                         "switches when one GT char is tracked under multiple "
                         "PHALP ids (i.e. fragmentation surfaces in IDs).")
    ap.add_argument("--gt-only-remap", action="store_true",
                    help="(only with --gt-only-strict) also REMAP pred ids to "
                         "their GT char id before scoring.  Collapses "
                         "fragments into one ideal identity -- yields a pure "
                         "'detection per GT char per frame' metric with NO "
                         "fragmentation penalty.")
    ap.add_argument("--gt-only-min-votes", type=int, default=5,
                    help="minimum number of frames a PRED track must overlap "
                         "a GT char to be kept under --gt-only (default 5)")
    args = ap.parse_args()

    # 1. Score
    result = evaluate(args.pred, args.gt, iou_th=args.iou,
                       match_mode=args.match_mode,
                       gt_only=args.gt_only,
                       gt_only_strict=args.gt_only_strict,
                       gt_only_remap=args.gt_only_remap,
                       gt_only_min_votes=args.gt_only_min_votes)
    if args.json:
        result["match_mode"] = args.match_mode
        result["match_th"] = args.iou
        result["gt_only"] = args.gt_only
        result["gt_only_strict"] = args.gt_only_strict
        # JSON-serialise pred_to_gt_map (int keys -> str)
        if "pred_to_gt_map" in result:
            result["pred_to_gt_map"] = {str(k): v for k, v in result["pred_to_gt_map"].items()}
        print(json.dumps(result, indent=2))
    else:
        gt_only_tag = ""
        if args.gt_only or args.gt_only_strict:
            n_kept = result.get("pred_kept_tracks", 0)
            n_total = result.get("pred_total_tracks", 0)
            label = "strict-remap" if args.gt_only_remap else (
                "strict" if args.gt_only_strict else "gt-only")
            gt_only_tag = f" [{label}: kept {n_kept}/{n_total} pred tracks]"
        print(f"[match-mode={args.match_mode}@{args.iou}]{gt_only_tag}  "
              f"IDF1={result['IDF1']:.3f}  MOTA={result['MOTA']:.3f}  "
              f"IDs={result['IDs']}  Prec={result['Prec']:.3f}  "
              f"Recall={result['Recall']:.3f}  "
              f"FP={result['FP']} FN={result['FN']} / frames={result['Frames']}")
        # Fragmentation summary
        if "fragmentation" in result:
            frag = result["fragmentation"]
            print(f"  pred_to_gt: {result['pred_to_gt_map']}")
            print(f"  fragmentation (gt_char -> [pred_ids]):")
            for gid in sorted(frag.keys()):
                pids = frag[gid]
                print(f"    GT#{gid}: {len(pids)} pred tracks {pids}")

    # 2. (Optional) render visualization -- filter applies here too so the
    # video matches the scored predictions.
    if args.viz:
        keep_ids: Optional[Set[int]] = None
        if (args.gt_only or args.gt_only_strict) and "pred_to_gt_map" in result:
            keep_ids = set(int(k) if isinstance(k, str) else k
                            for k in result["pred_to_gt_map"].keys())
        visualize(
            pred_path=args.pred,
            out_path=args.viz,
            video_path=args.video,
            gt_path=args.gt if args.show_gt else None,
            fps=args.fps,
            keep_ids=keep_ids,
        )


if __name__ == "__main__":
    main()
