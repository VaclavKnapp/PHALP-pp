"""Helpers shared by the SAM 2.1 / SAM 3 ground-truth-initialised baselines (no SAM imports here)."""
from __future__ import annotations

import os
import time

from ._common import clip_name, contract_args

HUGE_NUM_FRAMES = 1 << 30          # inference states need a frame count; the stream length is unknown, so an upper bound


def sam_args(desc):
    ap = contract_args(desc)
    ap.add_argument("--gt", required=True, help="ground-truth pkl (joblib) used for the first-appearance box prompts")
    ap.add_argument("--no-offload-state", action="store_true", help="keep the memory bank on GPU (default: CPU)")
    ap.add_argument("--no-prune", action="store_true", help="debug only: keep the full memory bank (unbounded memory)")
    return ap


def make_preprocess(image_size, mean, std):
    """Same as the official sam2/sam3 ``_load_img_as_tensor`` + normalisation: RGB, PIL resize (default filter) to a square,
    /255, (x - mean) / std.  Maps (key, BGR) -> (key, CPU float tensor (3, S, S), H, W)."""
    import cv2, numpy as np, torch
    from PIL import Image
    m = torch.tensor(mean, dtype=torch.float32)[:, None, None]
    sd = torch.tensor(std, dtype=torch.float32)[:, None, None]

    def pre(item):
        key, bgr = item
        h, w = bgr.shape[:2]
        rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        arr = np.asarray(rgb.resize((image_size, image_size)))
        t = torch.from_numpy(arr.copy()).permute(2, 0, 1).float().div_(255.0)
        return key, (t - m) / sd, h, w
    return pre


def mapped(gen, fn):
    for x in gen:
        yield fn(x)


def load_gt(path):
    """{frame_key: [(gt_id, [x1, y1, x2, y2]), ...]} and the id offset that makes all ids positive.

    GT pkl format (joblib): {frame_key: {"gt_bbox": [[x, y, w, h], ...], "extra_data": {"gt_track_id": [...]}}}."""
    import joblib, numpy as np
    gt = joblib.load(path)
    out, ids = {}, set()
    for k, v in gt.items():
        boxes = np.asarray(v.get("gt_bbox", []), dtype=np.float64).reshape(-1, 4)
        tids = list(v.get("extra_data", {}).get("gt_track_id", []))
        lst = []
        for tid, (x, y, w, h) in zip(tids, boxes):
            tid = int(tid); ids.add(tid)
            if w > 0 and h > 0:
                lst.append((tid, [x, y, x + w, y + h]))
        if lst:
            out[k] = lst
    offset = (1 - min(ids)) if ids and min(ids) <= 0 else 0
    return out, offset


def clip_box(b, w, h):
    x1, y1, x2, y2 = b
    x1 = min(max(x1, 0.0), w - 1.0); x2 = min(max(x2, 0.0), w - 1.0)
    y1 = min(max(y1, 0.0), h - 1.0); y2 = min(max(y2, 0.0), h - 1.0)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return [x1, y1, x2, y2]


def mask_boxes(video_res_masks):
    """(N, 1, H, W) mask logits -> (non-empty bool list, [[x, y, w, h], ...]) of the tight boxes of (logits > 0)."""
    import torch
    m = video_res_masks[:, 0] > 0
    n, H, W = m.shape
    rows = m.any(2); cols = m.any(1)
    ne = rows.any(1)
    ar_h = torch.arange(H, device=m.device); ar_w = torch.arange(W, device=m.device)
    y1 = torch.where(rows, ar_h, H).amin(1); y2 = torch.where(rows, ar_h, -1).amax(1)
    x1 = torch.where(cols, ar_w, W).amin(1); x2 = torch.where(cols, ar_w, -1).amax(1)
    b = torch.stack([x1, y1, x2 - x1 + 1, y2 - y1 + 1], 1).float()
    return ne.tolist(), b.tolist()


def rss_gib():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def write_out(a, out, t0, tag):
    """Write the contract pkl and print the summary line (with the peak GPU memory)."""
    import joblib, torch
    os.makedirs(os.path.join(a.out, "results"), exist_ok=True)
    pkl = os.path.join(a.out, "results", f"demo_{clip_name(a.source)}.pkl")
    joblib.dump(out, pkl)
    n = len(out); ids = {t for v in out.values() for t in v["tracked_ids"]}
    dt = time.time() - t0; h, rem = divmod(int(dt), 3600); m, s_ = divmod(rem, 60)
    peak = torch.cuda.max_memory_allocated() / 2**30; peak_r = torch.cuda.max_memory_reserved() / 2**30
    print(f"{tag}: {n} frames, {len(ids)} ids, time elapsed : {h}:{m:02d}:{s_:02d} ({dt / max(1, n):.3f} s/frame), "
          f"peak GPU mem {peak:.2f} GiB allocated / {peak_r:.2f} GiB reserved -> {pkl}", flush=True)
