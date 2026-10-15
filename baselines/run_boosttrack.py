"""BoostTrack++ (Stanojevic & Todorovic, arXiv 2408.13003) via BoxMOT, on the SAME detections as the other baselines.

    BOOSTTRACK_PYTHON=<venv>/bin/python python -m baselines.run_boosttrack --source <mp4 | image dir> --out <dir> \
        [--start-frame s] [--end-frame e] [--reid-weights <pt>]

Environment: BoxMOT 25.0.0 + ultralytics 8.4.175 (``$BOOSTTRACK_PYTHON``, else the current interpreter); BoxMOT is AGPL-3.0.
Detector: YOLO11x-seg, person class, conf 0.3, imgsz 1024 (the predictor arguments of run_ultra_tracker, via ``model.predict``);
each frame ``dets (N, 6) [x1, y1, x2, y2, conf, cls]`` -> ``BoostTrack.update(dets, img)``.
Tracker: BoxMOT ``boosttrack`` with its packaged configuration (boxmot/configs/trackers/boosttrack.yaml), i.e. the BoostTrack++
settings (use_rich_s, use_sb, use_vt, use_embeddings, DLO / DUO boost, det_thresh 0.6, iou_threshold 0.3, max_age 60,
min_hits 3, CMC ecc).  Note: the ``BoostTrack`` constructor defaults are plain BoostTrack; the yaml values are used here.
Re-ID: BoxMOT's default ``osnet_x0_25_msmt17.pt`` (OSNet x0.25, MSMT17), auto-downloaded by BoxMOT into
``$PHALPPP_BASELINES/boxmot`` on first use.  Ids are remapped to 1..K in order of first appearance.  No post-processing.
"""
import os
import time

from ._common import baselines_dir, contract_args, default_yolo, frame_iter, maybe_reexec, write_results


def main(argv=None):
    maybe_reexec("run_boosttrack", "BOOSTTRACK_PYTHON")
    ap = contract_args(__doc__)
    ap.add_argument("--weights", default=None, help="YOLO weights (default: $PHALPPP_CACHE/yolo/yolo11x-seg.pt)")
    ap.add_argument("--imgsz", type=int, default=1024); ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--reid-weights", default=None, help="default: $PHALPPP_BASELINES/boxmot/osnet_x0_25_msmt17.pt")
    a = ap.parse_args(argv)

    from pathlib import Path
    import numpy as np, torch
    from ultralytics import YOLO
    from boxmot.trackers.box.boosttrack.tracker import BoostTrack
    from boxmot.trackers.config import load_tracker_config

    reid = a.reid_weights or baselines_dir("boxmot", "osnet_x0_25_msmt17.pt")
    os.makedirs(os.path.dirname(reid), exist_ok=True)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = load_tracker_config("boosttrack", None, {})          # packaged BoostTrack++ defaults
    tracker = BoostTrack(**cfg, reid_weights=Path(reid), device=dev, half=False)
    model = YOLO(a.weights or default_yolo())

    out, id_map = {}, {}; t0 = time.time()
    for key, img in frame_iter(a.source, a.start_frame, a.end_frame):
        r = model.predict(img, conf=a.conf, imgsz=a.imgsz, classes=[0], verbose=False, device=dev)[0]
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy().astype(np.float32); sc = r.boxes.conf.cpu().numpy().astype(np.float32)
            dets = np.concatenate([xyxy, sc[:, None], np.zeros((len(sc), 1), np.float32)], 1)
        else:
            dets = np.zeros((0, 6), np.float32)
        tr = tracker.update(dets, img)
        ids, boxes = [], []
        for row in (tr if tr is not None and len(tr) else []):
            x1, y1, x2, y2, tid = [float(v) for v in row[:5]]
            pid = id_map.setdefault(int(tid), len(id_map) + 1)     # positive, unique per identity
            ids.append(pid); boxes.append([x1, y1, x2 - x1, y2 - y1])
        out[key] = {"tracked_ids": ids, "tracked_bbox": boxes, "frame_path": key}
    write_results(a.out, a.source, out, "boosttrack++", t0)


if __name__ == "__main__":
    main()
