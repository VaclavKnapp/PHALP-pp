"""Ultralytics trackers (ByteTrack, BoT-SORT, BoT-SORT + ReID, OC-SORT, Deep OC-SORT, TrackTrack) on the SAME detections as PHALP++.

    python -m baselines.run_ultra_tracker --tracker bytetrack --source <mp4 | image dir> --out <run dir> [--start-frame s] [--end-frame e]

Detector: YOLO11x-seg person detections (imgsz 1024, conf 0.3), identical to ``detector.name=yolo11x_seg`` of PHALP++, run through
``model.track(persist=True, tracker=<yaml>)`` with the tracker's packaged default configuration.  ``botsort_reid`` is BoT-SORT with
``with_reid: True`` (baselines/botsort_reid.yaml; ``model: auto`` = appearance features taken from the YOLO detector).
Runs in the PHALP++ environment (ultralytics is a PHALP++ dependency; AGPL-3.0).
"""
import os
import time

from ._common import contract_args, default_yolo, frame_iter, write_results

HERE = os.path.dirname(os.path.abspath(__file__))
TRACKERS = {"bytetrack": "bytetrack.yaml", "botsort": "botsort.yaml", "botsort_reid": os.path.join(HERE, "botsort_reid.yaml"),
            "ocsort": "ocsort.yaml", "deepocsort": "deepocsort.yaml", "tracktrack": "tracktrack.yaml"}


def main(argv=None):
    ap = contract_args(__doc__)
    ap.add_argument("--tracker", default="bytetrack", choices=sorted(TRACKERS))
    ap.add_argument("--weights", default=None, help="YOLO weights (default: $PHALPPP_CACHE/yolo/yolo11x-seg.pt)")
    ap.add_argument("--imgsz", type=int, default=1024); ap.add_argument("--conf", type=float, default=0.3)
    a = ap.parse_args(argv)
    from ultralytics import YOLO
    model = YOLO(a.weights or default_yolo())
    out = {}; t0 = time.time()
    for key, img in frame_iter(a.source, a.start_frame, a.end_frame):
        r = model.track(img, persist=True, tracker=TRACKERS[a.tracker], conf=a.conf, imgsz=a.imgsz, classes=[0], verbose=False)[0]
        ids, boxes = [], []
        if r.boxes is not None and r.boxes.id is not None:
            for tid, xyxy in zip(r.boxes.id.int().tolist(), r.boxes.xyxy.cpu().numpy()):
                x1, y1, x2, y2 = [float(v) for v in xyxy]; ids.append(int(tid)); boxes.append([x1, y1, x2 - x1, y2 - y1])
        out[key] = {"tracked_ids": ids, "tracked_bbox": boxes, "frame_path": key}
    write_results(a.out, a.source, out, a.tracker, t0)


if __name__ == "__main__":
    main()
