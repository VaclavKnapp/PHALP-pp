#!/usr/bin/env python
"""Track every person in a video (or a folder of images) with PHALP++.

    python track.py --video path/to/video.mp4
    python track.py --video path/to/frames/ --output out/ --render
    python track.py --video clip.mp4 --config configs/phalppp.yaml --device cuda video.end_frame=300 detector.imgsz=1280
    python track.py --video film.mp4 tracking_mode=offline      # after tracking, merge split identities (phalppp/offline.py)

Writes to the output folder (default ``outputs/<video name>``):
    results/demo_<name>.pkl   full PHALP-format results (boxes, ids, masks, SMPL, faces, ...; see phalppp/export.py)
    tracks.csv / tracks.json  observed boxes per frame and track id (x, y, w, h in pixels)
    tracks.mp4                (--render) the input frames with track boxes and ids
Trailing ``key=value`` arguments override config fields (see configs/phalppp.yaml and phalppp/tracker/config.py).
``tracking_mode=online`` (default) is the causal tracker; with ``tracking_mode=offline`` the ids in all outputs are the clustered
ones and ``results/demo_<name>_offline.json`` lists which online ids were merged.
"""
import argparse
import logging
import os
import sys

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")   # torch >= 2.6: third-party checkpoints pickle more than tensors

from phalppp.run import DEFAULT_CONFIG, load_config, run_tracker   # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="video file (.mp4/.avi/.mov/.mkv/...) or folder of .jpg/.png frames")
    ap.add_argument("--config", default=DEFAULT_CONFIG, help="YAML config (default: configs/phalppp.yaml, the released model)")
    ap.add_argument("--output", default=None, help="output folder (default: outputs/<video name>)")
    ap.add_argument("--device", default=None, help="cuda | cuda:N | cpu (default: from the config)")
    ap.add_argument("--render", action="store_true", help="also write tracks.mp4 with the boxes and ids drawn on the frames")
    ap.add_argument("overrides", nargs="*", help="config overrides key=value")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s")
    src = os.path.abspath(args.video)
    if not os.path.exists(src):
        ap.error(f"--video {args.video}: no such file or folder")
    name = os.path.splitext(os.path.basename(os.path.normpath(src)))[0]
    out = os.path.abspath(args.output or os.path.join("outputs", name))
    ov = [f"video.source={src}", f"video.output_dir={out}"] + ([f"device={args.device}"] if args.device else []) + list(args.overrides)
    cfg = load_config(args.config, ov)

    pkl = run_tracker(cfg)
    from phalppp import export
    rows = export.load_tracks(pkl)
    export.write_csv(rows, os.path.join(out, "tracks.csv"))
    export.write_json(rows, os.path.join(out, "tracks.json"))
    n_ids = len({r["track_id"] for r in rows})
    logging.info("%d boxes, %d identities -> %s (tracks.csv, tracks.json, %s)", len(rows), n_ids, out, os.path.relpath(pkl, out))
    if args.render:
        fps = float(cfg.render.fps)
        if os.path.isfile(src):
            import cv2
            cap = cv2.VideoCapture(src); fps = cap.get(cv2.CAP_PROP_FPS) or fps; cap.release()
        n = export.render_boxes(pkl, os.path.join(out, "tracks.mp4"), fps=fps)
        logging.info("rendered %d frames -> %s", n, os.path.join(out, "tracks.mp4"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
