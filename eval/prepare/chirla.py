"""CHIRLA (22 ids, 7 cameras, 5-min videos, long absences) -> PHALP GT pkls and mp4 transcodes.

    python -m eval.prepare.chirla gt          # $PHALPPP_DATA/chirla/annotations/<seq>/<camera>.json -> chirla/gt/<seq>__<camera>.pkl
    python -m eval.prepare.chirla transcode   # chirla/videos/<seq>/<camera>.avi -> chirla/mp4/<seq>__<camera>.mp4 (clips of the splits)

annotations/<seq>/<camera>.json = {frame_number: [{"id": pid, "BboxP": [x1, y1, x2, y2]}, ...]} (1-based frames, every frame).
Clip id: chirla/<seq>__<camera_stem>.  The tracker's frame reader does not accept the original .avi files, hence the transcode (ffmpeg).
"""
import glob, json, os, pickle, subprocess, sys
import numpy as np

from eval.datasets import D, load_splits

ROOT = D("chirla"); OUT = D("chirla", "gt")


def transcode():
    clips = sorted({c for v in load_splits().values() for c in v if c.startswith("chirla/")})
    os.makedirs(D("chirla", "mp4"), exist_ok=True); n = 0
    for c in clips:
        name = os.path.basename(c); seq, cam = name.split("__", 1); src = f"{ROOT}/videos/{seq}/{cam}.avi"; dst = D("chirla", "mp4", f"{name}.mp4")
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            continue
        rc = subprocess.call(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-an", dst])
        print(f"[chirla] {name}: {'ok' if rc == 0 else f'FAILED rc {rc}'}", flush=True); n += 1
    print(f"[chirla] {n} transcoded")


def gt():
    os.makedirs(OUT, exist_ok=True); rows = []
    for j in sorted(glob.glob(f"{ROOT}/annotations/*/*.json")):
        seq = os.path.basename(os.path.dirname(j)); cam = os.path.splitext(os.path.basename(j))[0]
        d = json.load(open(j)); gt = {}
        for k, ents in d.items():
            boxes = [[e["BboxP"][0], e["BboxP"][1], e["BboxP"][2] - e["BboxP"][0], e["BboxP"][3] - e["BboxP"][1]] for e in ents]
            gt[f"{int(k):06d}.jpg"] = {"gt_bbox": np.asarray(boxes, np.float32).reshape(-1, 4), "extra_data": {"gt_track_id": [int(e["id"]) for e in ents], "gt_class": []}}
        pickle.dump(gt, open(f"{OUT}/{seq}__{cam}.pkl", "wb"), protocol=4)
        ids = {i for v in gt.values() for i in v["extra_data"]["gt_track_id"]}; nb = sum(len(v["gt_bbox"]) for v in gt.values())
        # absence statistics: longest gap (frames) between consecutive appearances of the same id
        last, gaps = {}, []
        for f in sorted(gt):
            for i in gt[f]["extra_data"]["gt_track_id"]:
                n = int(f[:6])
                if i in last and n - last[i] > 30:
                    gaps.append(n - last[i])
                last[i] = n
        rows.append((f"{seq}__{cam}", len(gt), nb, len(ids), max(gaps) if gaps else 0, sum(g > 300 for g in gaps)))
    print(f"{'clip':<42} {'frames':>6} {'boxes':>6} {'ids':>3} {'longest gap(fr)':>15} {'gaps>10s':>8}")
    for r in rows:
        print(f"{r[0]:<42} {r[1]:>6} {r[2]:>6} {r[3]:>3} {r[4]:>15} {r[5]:>8}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "-h"
    if cmd not in ("gt", "transcode"):
        print(__doc__); sys.exit(0 if cmd in ("-h", "--help") else 2)
    {"gt": gt, "transcode": transcode}[cmd]()
