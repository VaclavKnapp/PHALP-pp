"""AVA v2.2 -> PHALP clips + GT.  For each downloaded validation movie, cut the annotated 15-minute segment (900-1800 s) into
--minutes-long clips at the movie's native frame rate, and write a GT pkl with the person boxes (ids at 1 fps keyframes).

    python -m eval.prepare.ava [--minutes 3 --per-video 2 --max-videos 16]

Inputs: $PHALPPP_DATA/ava/annotations/ava_val_v2.2.csv and ava/videos/<video id>.<ext>; outputs ava/clips/<vid>_t<start>/ + manifest.json.

GT keys are the frame names PHALP assigns to an mp4 (%06d.jpg from 1); only annotated keyframes carry boxes (the evaluator scores
those frames).  AVA person_id is consistent within a shot-level track only, so AVA measures intra-shot identity; it is kept for
comparability with the PHALP / 4D-Humans numbers, not as a long-range benchmark.
"""
import argparse, csv, glob, json, os, pickle, subprocess
import cv2, numpy as np

from eval.datasets import D

ROOT = D("ava"); OUT = D("ava", "clips")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--minutes", type=float, default=3.0); ap.add_argument("--per-video", type=int, default=2)
    ap.add_argument("--max-videos", type=int, default=16); a = ap.parse_args()
    ann = {}
    for r in csv.reader(open(f"{ROOT}/annotations/ava_val_v2.2.csv")):
        ann.setdefault(r[0], {}).setdefault(int(r[1]), {})[(float(r[2]), float(r[3]), float(r[4]), float(r[5]))] = int(r[7])
    vids = sorted(glob.glob(f"{ROOT}/videos/*"))[:a.max_videos]; os.makedirs(OUT, exist_ok=True); manifest = {}
    for path in vids:
        vid = os.path.splitext(os.path.basename(path))[0]
        if vid not in ann:
            continue
        cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS); W = int(cap.get(3)); H = int(cap.get(4)); cap.release()
        if not (10 < fps < 70) or W == 0:
            print("skip (unreadable)", vid); continue
        L = int(round(a.minutes * 60)); starts = [900 + k * int((900 - L) / max(1, a.per_video - 1)) for k in range(a.per_video)]
        for st in starts:
            clip = f"{vid}_t{st}"; cdir = f"{OUT}/{clip}"; os.makedirs(cdir, exist_ok=True); mp4 = f"{cdir}/{clip}.mp4"
            if not os.path.exists(mp4):   # re-encode the segment at a fixed 960-wide size so frame indices are exact
                subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", str(st), "-t", str(L), "-i", path,
                                "-vf", "scale=960:-2", "-r", str(fps), "-an", "-c:v", "libx264", "-crf", "20", mp4], check=True)
            cap = cv2.VideoCapture(mp4); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); w = int(cap.get(3)); h = int(cap.get(4)); cap.release()
            gt = {}
            for t in range(st, st + L):
                boxes = ann[vid].get(t, {})
                f = int(round((t - st) * fps)) + 1
                if f > n:
                    break
                gt[f"{f:06d}.jpg"] = {"gt_bbox": np.asarray([[x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h] for (x1, y1, x2, y2) in boxes], np.float32).reshape(-1, 4),
                                      "extra_data": {"gt_track_id": list(boxes.values()), "gt_class": []}}
            pickle.dump(gt, open(f"{cdir}/{clip}.pkl", "wb"), protocol=4)
            ids = {i for v in gt.values() for i in v["extra_data"]["gt_track_id"]}; nb = sum(len(v["gt_bbox"]) for v in gt.values())
            manifest[clip] = dict(video=vid, start_s=st, seconds=L, fps=fps, frames=n, size=[w, h], keyframes=len(gt), boxes=nb, ids=len(ids))
            print(f"{clip}: {n} frames @ {fps:.3f} fps, {len(gt)} keyframes, {nb} boxes, {len(ids)} ids", flush=True)
    json.dump(manifest, open(f"{OUT}/manifest.json", "w"), indent=1); print("wrote manifest")


if __name__ == "__main__":
    main()
