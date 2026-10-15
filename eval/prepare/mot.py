#!/usr/bin/env python
"""MOT-format ground truth (DanceTrack, SportsMOT, MOT17, MOT20) -> PHALP GT pkls, and the MOT17 / MOT20 val-half split.

    python -m eval.prepare.mot dancetrack     # $PHALPPP_DATA/dancetrack/{train,val}/<seq>  -> dancetrack/gt/<seq>.pkl
    python -m eval.prepare.mot sportsmot      # $PHALPPP_DATA/sportsmot/{train,val}/<seq>   -> sportsmot/gt/<seq>.pkl
    python -m eval.prepare.mot mot17 | mot20  # $PHALPPP_DATA/MOT17/train/MOT17-*-FRCNN, MOT20/train/MOT20-*  -> mot17_gt / mot20_gt
    python -m eval.prepare.mot mothalf        # first / second halves of the MOT17 (7 FRCNN) and MOT20 (4) train sequences
                                              #  -> mot_half_gt/<seq>__h1.pkl / __h2.pkl + ranges.json (clip ids mot17h/<seq>__h1 ...)

MOT17 / MOT20 keep class 1 (pedestrian) rows with the 'consider' flag set, as the official evaluation does.  The val-half protocol:
<seq>__h1 = first half (training side), <seq>__h2 = second half (benchmark side).
"""
import glob, json, os, pickle, sys
import numpy as np

from eval.datasets import D


def roots():
    return {
        "dancetrack": dict(seq_dirs=sorted(glob.glob(D("dancetrack", "train*", "dancetrack*")) + glob.glob(D("dancetrack", "val", "dancetrack*"))),
                           out=D("dancetrack", "gt"), digits=8, filt=lambda r: True),
        "sportsmot": dict(seq_dirs=sorted(glob.glob(D("sportsmot", "train", "v_*")) + glob.glob(D("sportsmot", "val", "v_*"))),
                          out=D("sportsmot", "gt"), digits=6, filt=lambda r: True),
        "mot17": dict(seq_dirs=sorted(glob.glob(D("MOT17", "train", "MOT17-*-FRCNN"))), out=D("mot17_gt"), digits=6,
                      filt=lambda r: int(r[6]) == 1 and int(r[7]) == 1),
        "mot20": dict(seq_dirs=sorted(glob.glob(D("MOT20", "train", "MOT20-*"))), out=D("mot20_gt"), digits=6,
                      filt=lambda r: int(r[6]) == 1 and int(r[7]) == 1),
    }


def convert(seq_dir, digits, filt):
    gt = {}
    for line in open(os.path.join(seq_dir, "gt", "gt.txt")):
        r = line.strip().split(",")
        if len(r) < 6 or not filt(r):
            continue
        key = f"{int(r[0]):0{digits}d}.jpg"
        e = gt.setdefault(key, {"gt_bbox": [], "extra_data": {"gt_track_id": [], "gt_class": []}})
        e["gt_bbox"].append([float(r[2]), float(r[3]), float(r[4]), float(r[5])]); e["extra_data"]["gt_track_id"].append(int(r[1]))
    for v in gt.values():
        v["gt_bbox"] = np.asarray(v["gt_bbox"], np.float32).reshape(-1, 4)
    return gt


def convert_all(name):
    spec = roots()[name]; os.makedirs(spec["out"], exist_ok=True)
    print(f"{'sequence':<22} {'frames':>6} {'gt frames':>9} {'boxes':>7} {'ids':>4} {'split':>6}")
    for d in spec["seq_dirs"]:
        seq = os.path.basename(d); gt = convert(d, spec["digits"], spec["filt"])
        n_img = len(glob.glob(os.path.join(d, "img1", "*.jpg")))
        ids = {t for v in gt.values() for t in v["extra_data"]["gt_track_id"]}; boxes = sum(len(v["gt_bbox"]) for v in gt.values())
        split = "val" if "/val/" in d else "train"
        pickle.dump(gt, open(os.path.join(spec["out"], f"{seq}.pkl"), "wb"), protocol=4)
        print(f"{seq:<22} {n_img:>6} {len(gt):>9} {boxes:>7} {len(ids):>4} {split:>6}")


def mothalf():
    out = D("mot_half_gt"); os.makedirs(out, exist_ok=True); ranges = {}; R = roots()
    for ds in ("mot17", "mot20"):
        spec = R[ds]
        for sd in spec["seq_dirs"]:
            seq = os.path.basename(sd); n = len(glob.glob(f"{sd}/img1/*.jpg")); gt = convert(sd, spec["digits"], spec["filt"])
            h = n // 2
            for tag, (s0, e0) in (("h1", (0, h)), ("h2", (h, n))):
                name = f"{seq}__{tag}"
                sub = {k: v for k, v in gt.items() if s0 < int(k[:-4]) <= e0}      # frame files are 1-based: index i -> file i+1
                pickle.dump(sub, open(f"{out}/{name}.pkl", "wb"), protocol=4)
                ranges[name] = [s0, e0]
            print(f"[mothalf] {seq}: {n} frames -> h1 [0,{h}) h2 [{h},{n})", flush=True)
    json.dump(ranges, open(f"{out}/ranges.json", "w"), indent=1)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "-h"
    if cmd not in ("dancetrack", "sportsmot", "mot17", "mot20", "mothalf"):
        print(__doc__); sys.exit(0 if cmd in ("-h", "--help") else 2)
    mothalf() if cmd == "mothalf" else convert_all(cmd)


if __name__ == "__main__":
    main()
