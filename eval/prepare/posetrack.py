#!/usr/bin/env python
"""PoseTrack18 (training / validation clips) and PoseTrack21 MOT-task validation (benchmark) -> PHALP GT pkls.

    python -m eval.prepare.posetrack pt18      # posetrack18/annotations/{train,val}/<seq>.json + images/{train,val}/<seq>/
                                               #  -> posetrack18/gt_train/<seq>.pkl, gt_val/<seq>.pkl   (clip ids posetrack/<seq>)
    python -m eval.prepare.posetrack pt21      # posetrack21/posetrack_mot/mot/val/<seq>/{gt/gt.txt,image_info.json} + images/val/<seq>/
                                               #  -> posetrack21/gt/<seq>.pkl + index.json                (clip ids pt21/<seq>)

PoseTrack18: only labelled frames are kept (~30 consecutive frames per training sequence); boxes from the annotation bbox when
present, else from the visible keypoints with a 15 % margin, clipped to the frame; zero-area boxes dropped.
PoseTrack21 MOT task (val = PoseTrack18 val sequences, disjoint from the PoseTrack18 *train* sequences used for training): every
frame of the sequence is a key (empty frames included so false positives count); ignore polygons are stored as their bounding boxes
in extra_data.ignore_regions (trackeval_bridge turns them into distractor rows; the official PT21 evaluation uses the polygons
themselves, so ours is a slightly larger ignore area).
"""
import glob, json, os, pickle, sys
from collections import defaultdict

import joblib
import numpy as np

from eval.datasets import D

PT18 = D("posetrack18"); PT21_MOT = D("posetrack21", "posetrack_mot", "mot", "val"); PT21_IMG = D("posetrack21", "images", "val")


def pt_convert(split, seq):
    d = json.load(open(f"{PT18}/annotations/{split}/{seq}.json"))
    imgs = {im["id"]: im for im in d["images"]}
    W = H = None
    first = sorted(glob.glob(f"{PT18}/images/{split}/{seq}/*.jpg"))
    if first:
        import cv2
        im0 = cv2.imread(first[0])
        if im0 is not None:
            H, W = im0.shape[:2]
    per = {}
    for a in d["annotations"]:
        im = imgs.get(a["image_id"])
        if im is None or not im.get("is_labeled", True):
            continue
        bb = a.get("bbox")
        if not bb or bb[2] <= 0 or bb[3] <= 0:                 # box from the visible keypoints + 15 %
            kp = np.asarray(a.get("keypoints", []), np.float32).reshape(-1, 3); kp = kp[kp[:, 2] > 0]
            if len(kp) < 2:
                continue
            x1, y1 = kp[:, 0].min(), kp[:, 1].min(); w, h = kp[:, 0].max() - x1, kp[:, 1].max() - y1
            bb = [x1 - 0.15 * w, y1 - 0.15 * h, 1.3 * w, 1.3 * h]
        if W and H:                                             # clip to the frame
            x1, y1 = max(0.0, float(bb[0])), max(0.0, float(bb[1])); x2, y2 = min(float(W), bb[0] + bb[2]), min(float(H), bb[1] + bb[3])
            bb = [x1, y1, x2 - x1, y2 - y1]
        if bb[2] <= 0 or bb[3] <= 0:
            continue
        key = os.path.basename(im["file_name"])
        e = per.setdefault(key, {"gt_bbox": [], "extra_data": {"gt_track_id": [], "gt_class": []}})
        e["gt_bbox"].append([float(v) for v in bb]); e["extra_data"]["gt_track_id"].append(int(a["track_id"]))
    for v in per.values():
        v["gt_bbox"] = np.asarray(v["gt_bbox"], np.float32).reshape(-1, 4)
    return per


def pt18():
    for split in ("train", "val"):
        out = f"{PT18}/gt_{split}"; os.makedirs(out, exist_ok=True); n = 0; skipped = 0
        for j in sorted(glob.glob(f"{PT18}/annotations/{split}/*.json")):
            seq = os.path.basename(j)[:-5]
            if not os.path.isdir(f"{PT18}/images/{split}/{seq}"):
                skipped += 1; continue
            need = {os.path.basename(im["file_name"]) for im in json.load(open(j))["images"]}
            if not need <= set(os.listdir(f"{PT18}/images/{split}/{seq}")):
                skipped += 1; continue                           # partially extracted sequence
            gt = pt_convert(split, seq)
            if gt:
                pickle.dump(gt, open(f"{out}/{seq}.pkl", "wb"), protocol=4); n += 1
        print(f"[pt18] {split}: {n} sequences converted, {skipped} without (complete) images -> {out}", flush=True)


def pt21():
    out = D("posetrack21", "gt"); os.makedirs(out, exist_ok=True); index = {}
    for seq in sorted(os.listdir(PT21_MOT)):
        info = json.load(open(f"{PT21_MOT}/{seq}/image_info.json"))
        rows = defaultdict(list)
        for line in open(f"{PT21_MOT}/{seq}/gt/gt.txt"):
            p = line.strip().split(",")
            if len(p) >= 6:
                rows[int(p[0])].append((int(p[1]), *map(float, p[2:6])))
        gt = {}; nb = 0; ids = set()
        for im in info:
            k = os.path.basename(im["file_name"]); r = rows.get(int(im["frame_index"]), [])
            bb = np.asarray([x[1:] for x in r], np.float32).reshape(-1, 4); tid = [x[0] for x in r]
            ign = [[min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
                   for xs, ys in zip(im.get("ignore_regions_x", []), im.get("ignore_regions_y", [])) if len(xs) >= 3]
            gt[k] = {"gt_bbox": bb, "extra_data": {"gt_track_id": tid, "gt_class": [], "ignore_regions": ign}}
            nb += len(tid); ids.update(tid)
        missing = [k for k in gt if not os.path.isfile(f"{PT21_IMG}/{seq}/{k}")]
        if missing:
            print(f"WARN {seq}: {len(missing)} GT frames without image", file=sys.stderr)
        joblib.dump(gt, f"{out}/{seq}.pkl")
        index[seq] = {"frames": len(gt), "boxes": nb, "ids": len(ids), "n_img": len(os.listdir(f"{PT21_IMG}/{seq}"))}
    json.dump(index, open(f"{out}/index.json", "w"), indent=1)
    v = list(index.values())
    print(f"{len(index)} seqs, frames {sum(x['frames'] for x in v)}, boxes {sum(x['boxes'] for x in v)}, ids {sum(x['ids'] for x in v)}, "
          f"frame/img mismatches {sum(x['frames'] != x['n_img'] for x in v)}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "-h"
    if cmd not in ("pt18", "pt21"):
        print(__doc__); sys.exit(0 if cmd in ("-h", "--help") else 2)
    {"pt18": pt18, "pt21": pt21}[cmd]()
