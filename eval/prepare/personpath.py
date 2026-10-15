"""PersonPath22 -> PHALP GT pkls (visible boxes).  anno_visible_2022/<video>.json: entities [{bb [x,y,w,h], blob.frame_idx, id, labels, ...}].

Official filter (PersonPath22 App. D): the *visible* annotation set already excludes fully-occluded instances (the amodal
set has ~40 % more entities); entities labelled 'crowd' are regions of unlabelled people -> stored per frame as extra_data["ignore_regions"]
(not GT people; trackeval_bridge.py writes them as MOTChallenge class-8 'distractor' rows so TrackEval drops tracker boxes matched to them;
eval.metrics has no ignore support, so its FP count is an upper bound).  One box per (frame, id) (larger kept).
'person_in_background' / 'standing_person' / 'sitting_person' are kept as people.  Report as "PersonPath22-206 (official filter applied)".

    python -m eval.prepare.personpath   # $PHALPPP_DATA/personpath22/{annotation,raw_data} -> personpath22/gt/<uid_vid_XXXXX>.pkl + summary.json
Clip id: personpath/<uid_vid_XXXXX>  (source = personpath22/raw_data/<uid_vid_XXXXX>.mp4)
"""
import glob, json, os, pickle, sys
import numpy as np

from eval.datasets import D

ROOT = D("personpath22"); OUT = D("personpath22", "gt")


def main():
    os.makedirs(OUT, exist_ok=True); splits = json.load(open(f"{ROOT}/annotation/splits.json")); meta = json.load(open(f"{ROOT}/annotation/anno_visible_2022.json"))["samples"]
    rows = []
    for j in sorted(glob.glob(f"{ROOT}/annotation/anno_visible_2022/*.json")):
        vid = os.path.basename(j)[:-5]; stem = vid[:-4]
        vids = [f"{ROOT}/raw_data/{vid}"] if os.path.isfile(f"{ROOT}/raw_data/{vid}") else glob.glob(f"{ROOT}/raw_data/{vid}/*")
        if not vids:
            continue
        d = json.load(open(j)); gt = {}; n_crowd = 0
        for e in d["entities"]:
            f = int(e["blob"]["frame_idx"]) + 1; x, y, w, h = e["bb"]
            g = gt.setdefault(f"{f:06d}.jpg", {"gt_bbox": [], "extra_data": {"gt_track_id": [], "gt_class": [], "ignore_regions": []}})
            if (e.get("labels") or {}).get("crowd"):          # official protocol: 'crowd' entities are ignore regions, not people
                g["extra_data"]["ignore_regions"].append([float(x), float(y), float(w), float(h)]); n_crowd += 1; continue
            g["gt_bbox"].append([float(x), float(y), float(w), float(h)]); g["extra_data"]["gt_track_id"].append(int(e["id"]))
        n_dup = 0
        for v in gt.values():     # one box per (frame, id) -- the annotation repeats some ids with two boxes; keep the larger
            ids = v["extra_data"]["gt_track_id"]; bbs = v["gt_bbox"]
            if len(ids) != len(set(ids)):
                best = {}
                for i, (tid, bb) in enumerate(zip(ids, bbs)):
                    if tid not in best or bb[2] * bb[3] > bbs[best[tid]][2] * bbs[best[tid]][3]:
                        best[tid] = i
                keep = sorted(best.values()); n_dup += len(ids) - len(keep)
                v["gt_bbox"] = [bbs[i] for i in keep]; v["extra_data"]["gt_track_id"] = [ids[i] for i in keep]
            v["gt_bbox"] = np.asarray(v["gt_bbox"], np.float32).reshape(-1, 4)
        if n_dup or n_crowd:
            print(f"  {stem}: removed {n_dup} duplicate (frame, id) rows; {n_crowd} crowd boxes -> ignore_regions", flush=True)
        pickle.dump(gt, open(f"{OUT}/{stem}.pkl", "wb"), protocol=4)
        m = meta[vid]["metadata"]; ids = {i for v in gt.values() for i in v["extra_data"]["gt_track_id"]}
        split = "train" if vid in splits["train"] else ("test" if vid in splits["test"] else "?")
        # re-entry statistics: ids with a gap > 2 s
        last, gaps = {}, 0
        for f in sorted(gt):
            n = int(f[:6])
            for i in gt[f]["extra_data"]["gt_track_id"]:
                if i in last and n - last[i] > 2 * m["fps"]:
                    gaps += 1
                last[i] = n
        rows.append((stem, split, int(m["number_of_frames"]), round(m["fps"], 2), len(ids), gaps, os.path.basename(vids[0])))
    print(f"{'video':<16} {'split':<5} {'frames':>6} {'fps':>6} {'ids':>4} {'re-entries>2s':>13}")
    for r in rows:
        print(f"{r[0]:<16} {r[1]:<5} {r[2]:>6} {r[3]:>6} {r[4]:>4} {r[5]:>13}")
    json.dump({r[0]: dict(split=r[1], frames=r[2], fps=r[3], ids=r[4], reentries=r[5], file=r[6]) for r in rows}, open(f"{OUT}/summary.json", "w"), indent=1)
    print(len(rows), "videos converted; train", sum(r[1] == "train" for r in rows), "test", sum(r[1] == "test" for r in rows))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(__doc__); sys.exit(0 if sys.argv[1] in ("-h", "--help") else 2)
    main()
