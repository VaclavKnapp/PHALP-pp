#!/usr/bin/env python
"""Hannah benchmark (Hannah and Her Sisters, Technicolor face-track annotations): GT copies of the focal-character clips and
whole-film clips.  CPU only.

    python -m eval.prepare.hannah dedup        # GT copies of the focal-character clips: one box per (frame, character), groups -> ignore
    python -m eval.prepare.hannah master       # the DVD title -> 23.976 fps 996x560 master video (ffmpeg)
    python -m eval.prepare.hannah calibrate    # master-video frame offset vs annotation frames
    python -m eval.prepare.hannah build        # whole-film clips + GT + manifest  -> clip ids hannahfull/<name>
    python -m eval.prepare.hannah fix_cut_frames
    python -m eval.prepare.hannah check        # spot checks (overlays, equality with the focal-character clips)

Inputs under $PHALPPP_DATA/hannah: ``A1_t00.mkv`` (the film's DVD title, NTSC, telecined 29.97), ``Annotations/`` (the Technicolor
Hannah annotation release: hannah_video_faces.txt, hannah_video_tracks.txt, hannah_cast.txt, hannah_video_shots.txt) and
``char_clips/<NNmin>/<clip>/<clip>.{mp4,pkl,json}`` (the 6 test + 2 long focal-character clips of bench_paper, distributed with the
paper's evaluation data; their .json lists the annotated frame segments).

Master: the DVD title converted to 23.976 fps 996x560 with ffmpeg's fps=24000/1001 filter.  This is the conversion that reproduces the
focal-character clips (correlation 0.998 on every tested frame at one constant offset; inverse telecine does not).  Annotation frame af
maps to master frame af + DELTA, DELTA measured by `calibrate` on the focal-character clips (must agree everywhere).

Labels: Annotations/hannah_video_faces.txt (x, y, w, h in 996x560, track id) + hannah_video_tracks.txt (track -> character id): the
focal-character clip GT equals these rows exactly.  Group annotations (cast names SPECTATOR*, CROWD*) become
extra_data['ignore_regions']; one box per (frame, character), larger kept (same rule as `dedup`).

Split of the film (by time, cut at shot boundaries):
  benchmark side  = annotation frames [0, BENCH_END) -- the first ~40 min, which already contains all of today's test and long
                    clips.  Clips: bench20_00 / bench20_01 (two ~20-min halves split at a shot boundary), bench10_k / bench05_k /
                    bench02_k / bench01_k (10-, 5-, 2-, 1-min windows); today's 6 test + 2 long clips stay as they are.
  training side   = the rest of the film, minus every shot that contains a frame of a test / long clip (01min/C135_MICKEY_s13 and
                    s28 live there) and its neighbouring shots; cut into <= 10-min clips at shot boundaries (train10_k).
Clip ids: hannahfull/<name>.
"""
import glob, json, os, pickle, re, subprocess, sys
from collections import defaultdict

import joblib
import numpy as np

from phalppp.paths import work_dir
from eval import metrics as _shim  # noqa: F401  (numpy._core pickle shim: GT pkls written under numpy 2.x)
from eval.datasets import D, clips_of

ANN = D("hannah", "Annotations"); CLIPS = D("hannah", "char_clips"); MOVIE = D("hannah", "A1_t00.mkv"); DEDUP = D("hannah", "gt_dedup")
OUT = D("hannah", "full"); MASTER = f"{OUT}/master_23976_996x560.mp4"; CLIPDIR = f"{OUT}/clips"
FPS = 24000 / 1001
BENCH_END = 57600            # ~40 min of annotation frames
TEN, ONE = 14385, 1439       # 10-min / 1-min clips (frames at 23.976)


def read_table(name):
    rows = []
    for line in open(f"{ANN}/{name}"):
        if line.startswith("#") or "=" in line or not line.strip():
            continue
        rows.append(line.rstrip("\n").split("\t") if "\t" in line else line.split())
    return rows


def load_annotations():
    faces = defaultdict(list)
    for r in read_table("hannah_video_faces.txt"):
        faces[int(r[0])].append((float(r[1]), float(r[2]), float(r[3]), float(r[4]), int(r[5])))
    track_char = {int(r[0]): int(r[1]) for r in read_table("hannah_video_tracks.txt")}
    cast = {int(r[0]): r[1] for r in read_table("hannah_cast.txt")}
    shots = [(int(r[0]), int(r[1])) for r in read_table("hannah_video_shots.txt")]
    groups = {i for i, n in cast.items() if n.startswith(("SPECTATOR", "CROWD"))}
    return faces, track_char, cast, shots, groups


def gt_frame(rows, track_char, groups):
    per = {}; ign = []
    for x, y, w, h, tr in rows:
        ch = track_char.get(tr)
        if ch is None:
            continue
        if ch in groups:
            ign.append([x, y, w, h]); continue
        if ch not in per or w * h > per[ch][2] * per[ch][3]:
            per[ch] = (x, y, w, h, tr)
    ids = sorted(per)
    return {"gt_bbox": np.asarray([per[i][:4] for i in ids], np.float32).reshape(-1, 4),
            "extra_data": {"gt_track_id": ids, "gt_class": [], "orig_track_id": [per[i][4] for i in ids], "ignore_regions": ign}}


# ------------------------------------------------------------------------------------------------ calibration
def _gray(img):
    import cv2
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (166, 93)).astype(np.float32)


def _ncc(a, b):
    a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-6))


def calibrate(guess=-52, search=4, per_clip=60, margin=0.004):
    """Offset DELTA (master frame = annotation frame + DELTA) from frames with motion only: in static shots neighbouring frames are
    near-identical and the best match is ambiguous, so a point counts only if its best correlation beats the runner-up by `margin`.
    Requires >= 90 % of the decisive points to agree."""
    import cv2
    from collections import Counter
    clips = test_long_clips() + ["01min/C011_CAROL_s01", "02min/C035_HOLLY_s07", "07min/C135_MICKEY_s03"]      # extra clips used when present
    m = cv2.VideoCapture(MASTER); n_master = int(m.get(cv2.CAP_PROP_FRAME_COUNT)); res = []
    for c in clips:
        if not os.path.isfile(f"{CLIPS}/{c}/{c.split('/')[1]}.json"):
            continue
        j = json.load(open(f"{CLIPS}/{c}/{c.split('/')[1]}.json")); cap = cv2.VideoCapture(f"{CLIPS}/{c}/{c.split('/')[1]}.mp4")
        pts = [(s, cf) for s in j["segments"] for cf in range(s["clip_frame_start"] + 2, s["clip_frame_end"] - 2, 7)]
        for s, cf in [pts[int(k)] for k in np.linspace(0, len(pts) - 1, min(per_clip, len(pts)))] if pts else []:
            af = s["annot_frame_start"] + cf - s["clip_frame_start"]
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(cf)); ok, a = cap.read()
            if not ok:
                continue
            ga = _gray(a); m.set(cv2.CAP_PROP_POS_FRAMES, max(0, af + guess - search)); sc = []
            for k in range(2 * search + 1):
                ok, b = m.read()
                if not ok:
                    break
                sc.append((_ncc(ga, _gray(b)), guess - search + k))
            sc.sort(reverse=True)
            if len(sc) > 1 and sc[0][0] > 0.98 and sc[0][0] - sc[1][0] >= margin:
                res.append((c, int(af), sc[0][1], round(sc[0][0], 4), round(sc[0][0] - sc[1][0], 4)))
    cnt = Counter(r[2] for r in res); mode, n = cnt.most_common(1)[0] if cnt else (None, 0)
    share = n / max(1, len(res))
    print(f"master frames {n_master}; decisive calibration points {len(res)}; offsets {dict(cnt)}; mode {mode} ({share:.0%})")
    by_clip = {}
    for r in res:
        by_clip.setdefault(r[0], Counter())[r[2]] += 1
    for c, ct in by_clip.items():
        print(f"   {c:24s} {dict(ct)}")
    ok = len(res) >= 30 and share >= 0.9
    json.dump({"delta": mode, "share": share, "points": res, "ok": ok, "n_master": n_master}, open(f"{OUT}/calibration.json", "w"), indent=1)
    if not ok:
        sys.exit("calibration FAILED: no single offset explains >= 90 % of the decisive points")
    print("DELTA =", mode)


# ------------------------------------------------------------------------------------------------ split + clips
def test_long_clips():
    """The 6 test + 2 long focal-character clips (bench_paper entries with an NNmin/ prefix)."""
    return [c for c in clips_of("bench_paper") if re.match(r"\d\dmin/", c)]


def test_long_ranges():
    out = []
    for c in test_long_clips():
        j = json.load(open(f"{CLIPS}/{c}/{c.split('/')[1]}.json"))
        out += [(s["annot_frame_start"], s["annot_frame_end"]) for s in j["segments"]]
    return out


def plan(shots):
    ev = test_long_ranges()
    hit = lambda a, b: any(a <= e1 and s0 <= b for s0, e1 in ev)
    bench_shots = [(a, b) for a, b in shots if a < BENCH_END]
    late = [(a, b) for a, b in shots if a >= BENCH_END]
    bad = {i for i, (a, b) in enumerate(late) if hit(a, b)}
    bad |= {i + d for i in list(bad) for d in (-1, 1)}                      # neighbouring shots too (margin)
    runs, cur = [], []
    for i, s in enumerate(late):
        if i in bad:
            if cur:
                runs.append(cur); cur = []
            continue
        cur.append(s)
    if cur:
        runs.append(cur)
    clips = []
    b0, b1 = bench_shots[0][0], bench_shots[-1][1]
    # two ~20-min halves split at the shot boundary closest to the middle
    mid = min((a for a, _ in bench_shots[1:]), key=lambda a: abs(a - (b0 + b1) / 2))
    clips.append(dict(name="bench20_00", side="bench", start=b0, end=mid - 1)); clips.append(dict(name="bench20_01", side="bench", start=mid, end=b1))
    for L, tag in ((TEN, "10"), (TEN // 2, "05"), (2 * ONE, "02"), (ONE, "01")):      # 10-, 5-, 2-, 1-min windows tiled over the same footage
        for k, s in enumerate(range(b0, b1 + 1, L)):
            if min(b1, s + L - 1) - s >= L // 2:
                clips.append(dict(name=f"bench{tag}_{k:02d}", side="bench", start=s, end=min(b1, s + L - 1)))
    k = 0
    for run in runs:                                                        # <= 10-min training clips at shot boundaries
        cur_s, cur_e = run[0][0], run[0][1]
        for a, b in run[1:]:
            if b - cur_s + 1 > TEN:
                if cur_e - cur_s + 1 >= ONE // 2:
                    clips.append(dict(name=f"train10_{k:02d}", side="train", start=cur_s, end=cur_e)); k += 1
                cur_s = a
            cur_e = b
        if cur_e - cur_s + 1 >= ONE // 2:
            clips.append(dict(name=f"train10_{k:02d}", side="train", start=cur_s, end=cur_e)); k += 1
    for c in clips:                                                         # hard guarantee: no training frame in test / long
        if c["side"] == "train":
            assert not hit(c["start"], c["end"]), c
    return clips


def build():
    import cv2
    cal = json.load(open(f"{OUT}/calibration.json")); assert cal.get("ok"), "run calibrate first"
    delta = int(cal["delta"]); faces, track_char, cast, shots, groups = load_annotations()
    clips = plan(shots); os.makedirs(CLIPDIR, exist_ok=True)
    for c in clips:                                    # annotation frames before the master's first frame (af + delta < 0) do not exist
        c["start"] = max(c["start"], -delta)
        os.makedirs(f"{CLIPDIR}/{c['name']}", exist_ok=True)
    writers = {}; first = min(c["start"] for c in clips); last = max(c["end"] for c in clips)
    m = cv2.VideoCapture(MASTER); m.set(cv2.CAP_PROP_POS_FRAMES, first + delta)
    # one sequential pass over the master writes every clip (sequential decode = exact frame indices)
    pos = first + delta; mf = int(m.get(cv2.CAP_PROP_POS_FRAMES))
    if mf != pos:                                                            # seek imprecision -> decode from the start
        m = cv2.VideoCapture(MASTER); pos = 0
    by_start = defaultdict(list)
    for c in clips:
        by_start[c["start"] + delta].append(c)
    gts = {c["name"]: {} for c in clips}
    while pos <= last + delta:
        ok, img = m.read()
        if not ok:
            break
        for c in by_start.get(pos, []):
            d = f"{CLIPDIR}/{c['name']}"; os.makedirs(d, exist_ok=True); mp4 = f"{d}/{c['name']}.mp4"
            have = int(cv2.VideoCapture(mp4).get(cv2.CAP_PROP_FRAME_COUNT)) if os.path.exists(mp4) else -1
            writers[c["name"]] = (None if have == c["end"] - c["start"] + 1 else cv2.VideoWriter(mp4 + ".tmp.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (996, 560)), c)
        af = pos - delta
        for name, (w, c) in list(writers.items()):
            i = af - c["start"]
            if w is not None:
                w.write(img)
            gts[name][f"{i + 1:06d}.jpg"] = gt_frame(faces.get(af, []), track_char, groups)
            gts[name][f"{i + 1:06d}.jpg"]["extra_data"]["source_annot_frame"] = int(af)
            if af == c["end"]:
                if w is not None:
                    w.release(); os.replace(f"{CLIPDIR}/{name}/{name}.mp4.tmp.mp4", f"{CLIPDIR}/{name}/{name}.mp4")
                del writers[name]
        pos += 1
    for name, (w, _) in writers.items():
        if w is not None:
            w.release(); os.replace(f"{CLIPDIR}/{name}/{name}.mp4.tmp.mp4", f"{CLIPDIR}/{name}/{name}.mp4")
    man = []
    for c in clips:
        d = f"{CLIPDIR}/{c['name']}"; g = gts[c["name"]]
        pickle.dump(g, open(f"{d}/{c['name']}.pkl", "wb"), protocol=4)
        segs = [dict(shot_idx=i, annot_frame_start=max(a, c["start"]), annot_frame_end=min(b, c["end"])) for i, (a, b) in enumerate(shots) if a <= c["end"] and b >= c["start"]]
        meta = dict(c, frames=len(g), boxes=int(sum(len(v["gt_bbox"]) for v in g.values())), ids=sorted({i for v in g.values() for i in v["extra_data"]["gt_track_id"]}),
                    ignore_boxes=int(sum(len(v["extra_data"]["ignore_regions"]) for v in g.values())), segments=segs, delta=delta, fps=FPS)
        json.dump(meta, open(f"{d}/{c['name']}.json", "w"), indent=1); man.append({k: v for k, v in meta.items() if k != "segments"})
        print(f"{c['side']:5s} {c['name']:12s} annot [{c['start']},{c['end']}] {meta['frames']:6d} frames ({meta['frames'] / FPS / 60:.1f} min) {meta['boxes']:6d} boxes "
              f"{len(meta['ids']):3d} ids {meta['ignore_boxes']:4d} ignored", flush=True)
    json.dump(man, open(f"{OUT}/manifest.json", "w"), indent=1)
    import shutil
    for dname in os.listdir(CLIPDIR):
        if dname not in {c["name"] for c in man}:
            shutil.rmtree(f"{CLIPDIR}/{dname}", ignore_errors=True); print("removed obsolete clip", dname)
    tr = [c for c in man if c["side"] == "train"]; be = [c for c in man if c["name"].startswith("bench20_")]
    print(f"training side: {len(tr)} clips, {sum(c['frames'] for c in tr)} frames, {sum(c['boxes'] for c in tr)} boxes; benchmark region: {sum(c['frames'] for c in be)} frames in 2 x 20 min")


# ------------------------------------------------------------------------------------------------ spot checks
def check():
    import cv2
    from eval import metrics as et
    man = json.load(open(f"{OUT}/manifest.json")); viz = work_dir("prepare_qa", "hannah_full"); os.makedirs(viz, exist_ok=True)
    # (1) equality with the old clips on shared annotation frames (frames by correlation, GT exactly)
    by_af = {}
    for c in man:
        if c["name"].startswith("bench20_") or c["side"] == "train":
            by_af[c["name"]] = c
    probs = []
    for old in ("01min/C035_HOLLY_s01", "02min/C012_DAVID_s01", "01min/C135_MICKEY_s28", "01min/C135_MICKEY_s13"):
        if not os.path.isfile(f"{CLIPS}/{old}/{old.split('/')[1]}.json"):
            continue
        j = json.load(open(f"{CLIPS}/{old}/{old.split('/')[1]}.json")); og = et._load_gt(f"{DEDUP}/{old}/{old.split('/')[1]}.pkl")
        cap_o = cv2.VideoCapture(f"{CLIPS}/{old}/{old.split('/')[1]}.mp4")
        s = j["segments"][0]
        for cf in np.linspace(s["clip_frame_start"], s["clip_frame_end"], 4).astype(int):
            af = s["annot_frame_start"] + cf - s["clip_frame_start"]
            host = next((c for c in man if c["start"] <= af <= c["end"] and (c["name"].startswith("bench20_") or c["side"] == "train")), None)
            if host is None:
                probs.append(f"{old} af {af}: in no new clip (expected only for test clips placed in excluded training shots)"); continue
            i = af - host["start"]
            cap_n = cv2.VideoCapture(f"{CLIPDIR}/{host['name']}/{host['name']}.mp4"); cap_n.set(cv2.CAP_PROP_POS_FRAMES, i); ok1, a = cap_n.read()
            cap_o.set(cv2.CAP_PROP_POS_FRAMES, int(cf)); ok2, b = cap_o.read()
            ng = et._load_gt(f"{CLIPDIR}/{host['name']}/{host['name']}.pkl").get(f"{i + 1:06d}.jpg", (np.zeros((0, 4)), []))
            o = og.get(f"{cf + 1:06d}.jpg", (np.zeros((0, 4)), []))
            same_gt = sorted(map(int, ng[1])) == sorted(int(x) for x in o[1] if True)
            v = _ncc(_gray(a), _gray(b)) if ok1 and ok2 else -1
            print(f"  {old} af {af} -> {host['name']} frame {i + 1}: ncc {v:.4f}  GT ids new {sorted(map(int, ng[1]))} old {sorted(map(int, o[1]))} {'OK' if same_gt and v > 0.98 else 'MISMATCH'}")
            if not (same_gt and v > 0.98):
                probs.append(f"{old} af {af}: ncc {v:.3f} gt {sorted(map(int, ng[1]))} vs {sorted(map(int, o[1]))}")
    # (2) overlays: 4 frames of every training clip and of the 20-min benchmark halves
    pal = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230)]
    for c in [c for c in man if c["side"] == "train"] + [c for c in man if c["name"].startswith(("bench20_", "bench05_00", "bench02_00"))]:
        g = et._load_gt(f"{CLIPDIR}/{c['name']}/{c['name']}.pkl"); keys = sorted(k for k, v in g.items() if len(v[1]))
        cap = cv2.VideoCapture(f"{CLIPDIR}/{c['name']}/{c['name']}.mp4"); tiles = []
        for k in [keys[int(t)] for t in np.linspace(0, len(keys) - 1, 4)]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(k[:-4]) - 1); ok, img = cap.read()
            for bb, i in zip(*g[k]):
                x, y, w, h = [int(v) for v in bb]; col = pal[int(i) % len(pal)]
                cv2.rectangle(img, (x, y), (x + w, y + h), col, 2); cv2.putText(img, str(i), (x, max(14, y - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            cv2.putText(img, f"{c['name']} {k}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            tiles.append(cv2.resize(img, (498, 280)))
        cv2.imwrite(f"{viz}/{c['name']}.png", np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:4], 1)], 0))
    print(f"overlays in {viz}; problems: {len(probs)}")
    for p in probs:
        print("  ", p)


# ------------------------------------------------------------------------------------------------ cut-frame fix
def fix_cut_frames():
    """At 43 of 244 annotated shot boundaries the master video changes shot one frame BEFORE the annotated boundary (200 are
    exact), so the last annotated frame of the old shot shows the new shot.  Those frames' boxes become
    ignore regions (no wrong identity on a frame that shows somebody else).  Rewrites the clip pkls in place; idempotent."""
    import cv2
    cal = json.load(open(f"{OUT}/calibration.json")); delta = int(cal["delta"]); faces, track_char, cast, shots, groups = load_annotations()
    m = cv2.VideoCapture(MASTER); bad = []
    for a, b in shots[1:]:
        k = a + delta; m.set(cv2.CAP_PROP_POS_FRAMES, k - 4); F = []
        for _ in range(8):
            ok, im = m.read()
            if not ok:
                break
            F.append(_gray(im))
        if len(F) < 8:
            continue
        d = [np.abs(F[i] - F[i - 1]).mean() for i in range(1, 8)]; j = int(np.argmax(d))
        if d[j] >= 3 * np.median(d) + 1 and (k - 4 + j + 1) - k == -1:
            bad.append(a - 1)
    bad = set(bad); n = 0
    for pk in glob.glob(f"{CLIPDIR}/*/*.pkl"):
        g = pickle.load(open(pk, "rb")); ch = 0
        for v in g.values():
            if v["extra_data"].get("source_annot_frame") in bad and len(v["gt_bbox"]):
                v["extra_data"]["ignore_regions"] = v["extra_data"].get("ignore_regions", []) + v["gt_bbox"].tolist()
                v["gt_bbox"] = np.zeros((0, 4), np.float32); v["extra_data"]["gt_track_id"] = []; v["extra_data"]["orig_track_id"] = []; ch += 1
        if ch:
            pickle.dump(g, open(pk, "wb"), protocol=4); n += ch
    json.dump(sorted(int(x) for x in bad), open(f"{OUT}/cut_frames_ignored.json", "w"))
    print(f"[fix_cut_frames] {len(bad)} annotation frames show the next shot; {n} clip frames turned into ignore regions")



# ------------------------------------------------------------------------------------------------ master video
def master():
    """DVD title -> 23.976 fps 996x560 master (the conversion that reproduces the focal-character clips; see the module doc)."""
    os.makedirs(OUT, exist_ok=True)
    if os.path.isfile(MASTER):
        print("exists:", MASTER); return
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", MOVIE, "-vf", "fps=24000/1001,scale=996:560", "-an",
                    "-c:v", "libx264", "-crf", "16", "-preset", "slow", MASTER], check=True)
    print("wrote", MASTER)


# ------------------------------------------------------------------------------------------------ focal-character clip GT copies
HANNAH_GROUP_NAMES = ("SPECTATOR", "CROWD")


def dedup():
    """GT copies of the focal-character clips under hannah/gt_dedup (the evaluation reads these when present):
    (1) one box per (frame, character id) -- the larger one; a character can carry two face tracks in one frame, an unavoidable
        miss for every tracker and a TrackEval abort;
    (2) group annotations (cast names SPECTATOR*, CROWD*: one box around a whole crowd) are not people and move to
        extra_data['ignore_regions'].  The original annotation pkls are not modified."""
    groups = {int(p[0]) for p in (l.rstrip("\n").split("\t") for l in open(f"{ANN}/hannah_cast.txt") if l.strip() and not l.startswith("#"))
              if p[1].startswith(HANNAH_GROUP_NAMES)}
    total = n_grp = 0; touched = []
    for f in sorted(glob.glob(f"{CLIPS}/*/*/*.pkl")):
        clip = os.path.relpath(os.path.dirname(f), CLIPS); g = joblib.load(f); n_dup = 0
        for v in g.values():
            ids = list(v["extra_data"]["gt_track_id"]); bbs = np.asarray(v["gt_bbox"], np.float32).reshape(-1, 4)
            if len(ids) != len(set(ids)):
                best = {}
                for i, tid in enumerate(ids):
                    if tid not in best or bbs[i, 2] * bbs[i, 3] > bbs[best[tid], 2] * bbs[best[tid], 3]:
                        best[tid] = i
                keep = sorted(best.values()); n_dup += len(ids) - len(keep)
                v["gt_bbox"] = bbs[keep]
                for k, val in list(v["extra_data"].items()):
                    if isinstance(val, list) and len(val) == len(ids):
                        v["extra_data"][k] = [val[i] for i in keep]
                ids = list(v["extra_data"]["gt_track_id"]); bbs = np.asarray(v["gt_bbox"], np.float32).reshape(-1, 4)
            keep = [j for j, i in enumerate(ids) if int(i) not in groups]
            if len(keep) != len(ids):
                ign = [bbs[j].tolist() for j in range(len(ids)) if j not in keep]
                v["gt_bbox"] = bbs[keep]; v["extra_data"]["gt_track_id"] = [ids[j] for j in keep]
                v["extra_data"]["ignore_regions"] = v["extra_data"].get("ignore_regions", []) + ign; n_grp += len(ign)
        os.makedirs(f"{DEDUP}/{clip}", exist_ok=True); pickle.dump(g, open(f"{DEDUP}/{clip}/{os.path.basename(f)}", "wb"), protocol=4)
        if n_dup:
            touched.append((clip, n_dup)); total += n_dup
    print(f"{total} duplicate rows removed in {len(touched)} clips {touched}; {n_grp} group boxes moved to ignore regions -> {DEDUP}")

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd in ("-h", "--help"):
        print(__doc__); sys.exit(0)
    {"dedup": dedup, "master": master, "calibrate": calibrate, "build": build, "check": check, "fix_cut_frames": fix_cut_frames}[cmd]()
