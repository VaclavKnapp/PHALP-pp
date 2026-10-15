#!/usr/bin/env python
"""The Big Bang Theory (season 1) clips with the VPCD body-track identity labels.

    python -m eval.prepare.tbbt scene_cuts      # cut list per title from the per-shot scene files
    python -m eval.prepare.tbbt sample          # face detections on every 24th frame of each title (alignment evidence)
    python -m eval.prepare.tbbt fit             # VPCD frame -> title frame map (f = a f' + b) per episode
    python -m eval.prepare.tbbt clips           # 3-minute clips <ep>_m<min> (2 per episode) + GT
    python -m eval.prepare.tbbt lagfix          # re-time the 3-minute clips' labels to the shot cuts
    python -m eval.prepare.tbbt full            # full-episode clips <ep>_full + GT (piecewise-local alignment)
    python -m eval.prepare.tbbt windows         # 2- and 5-minute windows tiled over the benchmark episodes (s01e04, s01e06)
    python -m eval.prepare.tbbt dark            # labels on near-black frames -> ignore regions
    python -m eval.prepare.tbbt all             # every step above, in order
    python -m eval.prepare.tbbt check <clip>    # overlay PNGs for visual verification

Inputs under $PHALPPP_DATA/tbbt: ``raw/S01/*DISC 1_t0[0-8].mkv`` (the season-1 Blu-ray titles, 1920x1080 @ 23.976),
``scenes/S001E00k_SCENE_*.mp4`` (the same titles cut into one file per shot; only used for the cut lists) and
``VPCD_Release1/TBBT.pk`` (VPCD, Brown et al., "Face, Body, Voice: Video Person-Clustering with Multiple Modalities", ICCV-W 2021:
face / body tracks with character names on the authors' 1024x576 PAL edition).  Outputs: ``tbbt/align/`` and
``tbbt/clips/<clip>/<clip>.{mp4,pkl}`` (1138x640 @ 23.976, frames %06d.jpg from 1) + ``tbbt/clips/manifest.json``.

Alignment: VPCD s01e0k (broadcast order) maps to the disc titles as s01e01 = t08, e02 = t07, e03 = t06, e04 = t05, e06 = t03 (e05 has
no title here).  Our frame f = a * f' + b; `fit` searches a in {23.976/25, 1, 25/23.976} x b on the shot cuts, verified with face
boxes.  The editions drift by up to ~30 frames over an episode, so every clip / 3-minute window gets its own local offset from the
cuts inside it, and the labels are re-timed when they switch identities 1-3 frames off our cuts (`lagfix`, `full`).
"""
import argparse, glob, json, os, pickle, sys, time
import numpy as np

from eval import metrics as _shim  # noqa: F401  (numpy._core pickle shim)
from eval.datasets import D

TITLES = sorted(glob.glob(D("tbbt", "raw", "S01", "*DISC 1_t0[0-8].mkv")))
SCENES = D("tbbt", "scenes")
VPCD = D("tbbt", "VPCD_Release1", "TBBT.pk")
ALIGN = D("tbbt", "align"); OUT = D("tbbt", "clips"); STRIDE = 24
THEIR_W, OUR_W, OUR_H, FPS = 1024.0, 1138, 640, 23.976   # VPCD face/body coordinates max out at ~1021 x 521 -> 1024x576 edition


def scene_cuts():
    """Cut list per title key (S001E00k): the first frame of every scene file after the first, i.e. the cumulative frame counts of
    the title's per-shot scene files in order (the scene files are consecutive cuts of the title)."""
    import cv2
    os.makedirs(ALIGN, exist_ok=True); out = {}
    for key in sorted({os.path.basename(p).split("_SCENE_")[0] for p in glob.glob(f"{SCENES}/S001E*_SCENE_*.mp4")}):
        files = sorted(glob.glob(f"{SCENES}/{key}_SCENE_*.mp4")); t = 0; cuts = []
        for f in files:
            if t > 0:
                cuts.append(t)
            t += int(cv2.VideoCapture(f).get(cv2.CAP_PROP_FRAME_COUNT))
        out[key] = cuts; print(f"{key}: {len(files)} scene files, {t} frames, {len(cuts)} cuts", flush=True)
    json.dump(out, open(f"{ALIGN}/scene_cuts.json", "w"))


def sample():
    import cv2
    from insightface.app import FaceAnalysis
    from phalppp.paths import INSIGHTFACE_ROOT
    app = FaceAnalysis(name="antelopev2", root=INSIGHTFACE_ROOT, allowed_modules=["detection"], providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    os.makedirs(ALIGN, exist_ok=True)
    for path in TITLES:
        tag = os.path.basename(path).split("_")[-1].replace(".mkv", ""); out = f"{ALIGN}/{tag}_faces.npz"
        if os.path.exists(out):
            print("skip", tag); continue
        cap = cv2.VideoCapture(path); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); t0 = time.time(); rows = []
        for f in range(0, n, STRIDE):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
            if not ok:
                break
            small = cv2.resize(img, (960, 540))                   # detector works at half res; boxes scaled back to 1920x1080
            for face in app.get(small):
                x1, y1, x2, y2 = (face.bbox * 2.0).tolist(); rows.append([f, x1, y1, x2, y2, float(face.det_score)])
        np.savez_compressed(out, faces=np.asarray(rows, np.float32), n_frames=n, stride=STRIDE)
        print(f"{tag}: {n} frames, {len(rows)} faces in {time.time()-t0:.0f}s", flush=True)


TITLE_EP = {"t08": "s01e01", "t07": "s01e02", "t06": "s01e03", "t05": "s01e04", "t00": "s01e05", "t03": "s01e06"}   # broadcast order != disc order (all-pairs cut test)
SCENE_EP = {"s01e01": "S001E006", "s01e02": "S001E005", "s01e03": "S001E004", "s01e04": "S001E003", "s01e05": "T00", "s01e06": "S001E002"}


def fit():
    """Cut-based alignment: our shot cuts (scene-file boundaries of the matching title) vs VPCD track start/end frames,
    search a in {23.976/25, 1, 25/23.976} x offset b (vectorised), then verify with face-box IoU at the winner."""
    d = pickle.load(open(VPCD, "rb")); scale = 1920.0 / THEIR_W
    cuts_all = json.load(open(f"{ALIGN}/scene_cuts.json")); report = {}
    for tag, ep in TITLE_EP.items():
        e = d[ep]; starts = []; ends = []; per_frame = {}
        for tr in e["face"].values():
            arr = np.asarray(tr); starts.append(int(arr[0, 0])); ends.append(int(arr[-1, 0]) + 1)
            for row in arr:
                per_frame.setdefault(int(row[0]), []).append(row[1:5] * scale)
        ev = np.array(sorted(set(starts) | set(ends)), np.float64)           # shot-boundary candidates in their frames
        if SCENE_EP[ep] not in cuts_all:
            print(f"{tag} = {ep}: no cut list for {SCENE_EP[ep]} yet, skipped"); continue
        ours = np.array(cuts_all[SCENE_EP[ep]], np.float64)                    # our cut frames (cumulative scene lengths)
        best = None
        for a in (23.976 / 25.0, 1.0, 25.0 / 23.976):
            bs = np.arange(-40000, 40001, 1.0)
            fq = (ours[:, None] - bs[None, :]) / a                              # mapped cut positions in their frames
            idx = np.searchsorted(ev, fq); lo = ev[np.clip(idx - 1, 0, len(ev) - 1)]; hi = ev[np.clip(idx, 0, len(ev) - 1)]
            dist = np.minimum(np.abs(fq - lo), np.abs(hi - fq)); hits = (dist <= 2.0).sum(0)
            k = int(np.argmax(hits)); cand = (int(hits[k]) / len(ours), a, float(bs[k]), int(hits[k]))
            if best is None or cand > best:
                best = cand
        frac, a, b, nh = best
        # verification with detected faces (IoU >= 0.3: VPCD boxes are head boxes, ours are tight face boxes)
        z = np.load(f"{ALIGN}/{tag}_faces.npz"); F = z["faces"]; F = F[F[:, 5] >= 0.6]; n_ours = len(F); m = 0
        pf = {f: np.asarray(v, np.float32) for f, v in per_frame.items()}
        for f in np.unique(F[:, 0]).astype(int):
            fq = int(round((f - b) / a)); th = pf.get(fq, pf.get(fq + 1, pf.get(fq - 1)))
            if th is not None:
                ob = F[F[:, 0] == f, 1:5]
                ix1 = np.maximum(ob[:, None, 0], th[None, :, 0]); iy1 = np.maximum(ob[:, None, 1], th[None, :, 1]); ix2 = np.minimum(ob[:, None, 2], th[None, :, 2]); iy2 = np.minimum(ob[:, None, 3], th[None, :, 3])
                inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None); a1 = (ob[:, 2] - ob[:, 0]) * (ob[:, 3] - ob[:, 1]); a2 = (th[:, 2] - th[:, 0]) * (th[:, 3] - th[:, 1])
                iou = inter / np.maximum(1e-6, a1[:, None] + a2[None, :] - inter); m += int((iou.max(1) >= 0.3).sum())
        report[tag] = dict(episode=ep, a=a, b=b, cut_hits=nh, n_cuts=int(len(ours)), cut_frac=frac, match_frac=m / max(1, n_ours), n_faces=int(n_ours), n_frames=int(z["n_frames"]))
        print(f"{tag} = {ep}: a={a:.4f} b={b:+.0f}  cuts matched {nh}/{len(ours)} ({100*frac:.0f} %)  faces IoU>=0.3: {100*m/max(1,n_ours):.1f} % of {n_ours}", flush=True)
    json.dump(report, open(f"{ALIGN}/fit.json", "w"), indent=1); print("wrote", f"{ALIGN}/fit.json")


def episode_gt(e, a, b):
    """-> {our_frame: [(name, x1,y1,x2,y2 in our 1138x640 pixels)]}, using body tracks (face-labelled) + back tracks"""
    s = (1920.0 / THEIR_W) * (OUR_W / 1920.0)
    per = {}
    for key_tracks, key_gt in (("body", "GT"), ("back", "back_GT")):
        for tid, arr in e[key_tracks].items():
            name = str(e[key_gt].get(tid, "")) if isinstance(e[key_gt], dict) else ""
            if not name:
                continue
            for row in np.asarray(arr, np.float64):
                f = int(round(a * row[0] + b))
                per.setdefault(f, []).append((name, row[1] * s, row[2] * s, row[3] * s, row[4] * s))
    # VPCD can hold two body tracks of one character in the same frame (a frontal and a back-view track overlapping in time):
    # keep one box per (frame, character) -- the larger one -- so trackers are not charged an unavoidable miss
    for f, rows in per.items():
        best = {}
        for r in rows:
            area = (r[3] - r[1]) * (r[4] - r[2])
            if r[0] not in best or area > best[r[0]][0]:
                best[r[0]] = (area, r)
        per[f] = [v[1] for v in best.values()]
    return per


def strong_boundaries(tracks):
    st = [int(np.asarray(t)[0, 0]) for t in tracks.values()]; en = [int(np.asarray(t)[-1, 0]) + 1 for t in tracks.values()]
    allb = np.sort(np.array(st + en)); return np.array(sorted({int(b) for b in allb if (np.abs(allb - b) <= 1).sum() >= 2}), np.float64)


def local_offset(our_cuts, their_ev, lo, hi, b0, span=150):
    """offset b (our frame = their frame + b) that best matches our cuts inside [lo, hi] to their track boundaries; the two
    editions drift by a few frames over an episode, so each clip gets its own b (falls back to the global fit b0)."""
    ch = our_cuts[(our_cuts >= lo) & (our_cuts < hi)]
    if len(ch) < 8:
        return b0
    best = (0, b0)
    for b in range(int(b0) - span, int(b0) + span + 1):
        idx = np.searchsorted(their_ev, ch - b); l = their_ev[np.clip(idx - 1, 0, len(their_ev) - 1)]; h = their_ev[np.clip(idx, 0, len(their_ev) - 1)]
        n = int((np.minimum(np.abs(ch - b - l), np.abs(h - ch + b)) <= 2).sum())
        if n > best[0]:
            best = (n, b)
    return float(best[1])


def clips(args):
    """3-minute clips (args.per_episode per episode, evenly spaced over the labelled span) with a clip-local offset."""
    import cv2
    fit = json.load(open(f"{ALIGN}/fit.json")); d = pickle.load(open(VPCD, "rb")); os.makedirs(OUT, exist_ok=True)
    cuts_all = json.load(open(f"{ALIGN}/scene_cuts.json"))
    titles = {os.path.basename(p).split("_")[-1].replace(".mkv", ""): p for p in TITLES}
    names = sorted({str(n) for ep in d.values() for gt in (ep["GT"], ep["back_GT"]) for n in gt.values()}); name_id = {n: i + 1 for i, n in enumerate(names)}
    manifest = {}
    for tag, r in sorted(fit.items(), key=lambda kv: kv[1]["episode"]):
        if r["match_frac"] < args.min_match:
            print(f"{tag}: match {r['match_frac']:.2f} < {args.min_match}, skipped"); continue
        ep, a, b = r["episode"], r["a"], r["b"]
        our_cuts = np.array(cuts_all.get(SCENE_EP.get(ep, ""), []), np.float64); their_ev = strong_boundaries(d[ep]["face"])
        per0 = episode_gt(d[ep], a, b); frames = sorted(per0); first, last = frames[0], frames[-1]; L = int(round(args.minutes * 60 * FPS))
        # evenly spaced clip starts inside the labelled span
        starts = [int(first + k * (last - first - L) / max(1, args.per_episode - 1)) for k in range(args.per_episode)] if args.per_episode > 1 else [first]
        cap = cv2.VideoCapture(titles[tag])
        for st in starts:
            clip = f"{ep}_m{int(st / FPS / 60):02d}"; cdir = f"{OUT}/{clip}"; os.makedirs(cdir, exist_ok=True)
            b_loc = local_offset(our_cuts, their_ev, st, st + L, b) if len(our_cuts) else b
            per = episode_gt(d[ep], a, b_loc)                       # GT remapped with the clip-local offset
            mp4 = f"{cdir}/{clip}.mp4"; gt = {}
            if not os.path.exists(mp4):
                w = cv2.VideoWriter(mp4, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (OUR_W, OUR_H)); cap.set(cv2.CAP_PROP_POS_FRAMES, st)
                for i in range(L):
                    ok, img = cap.read()
                    if not ok:
                        break
                    w.write(cv2.resize(img, (OUR_W, OUR_H)))
                w.release()
            for i in range(L):
                rows = per.get(st + i, [])
                gt[f"{i+1:06d}.jpg"] = {"gt_bbox": np.asarray([[x1, y1, x2 - x1, y2 - y1] for _, x1, y1, x2, y2 in rows], np.float32).reshape(-1, 4),
                                        "extra_data": {"gt_track_id": [name_id[n] for n, *_ in rows], "gt_class": []}}
            pickle.dump(gt, open(f"{cdir}/{clip}.pkl", "wb"), protocol=4)
            ids = {i for v in gt.values() for i in v["extra_data"]["gt_track_id"]}; nb = sum(len(v["gt_bbox"]) for v in gt.values())
            manifest[clip] = dict(title=tag, episode=ep, start_frame=st, frames=L, a=a, b_global=b, b_local=b_loc, ids=sorted(ids), boxes=nb)
            print(f"{clip}: title {tag} start {st} ({st/FPS/60:.1f} min)  b_local {b_loc:+.0f} (global {b:+.0f})  {nb} GT boxes, {len(ids)} ids", flush=True)
    json.dump(dict(name_id=name_id, clips=manifest), open(f"{OUT}/manifest.json", "w"), indent=1); print("wrote manifest")


def check(args):
    import cv2
    clip = args.clip; cdir = f"{OUT}/{clip}"; gt = pickle.load(open(f"{cdir}/{clip}.pkl", "rb")); man = json.load(open(f"{OUT}/manifest.json"))
    id_name = {v: k for k, v in man["name_id"].items()}; cap = cv2.VideoCapture(f"{cdir}/{clip}.mp4"); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for i in np.linspace(50, n - 50, 4).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i - 1); ok, img = cap.read(); g = gt[f"{i:06d}.jpg"]
        for bb, tid in zip(g["gt_bbox"], g["extra_data"]["gt_track_id"]):
            x, y, w, h = [int(v) for v in bb]; cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2); cv2.putText(img, id_name[tid], (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imwrite(f"{cdir}/check_{i:06d}.png", img); print("wrote", f"{cdir}/check_{i:06d}.png")


def tbbt_lag(per, cuts, lo, hi):
    """Signed frame lag of the VPCD labels against our shot cuts inside [lo, hi): for every cut c where the labelled identities
    change, the first frame near c whose identities already belong to the next shot.  On 255 of 258 checked cuts the labels switched
    1-3 frames EARLY (mostly -2: the cut matching of local_offset tolerates +-2 frames), so the frames just before a cut carried the
    next shot's people.  Returns the most common lag (0 if no evidence)."""
    from collections import Counter
    ids = lambda t: {r[0] for r in per.get(t, [])}
    lags = Counter()
    for c in (int(x) for x in cuts if lo <= x < hi):
        before, after = ids(c - 6) | ids(c - 5), ids(c + 1) | ids(c + 2)
        if not before or not after or before == after:
            continue
        for t in range(c - 5, c + 6):
            s_ = ids(t)
            if s_ and len(s_ & after) > len(s_ & before) and not (s_ & before - after):
                lags[t - c] += 1; break
    return lags.most_common(1)[0][0] if lags else 0


def full(args, window_min=3.0):
    """One full-episode clip <ep>_full per labelled episode, GT from a per-3-minute-window local offset (+ lag correction)."""
    import cv2
    fit = json.load(open(f"{ALIGN}/fit.json")); d = pickle.load(open(VPCD, "rb"))
    cuts_all = json.load(open(f"{ALIGN}/scene_cuts.json"))
    titles = {os.path.basename(p).split("_")[-1].replace(".mkv", ""): p for p in TITLES}
    man_path = f"{OUT}/manifest.json"; man = json.load(open(man_path))
    name_id = man["name_id"]                                    # the character -> id map of the 3-minute clips (ids shared by all clips)
    names = sorted({str(n) for ep in d.values() for gt in (ep["GT"], ep["back_GT"]) for n in gt.values()})
    for n in names:                                              # characters that appear only in new frames get new ids
        if n not in name_id:
            name_id[n] = max(name_id.values()) + 1
    L = int(round(window_min * 60 * FPS))
    for tag, r in sorted(fit.items(), key=lambda kv: kv[1]["episode"]):
        if r["match_frac"] < 0.5 or tag not in titles:
            continue
        ep, a, b = r["episode"], r["a"], r["b"]; clip = f"{ep}_full"; cdir = f"{OUT}/{clip}"; os.makedirs(cdir, exist_ok=True)
        our_cuts = np.array(cuts_all.get(SCENE_EP.get(ep, ""), []), np.float64); their_ev = strong_boundaries(d[ep]["face"])
        per0 = episode_gt(d[ep], a, b); fr = sorted(per0); first, last = fr[0], fr[-1]
        # piecewise alignment: every 3-minute window gets its own local offset; GT of each frame comes from its window's offset
        gt_abs = {}; offsets = []
        for w0 in range(first, last + 1, L):
            b_loc = local_offset(our_cuts, their_ev, w0, w0 + L, b) if len(our_cuts) else b
            per = episode_gt(d[ep], a, b_loc)
            lag = tbbt_lag(per, our_cuts, w0, w0 + L)
            if lag:                                              # labels switch `lag` frames off our cuts -> shift them by -lag
                b_loc = b_loc - lag; per = episode_gt(d[ep], a, b_loc)
            offsets.append((w0, b_loc))
            for f in range(w0, min(w0 + L, last + 1)):
                if f in per:
                    gt_abs[f] = per[f]
        mp4 = f"{cdir}/{clip}.mp4"; n_frames = last - first + 1
        if not os.path.exists(mp4):
            cap = cv2.VideoCapture(titles[tag]); cap.set(cv2.CAP_PROP_POS_FRAMES, first)
            w = cv2.VideoWriter(mp4, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (OUR_W, OUR_H))
            for i in range(n_frames):
                ok, img = cap.read()
                if not ok:
                    n_frames = i; break
                w.write(cv2.resize(img, (OUR_W, OUR_H)))
            w.release()
        gt = {}
        for i in range(n_frames):
            rows = gt_abs.get(first + i, [])
            gt[f"{i+1:06d}.jpg"] = {"gt_bbox": np.asarray([[x1, y1, x2 - x1, y2 - y1] for _, x1, y1, x2, y2 in rows], np.float32).reshape(-1, 4),
                                    "extra_data": {"gt_track_id": [name_id[n] for n, *_ in rows], "gt_class": []}}
        pickle.dump(gt, open(f"{cdir}/{clip}.pkl", "wb"), protocol=4)
        ids = {i for v in gt.values() for i in v["extra_data"]["gt_track_id"]}; nb = sum(len(v["gt_bbox"]) for v in gt.values())
        man["clips"][clip] = dict(title=tag, episode=ep, start_frame=first, frames=n_frames, a=a, b_global=b, window_offsets=offsets, ids=sorted(ids), boxes=nb)
        print(f"[full] {clip}: {n_frames} frames ({n_frames / FPS / 60:.1f} min), {nb} boxes, {len(ids)} ids, offsets {[int(o) for _, o in offsets]}", flush=True)
    man["name_id"] = name_id; json.dump(man, open(man_path, "w"), indent=1)


def lagfix(args):
    """Regenerate the GT of the 3-minute clips with the cut-lag correction (videos unchanged)."""
    d = pickle.load(open(VPCD, "rb")); man = json.load(open(f"{OUT}/manifest.json")); cuts_all = json.load(open(f"{ALIGN}/scene_cuts.json"))
    for clip, r in sorted(man["clips"].items()):
        if clip.endswith("_full"):
            continue
        ep, a, b0, st, L = r["episode"], r["a"], r["b_local"], r["start_frame"], r["frames"]
        our_cuts = np.array(cuts_all.get(SCENE_EP.get(ep, ""), []), np.float64)
        per = episode_gt(d[ep], a, b0); lag = tbbt_lag(per, our_cuts, st, st + L)
        if lag == 0 or "lagfix" in r:
            print(f"[lagfix] {clip}: no lag" if lag == 0 else f"[lagfix] {clip}: already re-timed"); continue
        b1 = b0 - lag; per = episode_gt(d[ep], a, b1)
        gt = {}
        for i in range(L):
            rows = per.get(st + i, [])
            gt[f"{i+1:06d}.jpg"] = {"gt_bbox": np.asarray([[x1, y1, x2 - x1, y2 - y1] for _, x1, y1, x2, y2 in rows], np.float32).reshape(-1, 4),
                                    "extra_data": {"gt_track_id": [man["name_id"][n] for n, *_ in rows], "gt_class": []}}
        pk = f"{OUT}/{clip}/{clip}.pkl"
        pickle.dump(gt, open(pk, "wb"), protocol=4)
        r["b_local_before_lagfix"] = b0; r["b_local"] = b1; r["lagfix"] = int(lag)
        print(f"[lagfix] {clip}: labels were {lag:+d} frames off the cuts -> b_local {b0:+.0f} -> {b1:+.0f}", flush=True)
    json.dump(man, open(f"{OUT}/manifest.json", "w"), indent=1)


TBBT_WINDOW_EPISODES = ("s01e04", "s01e06")          # benchmark episodes


def windows(args):
    """2-min and 5-min windows tiled over the full benchmark episodes, cut from <ep>_full (video + GT, labels already re-timed):
    <ep>_w02_<k>, <ep>_w05_<k>."""
    import cv2
    for ep in TBBT_WINDOW_EPISODES:
        full = f"{ep}_full"; src = f"{OUT}/{full}/{full}.mp4"; gt = pickle.load(open(f"{OUT}/{full}/{full}.pkl", "rb")); n = len(gt)
        wins = [(f"{ep}_w{m:02d}_{k:02d}", s0, min(n, s0 + int(round(m * 60 * FPS)))) for m in (2, 5)
                for k, s0 in enumerate(range(0, n, int(round(m * 60 * FPS)))) if min(n, s0 + int(round(m * 60 * FPS))) - s0 >= int(m * 60 * FPS) // 2]
        todo = [w for w in wins if not os.path.exists(f"{OUT}/{w[0]}/{w[0]}.mp4")]
        cap = cv2.VideoCapture(src); writers = {}; i = 0
        while todo or writers:
            ok, img = cap.read()
            if not ok:
                break
            for w in [w for w in todo if w[1] == i]:
                os.makedirs(f"{OUT}/{w[0]}", exist_ok=True)
                writers[w[0]] = (cv2.VideoWriter(f"{OUT}/{w[0]}/{w[0]}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (OUR_W, OUR_H)), w); todo.remove(w)
            for name, (vw, w) in list(writers.items()):
                vw.write(img)
                if i == w[2] - 1:
                    vw.release(); del writers[name]
            i += 1
        for name, s0, e0 in wins:
            sub = {f"{j - s0 + 1:06d}.jpg": gt[f"{j + 1:06d}.jpg"] for j in range(s0, e0)}
            pickle.dump(sub, open(f"{OUT}/{name}/{name}.pkl", "wb"), protocol=4)
        print(f"[windows] {ep}: {sum(1 for w in wins if '_w02_' in w[0])} x 2 min, {sum(1 for w in wins if '_w05_' in w[0])} x 5 min", flush=True)


def dark(args, th=12.0):
    """VPCD keeps body boxes on fade-to-black frames (539 of 143,945 labelled frames): nobody can be detected there, so on frames
    with mean intensity < th the boxes become ignore regions.  All TBBT clips; idempotent."""
    import cv2
    n_tot = 0
    for d in sorted(glob.glob(f"{OUT}/s01e0*")):
        name = os.path.basename(d); pk = f"{d}/{name}.pkl"; mp4 = f"{d}/{name}.mp4"
        if not (os.path.isfile(pk) and os.path.isfile(mp4)):
            continue
        g = pickle.load(open(pk, "rb")); cap = cv2.VideoCapture(mp4); i = 0; n = 0
        while True:
            ok, im = cap.read()
            if not ok:
                break
            i += 1; v = g.get(f"{i:06d}.jpg")
            if v is not None and len(v["gt_bbox"]) and im.mean() < th:
                v["extra_data"]["ignore_regions"] = v["extra_data"].get("ignore_regions", []) + np.asarray(v["gt_bbox"]).tolist()
                v["gt_bbox"] = np.zeros((0, 4), np.float32); v["extra_data"]["gt_track_id"] = []; n += 1
        if n:
            pickle.dump(g, open(pk, "wb"), protocol=4)
        n_tot += n
    print(f"[dark] {n_tot} near-black labelled frames turned into ignore regions over all TBBT clips")


STEPS = ["scene_cuts", "sample", "fit", "clips", "lagfix", "full", "windows", "dark"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("cmd", choices=STEPS + ["all", "check"]); ap.add_argument("clip", nargs="?")
    ap.add_argument("--minutes", type=float, default=3.0); ap.add_argument("--per-episode", type=int, default=2); ap.add_argument("--min-match", type=float, default=0.5)
    a = ap.parse_args()
    fns = {"scene_cuts": lambda a: scene_cuts(), "sample": lambda a: sample(), "fit": lambda a: fit(), "clips": clips, "lagfix": lagfix,
           "full": full, "windows": windows, "dark": dark, "check": check}
    for s in (STEPS if a.cmd == "all" else [a.cmd]):
        print(f"===== {s}", flush=True); fns[s](a)


if __name__ == "__main__":
    main()
