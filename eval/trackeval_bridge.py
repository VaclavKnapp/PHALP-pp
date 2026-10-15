#!/usr/bin/env python
"""TrackEval bridge: HOTA / DetA / AssA / LocA / IDF1 / MOTA / IDSW for PHALP++ (and baseline) predictions with the official TrackEval code.

``eval.metrics`` scores IDF1 / MOTA / IDs through motmetrics (IoU or the Hannah ``iob_gt`` criterion, plus the strict GT-only mode).
HOTA (Luiten et al., IJCV 2021) is computed here with TrackEval (github.com/JonathonLuiten/TrackEval): the pkls are converted to
MOTChallenge txt files and scored with TrackEval's ``MotChallenge2DBox`` dataset and the HOTA / CLEAR / Identity metrics
(IoU >= 0.5 for CLEAR / Identity, HOTA averaged over alpha 0.05..0.95).

TrackEval is not on PyPI; install the commit used for the paper into the evaluation environment:
    pip install "git+https://github.com/JonathonLuiten/TrackEval.git@12c8791b303e0a0b50f753af204249e622d0281a"

Usage
-----
One clip::

    python -m eval.trackeval_bridge --pred <out>/results/demo_x.pkl --gt <gt.pkl> [--name seq] [--out DIR]

Every clip of a benchmark run (box-level GT only; Hannah clips are skipped because their GT is face / upper-body boxes)::

    python -m eval.trackeval_bridge --variant ours --split bench_paper [--clips ...] [--strict]

Test-server submission (no GT; DanceTrack Codabench / SportsMOT CodaLab expect a zip with a folder ``tracker``)::

    python -m eval.trackeval_bridge --variant ours --split dancetrack_test --export <dir>

Outputs: ``<run_dir>/trackeval[_strict].json`` per clip, the MOT txt files and TrackEval summaries under ``$PHALPPP_WORK/trackeval/``,
and with ``--variant`` a per-dataset COMBINED table (TrackEval pools the per-sequence counts, which is how DanceTrack / MOT /
SportsMOT report HOTA) printed and written to ``$PHALPPP_WORK/trackeval/<variant>_<split>[_strict].{json,md}``.

Formats
-------
* prediction pkl: ``{frame_path: {"tracked_ids": [int], "tracked_bbox": [[x,y,w,h]], ...}}``
* GT pkl: ``{frame_basename: {"gt_bbox": (N,4) xywh, "extra_data": {"gt_track_id": [int], "ignore_regions": [[x,y,w,h], ...] (optional)}}}``;
  ignore regions (PersonPath22 'crowd' boxes, PoseTrack21 ignore polygons, Titanic unidentified people) become class-8 'distractor' GT
  rows, so TrackEval's MOT17 preprocessing drops tracker boxes matched to them (IoU >= 0.5) and never counts them as people.
* MOTChallenge txt: ``frame,id,x,y,w,h,conf,class,vis`` (GT: conf=1 = 'consider', class=1 pedestrian, vis=1; tracker: ``conf,-1,-1,-1``)
* frames are matched by basename (both pkls), numbered 1..T in numeric order of the basename.

Frame-window policy (``--frames``; default per dataset in ``DATASET_FRAMES``):
* ``pred``  evaluate the frames the tracker processed; GT is cropped to that window.
* ``gt``    evaluate only frames that carry GT (AVA 1-fps keyframes, PoseTrack labelled frames); predictions elsewhere are dropped.
* ``all``   the full GT sequence; frames the tracker never reached count as misses.

Preprocessing: ``BENCHMARK='MOT17'`` with ``DO_PREPROC=True`` (distractor-class and 'consider'-flag handling as on motchallenge.net;
``MOT20`` for mot20 clips).  The GT pkls hold only class-1 'consider' rows, so this is a no-op apart from the ignore regions.

Strict mode (``--strict``): the GT-only protocol of ``eval.metrics`` (``--gt-only-strict``) applied before scoring; ids are NOT
remapped, so fragmentation still costs.

Agreement with ``eval.metrics`` (IoU 0.5): IDF1 agrees to the third digit; CLEAR counts can differ by one or two because TrackEval
keeps the previous frame's match while it stays above the threshold whereas motmetrics re-solves the assignment every frame.
"""
import argparse, json, os, re, shutil, sys
import numpy as np

from phalppp.paths import work_dir
from eval.datasets import clips_of, pred_name, resolve

RUNS = work_dir("runs")
OUT_ROOT = work_dir("trackeval")
DATASET_FRAMES = {"ava": "gt", "posetrack": "gt", "personpath": "gt"}   # sparse GT (1 fps keyframes / labelled frames / 5 fps) -> score only labelled frames, as the official protocols do
DATASET_BENCHMARK = {"mot20": "MOT20"}                       # everything else: MOT17 preprocessing (= DanceTrack / SportsMOT practice)
HANNAH_PREFIXES = ("01min", "02min", "03min", "05min", "10min")


# ----------------------------------------------------------------------------- loading
def _num(basename):
    m = re.findall(r"\d+", os.path.splitext(basename)[0])
    return int(m[-1]) if m else basename


IGNORE = {}   # frame basename -> (M,4) ignore regions of the GT loaded last (PersonPath22 'crowd' boxes); written as class-8 distractor rows


def load_gt(path):
    import joblib
    raw = joblib.load(path)
    out = {}; IGNORE.clear()
    for k, v in raw.items():
        ign = v.get("extra_data", {}).get("ignore_regions")
        if ign is not None and len(ign):
            IGNORE[os.path.basename(str(k))] = np.asarray(ign, np.float64).reshape(-1, 4)
        bb = np.asarray(v["gt_bbox"], np.float64).reshape(-1, 4)
        ids = list(v.get("extra_data", {}).get("gt_track_id", []))
        if len(ids) != len(bb):
            ids = list(range(len(bb)))
        out[os.path.basename(str(k))] = (bb, [int(i) for i in ids])
    return out


def load_pred(path):
    import joblib
    raw = joblib.load(path)
    out = {}
    for k, v in raw.items():
        ids = [int(i) for i in v.get("tracked_ids", [])]
        boxes = v.get("tracked_bbox", [])
        bb = np.asarray(boxes, np.float64).reshape(-1, 4) if len(boxes) else np.zeros((0, 4))
        out[os.path.basename(str(k))] = (bb, ids)
    return out


def load_pred_strict(pred_pkl, gt_pkl, match_mode="iou", iou_th=0.5, min_votes=5):
    """eval.metrics' strict GT-only filter; returns the same structure as load_pred."""
    from eval import metrics as E
    gt = E._load_gt(gt_pkl); pred = E._load_pred(pred_pkl)
    m = E._build_pred_to_gt_map(gt, pred, mode=match_mode, match_th=iou_th, min_votes=min_votes)
    p = E._filter_pred_strict(pred, gt, m, remap_ids=False)
    return {k: (np.asarray(bb, np.float64).reshape(-1, 4), [int(i) for i in ids]) for k, (bb, ids) in p.items()}


# ----------------------------------------------------------------------------- conversion
def select_frames(gt, pred, policy):
    if policy == "pred":
        keys = set(pred)
    elif policy == "gt":                       # labelled frames inside the window the tracker reached (capped runs)
        last = max((_num(k) for k in pred), default=None)
        keys = {k for k in gt if last is None or not isinstance(_num(k), int) or _num(k) <= last}
    elif policy == "all":
        keys = set(gt) | set(pred)
    else:
        raise ValueError(policy)
    frames = sorted(keys, key=_num)
    index = {k: i + 1 for i, k in enumerate(frames)}
    return frames, index


def write_mot(gt, pred, frames, index, gt_txt, pred_txt, ignore=None):
    ignore = ignore if ignore is not None else {}
    os.makedirs(os.path.dirname(gt_txt), exist_ok=True); os.makedirs(os.path.dirname(pred_txt), exist_ok=True)
    dup_gt = 0
    with open(gt_txt, "w") as fg, open(pred_txt, "w") as fp:
        for k in frames:
            t = index[k]
            bb, ids = gt.get(k, (np.zeros((0, 4)), []))
            seen_gt = set()
            for (x, y, w, h), i in zip(bb, ids):
                if i in seen_gt:                            # TrackEval rejects a GT id twice in one frame; keep the first box
                    dup_gt += 1; continue
                seen_gt.add(i)
                fg.write(f"{t},{i},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,1,1\n")
            for j, (x, y, w, h) in enumerate(ignore.get(k, [])):      # ignore regions -> class 8 'distractor': TrackEval drops tracker boxes matched to them
                fg.write(f"{t},{900000 + 100 * t + j},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,8,1\n")
            bb, ids = pred.get(k, (np.zeros((0, 4)), []))
            seen = set()
            for (x, y, w, h), i in zip(bb, ids):
                if i in seen or w <= 0 or h <= 0:          # TrackEval rejects duplicate ids within a frame
                    continue
                seen.add(i)
                fp.write(f"{t},{i},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,-1,-1,-1\n")
    if dup_gt:
        print(f"  note: {os.path.basename(os.path.dirname(os.path.dirname(gt_txt)))}: dropped {dup_gt} duplicate GT rows (same id twice in a frame)")
    return len(frames)


# ----------------------------------------------------------------------------- TrackEval
def run_trackeval(entries, work, benchmark="MOT17", tracker="phalp"):
    """entries: list of (seq, gt, pred, policy).  Returns {seq: metrics, 'COMBINED': metrics}."""
    try:
        import trackeval
    except ImportError as e:
        raise ImportError("TrackEval is required: pip install 'git+https://github.com/JonathonLuiten/TrackEval.git"
                          "@12c8791b303e0a0b50f753af204249e622d0281a'") from e
    gt_root = os.path.join(work, "gt"); trk_root = os.path.join(work, "trackers")
    shutil.rmtree(work, ignore_errors=True)
    seq_info = {}
    for seq, gt, pred, policy, *ign in entries:
        frames, index = select_frames(gt, pred, policy)
        seq_info[seq] = write_mot(gt, pred, frames, index, os.path.join(gt_root, seq, "gt", "gt.txt"),
                                  os.path.join(trk_root, tracker, "data", seq + ".txt"), ignore=(ign[0] if ign else None))
    eval_cfg = trackeval.Evaluator.get_default_eval_config()
    eval_cfg.update(USE_PARALLEL=False, PRINT_RESULTS=False, PRINT_CONFIG=False, TIME_PROGRESS=False, DISPLAY_LESS_PROGRESS=True,
                    OUTPUT_SUMMARY=True, OUTPUT_DETAILED=False, PLOT_CURVES=False, LOG_ON_ERROR=None, OUTPUT_EMPTY_CLASSES=False)
    ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds_cfg.update(GT_FOLDER=gt_root, TRACKERS_FOLDER=trk_root, OUTPUT_FOLDER=work, TRACKERS_TO_EVAL=[tracker], BENCHMARK=benchmark,
                  SPLIT_TO_EVAL="", SKIP_SPLIT_FOL=True, SEQ_INFO=seq_info, DO_PREPROC=True, PRINT_CONFIG=False,
                  TRACKER_SUB_FOLDER="data", OUTPUT_SUB_FOLDER="")
    dataset = trackeval.datasets.MotChallenge2DBox(ds_cfg)
    metrics = [trackeval.metrics.HOTA({"THRESHOLD": 0.5, "PRINT_CONFIG": False}), trackeval.metrics.CLEAR({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
               trackeval.metrics.Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False})]
    res, _ = trackeval.Evaluator(eval_cfg).evaluate([dataset], metrics)
    res = res["MotChallenge2DBox"][tracker]
    out = {}
    for seq in list(seq_info) + ["COMBINED_SEQ"]:
        r = res[seq]["pedestrian"]
        h, c, i = r["HOTA"], r["CLEAR"], r["Identity"]
        out["COMBINED" if seq == "COMBINED_SEQ" else seq] = dict(
            HOTA=100 * float(np.mean(h["HOTA"])), DetA=100 * float(np.mean(h["DetA"])), AssA=100 * float(np.mean(h["AssA"])),
            DetRe=100 * float(np.mean(h["DetRe"])), DetPr=100 * float(np.mean(h["DetPr"])), AssRe=100 * float(np.mean(h["AssRe"])),
            AssPr=100 * float(np.mean(h["AssPr"])), LocA=100 * float(np.mean(h["LocA"])),
            MOTA=100 * float(c["MOTA"]), MOTP=100 * float(c["MOTP"]), IDSW=int(c["IDSW"]), FP=int(c["CLR_FP"]), FN=int(c["CLR_FN"]),
            TP=int(c["CLR_TP"]), Frag=int(c["Frag"]), MT=int(c["MT"]), ML=int(c["ML"]), Dets=int(c["CLR_TP"]) + int(c["CLR_FP"]),
            IDF1=100 * float(i["IDF1"]), IDP=100 * float(i["IDP"]), IDR=100 * float(i["IDR"]),
            frames=int(sum(seq_info.values()) if seq == "COMBINED_SEQ" else seq_info[seq]))
    return out


COLS = ["HOTA", "DetA", "AssA", "LocA", "IDF1", "MOTA", "IDSW", "FP", "FN", "frames"]


def fmt_table(rows, label="seq"):
    lines = ["| " + label + " | " + " | ".join(COLS) + " |", "|---|" + "---:|" * len(COLS)]
    for name, m in rows:
        lines.append("| " + name + " | " + " | ".join(f"{m[c]:.1f}" if isinstance(m[c], float) else str(m[c]) for c in COLS) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- drivers
def dataset_of(clip):
    pref = clip.split("/")[0]
    return "hannah" if pref in HANNAH_PREFIXES else pref


def eval_one(pred_pkl, gt_pkl, name, out_dir, policy=None, strict=False, benchmark="MOT17", match_mode="iou"):
    gt = load_gt(gt_pkl); ign = dict(IGNORE)
    pred = load_pred_strict(pred_pkl, gt_pkl, match_mode) if strict else load_pred(pred_pkl)
    policy = policy or "pred"
    res = run_trackeval([(name, gt, pred, policy, ign)], os.path.join(out_dir, "trackeval" + ("_strict" if strict else "")), benchmark)
    return res[name]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pred"); ap.add_argument("--gt"); ap.add_argument("--name", default=None); ap.add_argument("--out", default=None)
    ap.add_argument("--variant", help="benchmark row: predictions under $PHALPPP_WORK/runs/<variant>/<clip>/"); ap.add_argument("--split"); ap.add_argument("--clips", nargs="*")
    ap.add_argument("--frames", choices=["pred", "gt", "all"], default=None, help="frame-window policy (default per dataset)")
    ap.add_argument("--strict", action="store_true", help="the GT-only strict filter of eval.metrics before scoring")
    ap.add_argument("--allow-iob", action="store_true", help="also score Hannah clips (face/upper-body GT vs body boxes: IoU-HOTA is NOT meaningful)")
    ap.add_argument("--benchmark", default=None, help="TrackEval preprocessing benchmark name (default MOT17; MOT20 for mot20/)")
    ap.add_argument("--json", action="store_true", help="print the metrics as JSON (single-clip mode)")
    ap.add_argument("--export", default=None, metavar="DIR", help="submission mode: write DIR/tracker/<seq>.txt (original frame numbers, no GT needed) + DIR/tracker.zip for --variant/--split")
    args = ap.parse_args()

    if args.export:                                      # DanceTrack Codabench / SportsMOT CodaLab packaging
        clips = args.clips or clips_of(args.split); tdir = os.path.join(args.export, "tracker"); os.makedirs(tdir, exist_ok=True); n_ok = 0
        for clip in clips:
            source, gt_pkl, _ = resolve(clip); pred_pkl = os.path.join(RUNS, args.variant, clip, "results", pred_name(source))
            if not os.path.isfile(pred_pkl):
                print(f"  missing prediction: {clip}"); continue
            pred = load_pred(pred_pkl)
            with open(os.path.join(tdir, os.path.basename(clip) + ".txt"), "w") as f:
                for k in sorted(pred, key=_num):
                    seen = set()
                    for (x, y, w, h), i in zip(*pred[k]):
                        if i in seen or w <= 0 or h <= 0:
                            continue
                        seen.add(i); f.write(f"{_num(k)},{i},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,-1,-1,-1\n")
            n_ok += 1
        shutil.make_archive(os.path.join(args.export, "tracker"), "zip", args.export, "tracker")
        print(f"exported {n_ok}/{len(clips)} sequences -> {tdir} and {args.export}/tracker.zip"); return

    if args.pred:
        name = args.name or os.path.splitext(os.path.basename(args.pred))[0].replace("demo_", "")
        out_dir = args.out or os.path.dirname(os.path.dirname(os.path.abspath(args.pred)))
        m = eval_one(args.pred, args.gt, name, out_dir, args.frames, args.strict, args.benchmark or "MOT17")
        json.dump(m, open(os.path.join(out_dir, "trackeval%s.json" % ("_strict" if args.strict else "")), "w"), indent=2)
        print(json.dumps(m, indent=2) if args.json else fmt_table([(name, m)]))
        return

    clips = args.clips or clips_of(args.split)
    groups = {}
    for clip in clips:
        source, gt_pkl, match_mode = resolve(clip)
        pred_pkl = os.path.join(RUNS, args.variant, clip, "results", pred_name(source))
        if not os.path.isfile(pred_pkl):
            print(f"  skip {clip}: no prediction"); continue
        ds = dataset_of(clip)
        if match_mode != "iou" and not args.allow_iob:
            print(f"  skip {clip}: GT is not body boxes ({match_mode}); use eval.metrics / --allow-iob"); continue
        groups.setdefault(ds, []).append((clip, pred_pkl, gt_pkl, match_mode))
    tag = "_strict" if args.strict else ""
    summary, md = {}, []
    for ds, items in groups.items():
        entries, per_clip_dirs = [], {}
        for clip, pred_pkl, gt_pkl, match_mode in items:
            name = os.path.basename(clip)
            gt = load_gt(gt_pkl); ign = dict(IGNORE)
            pred = load_pred_strict(pred_pkl, gt_pkl, match_mode) if args.strict else load_pred(pred_pkl)
            entries.append((name, gt, pred, args.frames or DATASET_FRAMES.get(ds, "pred"), ign))
            per_clip_dirs[name] = os.path.join(RUNS, args.variant, clip)
        work = os.path.join(OUT_ROOT, f"{args.variant}_{args.split}{tag}", ds)
        try:
            res = run_trackeval(entries, work, args.benchmark or DATASET_BENCHMARK.get(ds, "MOT17"))
        except Exception as e:                       # one dataset must not take the others down
            print(f"  TrackEval failed on {ds}: {type(e).__name__}: {str(e)[:300]}"); continue
        for name, d in per_clip_dirs.items():
            json.dump(res[name], open(os.path.join(d, f"trackeval{tag}.json"), "w"), indent=2)
        summary[ds] = res
        md.append(f"### {ds} ({len(entries)} seqs, {args.variant}, {args.split}{tag})\n" + fmt_table([(n, res[n]) for n, *_ in entries] + [("**COMBINED**", res["COMBINED"])]))
    os.makedirs(OUT_ROOT, exist_ok=True)
    json.dump(summary, open(os.path.join(OUT_ROOT, f"{args.variant}_{args.split}{tag}.json"), "w"), indent=2)
    text = "\n\n".join(md)
    open(os.path.join(OUT_ROOT, f"{args.variant}_{args.split}{tag}.md"), "w").write(text + "\n")
    print(text)
    print("\n== per-dataset COMBINED:\n" + fmt_table([(ds, r["COMBINED"]) for ds, r in summary.items()], "dataset"))


if __name__ == "__main__":
    main()
