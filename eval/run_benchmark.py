#!/usr/bin/env python
"""Benchmark runner: one tracker row over a split, one job per clip, spread over the GPUs, then scored with eval.metrics.

    python -m eval.run_benchmark --row ours --split bench_paper --gpus 0,1,2,3 [--jobs-per-gpu 1] [--clips ...] [-- key=value ...]
    python -m eval.run_benchmark --row memotr --split bench_paper --gpus 0          # a baseline adapter (baselines/run_memotr.py)
    python -m eval.run_benchmark --row ours --split bench_paper --rescore            # re-score existing predictions only
    python -m eval.run_benchmark --list-rows

Rows (the paper's comparison; PHALP++ rows run ``track.py`` with ``configs/phalppp.yaml`` plus the row's overrides):
    ours        PHALP++ as released
    ours_offline  PHALP++ in offline mode (tracking_mode=offline: the tracks of the online run are clustered after each clip)
    noarmem     PHALP++ without the learned memory reader (PHALP++'s hand-set memory rule)
    face        PHALP++ with the face cue in the association but no memory bank (phalp.mode=face)
    vanilla     original PHALP (phalp.mode=vanilla) with the same detector, shot detector and minimum person size
    abl_*       paper ablation (split abl_tbbt): w/o 3D appearance / 3D pose / location / nearness; memory bank w/o face / body appearance
    <adapter>   any baselines/run_<adapter>.py (memotr, sambamotr, motip, sam3_gtinit, sam21_gtinit, ...), or an Ultralytics
                tracker through baselines/run_ultra_tracker.py (bytetrack, botsort, botsort_reid, ocsort, deepocsort, tracktrack)

Outputs per clip: $PHALPPP_WORK/runs/<variant>/<clip>/ (results/demo_<name>.pkl, run.log, eval.json; variant defaults to the row
name), one CSV row per clip appended to $PHALPPP_WORK/runs/results.csv, and a summary line per run.  Sequences are tracked in full
unless --cap (FRAME_CAPS in eval/datasets.py, for quick iterations only).  Clips whose eval.json exists are skipped unless --force.
Long-range metrics and HOTA are computed afterwards: ``python -m eval.longrange_metrics`` / ``python -m eval.trackeval_bridge``.
"""
import argparse, csv, json, os, queue, re, shutil, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

from phalppp.paths import work_dir
from eval import metrics as E
from eval.datasets import FRAME_CAPS, clip_range, clips_of, pred_name, resolve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(ROOT, "configs", "phalppp.yaml")
RUNS = work_dir("runs"); RESULTS_CSV = os.path.join(RUNS, "results.csv")
FIELDS = ["time", "variant", "split", "clip", "frames", "sec_per_frame", "loop_sec_per_frame",
          "IDF1", "IDP", "IDR", "MOTA", "IDs", "FP", "FN", "Prec", "Recall",
          "IDF1_strict", "IDP_strict", "IDR_strict", "MOTA_strict", "IDs_strict", "FP_strict", "FN_strict", "Prec_strict", "Recall_strict", "kept_tracks", "total_tracks",
          "IDF1_head", "MOTA_head", "IDs_head", "FP_head", "FN_head", "overrides"]
NO_MEMORY_READER = ["armem.model=null"]
ROWS = {   # name: (config file or None, overrides)
    "ours":        (DEFAULT_CONFIG, []),
    "ours_offline": (DEFAULT_CONFIG, ["tracking_mode=offline"]),
    "noarmem":     (DEFAULT_CONFIG, NO_MEMORY_READER),
    "face":        (DEFAULT_CONFIG, NO_MEMORY_READER + ["appearance.name=hmar", "memory.reid_use_appe=false", "phalp.mode=face"]),
    "vanilla":     (None, ["phalp.mode=vanilla", "detector.name=yolo11x_seg", "detector.contain_nms=0.8", "shots.name=transnetv2",
                           "memory.save_diag=false", "phalp.small_w=24", "phalp.small_h=48", "render.enable=false"]),
    # paper ablation (Table 4, split abl_tbbt): one association cue or one memory-bank cue removed from the full model
    "abl_noappe3d":  (DEFAULT_CONFIG, ["phalp.beta_appe=0"]),                              # w/o 3D appearance (HMAR) in the association cost
    "abl_nopose":    (DEFAULT_CONFIG, ["phalp.beta_pose=0"]),                              # w/o 3D pose
    "abl_noloc":     (DEFAULT_CONFIG, ["phalp.beta_loc=1e9"]),                             # w/o location
    "abl_nonear":    (DEFAULT_CONFIG, ["phalp.beta_near=1e9"]),                            # w/o nearness (depth)
    "abl_memnoface": (DEFAULT_CONFIG, ["memory.face_sim_threshold=2", "memory.reid_face_sim_threshold=2",
                                       "memory.merge_young_tracks=false", "armem.drop=face"]),  # memory bank w/o face
    "abl_memnoappe": (DEFAULT_CONFIG, ["appearance.tau_appe=2", "memory.reid_use_appe=false", "armem.drop=appe"]),  # memory bank w/o body appearance
}
ULTRA_RUNNERS = ("bytetrack", "botsort", "botsort_reid", "ocsort", "deepocsort", "tracktrack")
GT_INIT_RUNNERS = ("sam3_gtinit", "sam21_gtinit")      # oracle initialisation: the adapter reads the GT boxes of each identity's first appearance


def frame_window(clip, cap):
    """(start, end) of the processed frames inside the source ([0, -1) = everything)."""
    rng = clip_range(clip); s0, e0 = rng if rng is not None else (0, -1)
    end = next((c for p, c in FRAME_CAPS.items() if clip.startswith(p)), -1) if cap else -1
    if end > 0:
        e0 = s0 + end if e0 < 0 else min(e0, s0 + end)
    return s0, e0


def command(row, clip, source, gt, out, cap, extra, config=None):
    s0, e0 = frame_window(clip, cap)
    if row in ROWS or config:
        cfg, ov = (config, []) if config else ROWS[row]
        cmd = [sys.executable, os.path.join(ROOT, "track.py"), "--video", source, "--output", out, "--config", cfg or ""] + ov + list(extra)
        if s0 > 0 or e0 > 0:          # PHALP slices its frame list with phalp.start_frame / phalp.end_frame
            cmd += [f"phalp.start_frame={s0}", f"phalp.end_frame={e0}"]
        return cmd
    mod = "baselines.run_ultra_tracker" if row in ULTRA_RUNNERS else f"baselines.run_{row}"
    cmd = [sys.executable, "-m", mod] + (["--tracker", row] if row in ULTRA_RUNNERS else [])
    cmd += ["--source", source, "--out", out, "--start-frame", str(s0), "--end-frame", str(e0)]
    if row in GT_INIT_RUNNERS:
        cmd += ["--gt", gt or ""]
    return cmd + list(extra)


def score(pred, gt, match_mode):
    """Plain, strict (GT-only) and head-zone strict metrics of one clip, as in the paper tables."""
    res = {}
    # _head: strict protocol under the head-zone criterion (iob_head) on every family, as in the paper tables
    for tag, mm, strict in (("", match_mode, False), ("_strict", match_mode, True), ("_head", "iob_head", True)):
        d = E.evaluate(pred, gt, iou_th=0.5, match_mode=mm, gt_only_strict=strict)
        for k in ("IDF1", "IDP", "IDR", "MOTA", "IDs", "FP", "FN", "Prec", "Recall"):
            if not (tag == "_head" and k in ("IDP", "IDR", "Prec", "Recall")):
                res[k + tag] = d[k]
        if tag == "_strict":
            res["kept_tracks"], res["total_tracks"] = d.get("pred_kept_tracks"), d.get("pred_total_tracks")
        res["gt_frames"] = d["Frames"]
    return res


def run_clip(row, variant, clip, args, gpu=None):
    source, gt, match_mode = resolve(clip)
    out = os.path.join(RUNS, variant, clip); os.makedirs(out, exist_ok=True)
    pred = os.path.join(out, "results", pred_name(source))
    if os.path.isfile(os.path.join(out, "eval.json")) and not (args.force or args.rescore):
        return json.load(open(os.path.join(out, "eval.json")))
    cmd = command(row, clip, source, gt, out, args.cap, args.overrides, args.config)
    if args.dry_run:
        print(" ".join(cmd)); return None
    t0 = time.time()
    if not (args.rescore and os.path.isfile(pred)):
        env = dict(os.environ, TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        with open(os.path.join(out, "run.log"), "w") as lf:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, env=env)
        if rc == 0 and not args.keep_frames:             # the frame dump is a copy of the video, not a model output
            shutil.rmtree(os.path.join(out, "_DEMO"), ignore_errors=True)
        if rc != 0 or not os.path.isfile(pred):
            print(f"  FAILED {clip} (rc={rc}); see {out}/run.log", flush=True); return None
    dt = time.time() - t0
    import joblib
    n_proc = len(joblib.load(pred))
    loop = None
    if os.path.isfile(os.path.join(out, "run.log")):
        for m in re.finditer(r"time elapsed : (\d+):(\d+):(\d+)", open(os.path.join(out, "run.log"), errors="ignore").read()):
            loop = 3600 * int(m.group(1)) + 60 * int(m.group(2)) + int(m.group(3))
    row_d = dict(time=time.strftime("%Y-%m-%d %H:%M"), variant=variant, split=args.split, clip=clip, frames=n_proc,
                 sec_per_frame=None if args.rescore else round(dt / max(1, n_proc), 3),
                 loop_sec_per_frame=(round(loop / max(1, n_proc), 3) if loop else None), overrides=" ".join((ROWS[row][1] if row in ROWS and not args.config else []) + list(args.overrides)))
    if gt is None:                                         # test-server sequence: tracked, not scored
        row_d.update({k: None for k in FIELDS if k not in row_d})
    else:
        try:
            s = score(pred, gt, match_mode); s.pop("gt_frames", None); row_d.update(s)
        except Exception as e:
            print(f"  scoring failed for {clip}: {type(e).__name__}: {e}", flush=True); return None
    json.dump(row_d, open(os.path.join(out, "eval.json"), "w"), indent=2)
    if row_d.get("IDF1") is not None:
        print(f"  {clip:<34} IDF1 {row_d['IDF1']:.3f} MOTA {row_d['MOTA']:.3f} IDs {row_d['IDs']:>4} | strict IDF1 {row_d['IDF1_strict']:.3f} "
              f"IDs {row_d['IDs_strict']:>4} | head IDF1 {row_d['IDF1_head']:.3f} | {n_proc} frames", flush=True)
    return row_d


def clip_frames(clip):
    """Rough length (only used to start the longest jobs first)."""
    r = clip_range(clip)
    if r is not None:
        return r[1] - r[0]
    try:
        src = resolve(clip)[0]
        if os.path.isdir(src):
            return len(os.listdir(src))
        import cv2
        return int(cv2.VideoCapture(src).get(cv2.CAP_PROP_FRAME_COUNT)) or 1000
    except Exception:
        return 1000


def main():
    argv = sys.argv[1:]; extra = []
    if "--" in argv:
        i = argv.index("--"); extra = argv[i + 1:]; argv = argv[:i]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--row", help="tracker row (see --list-rows) or a baseline adapter name")
    ap.add_argument("--split", default="bench_paper", help="split name in eval/splits.json")
    ap.add_argument("--config", default=None, help="run track.py with this config instead of a predefined row (the row name then only labels the output)")
    ap.add_argument("--variant", default=None, help="output folder name under $PHALPPP_WORK/runs (default: the row name)")
    ap.add_argument("--clips", nargs="*", default=None, help="only these clip ids")
    ap.add_argument("--gpus", default="0", help="comma-separated GPU ids")
    ap.add_argument("--jobs-per-gpu", type=int, default=1)
    ap.add_argument("--cap", action="store_true", help="cap long sequences (FRAME_CAPS) for quick iterations; paper numbers use full sequences")
    ap.add_argument("--rescore", action="store_true", help="re-score existing predictions without tracking")
    ap.add_argument("--force", action="store_true", help="re-run clips that already have an eval.json")
    ap.add_argument("--keep-frames", action="store_true", help="keep the extracted frames (<out>/_DEMO) after a successful run")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    ap.add_argument("--list-rows", action="store_true")
    args = ap.parse_args(argv); args.overrides = extra
    if args.list_rows:
        for k, (cfg, ov) in ROWS.items():
            print(f"{k:<12} {os.path.relpath(cfg, ROOT) if cfg else '(defaults)':<22} {' '.join(ov)}")
        print("baselines: any baselines/run_<name>.py; Ultralytics trackers:", ", ".join(ULTRA_RUNNERS)); return
    if not args.row:
        ap.error("--row is required")
    variant = args.variant or args.row
    clips = args.clips or clips_of(args.split)
    clips = sorted(clips, key=lambda c: -clip_frames(c)) if not args.dry_run else clips
    slots = queue.Queue()
    for g in [g for g in args.gpus.split(",") if g != ""]:
        for _ in range(max(1, args.jobs_per_gpu)):
            slots.put(g)
    lock = threading.Lock()

    def job(c):
        g = slots.get()
        try:
            return run_clip(args.row, variant, c, args, g)
        finally:
            slots.put(g)
    print(f"row={args.row} variant={variant} split={args.split} ({len(clips)} clips) gpus={args.gpus} x {args.jobs_per_gpu}  overrides: {extra}", flush=True)
    with ThreadPoolExecutor(max_workers=slots.qsize()) as ex:
        rows = [r for r in ex.map(job, clips) if r]
    if not rows or args.dry_run:
        return
    os.makedirs(RUNS, exist_ok=True)
    with lock:
        new = not os.path.isfile(RESULTS_CSV)
        with open(RESULTS_CSV, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore"); (w.writeheader() if new else None); w.writerows(rows)
    sc = [r for r in rows if r.get("IDF1") is not None]
    if not sc:
        print(f"\n== {variant} on {args.split}: {len(rows)} unscored clips tracked"); return
    n = len(sc); mean = lambda k: sum(r[k] for r in sc) / n; tot = lambda k: sum(r[k] for r in sc)
    print(f"\n== {variant} on {args.split}: mean IDF1 {mean('IDF1'):.3f}  MOTA {mean('MOTA'):.3f}  IDs {tot('IDs')} | "
          f"strict IDF1 {mean('IDF1_strict'):.3f}  MOTA {mean('MOTA_strict'):.3f}  IDs {tot('IDs_strict')}  ({n} clips); per-clip rows: {RESULTS_CSV}")


if __name__ == "__main__":
    main()
