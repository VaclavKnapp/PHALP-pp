#!/usr/bin/env python
"""Strict IDF1 under three aggregation rules, side by side (benchmark reporting only; nothing is tuned on it).

    python -m eval.strict_variants [--prefix movienet/titanic_bench] [--rows ours noarmem ...] [--min-boxes 50] [--out FILE]

For every finished benchmark row ($PHALPPP_WORK/runs/<row>/<clip>/eval.json) whose clip starts with --prefix, grouped by clip length
(bench01 / bench05 / bench10 / bench30):
  A  mean of per-clip strict IDF1 over ALL finished clips (eval.json IDF1_strict)
  B  mean of per-clip strict IDF1 over clips with >= --min-boxes labelled GT boxes
  C  pooled strict IDF1 over ALL finished clips: the strict filter of eval.metrics (min_votes 5) is applied per clip,
     motmetrics IDTP / IDFP / IDFN are summed over the clips and IDF1 = 2 IDTP / (2 IDTP + IDFP + IDFN) (TrackEval-style
     combination; clips with few labels weigh in proportion to their labels instead of counting as a full clip).
Also: n clips per row (rows have different numbers of finished clips) and the same three numbers on the clips common to ALL rows
of the group ("common").
"""
import argparse, glob, json, os, re, sys
from collections import defaultdict
import numpy as np
import motmetrics as mm

from phalppp.paths import work_dir
from eval import metrics as et
from eval.datasets import pred_name, resolve

ROWS = ["ours", "noarmem", "face", "vanilla", "memotr", "sambamotr", "motip", "sam3_gtinit"]
RUNS = work_dir("runs")


def strict_counts(pred_pkl, gt_pkl, mode):
    gt = et._load_gt(gt_pkl); pred = et._load_pred(pred_pkl)
    m = et._build_pred_to_gt_map(gt, pred, mode=mode, match_th=0.5, min_votes=5)
    pred = et._filter_pred_strict(pred, gt, m, remap_ids=False)
    acc = mm.MOTAccumulator(auto_id=True)
    for f in sorted(gt):
        gb, gi = gt[f]; pb, pi = pred.get(f, (np.zeros((0, 4)), []))
        acc.update(gi, pi, et._distance_matrix(gb, pb, mode=mode, match_th=0.5))
    s = mm.metrics.create().compute(acc, metrics=["idtp", "idfp", "idfn"], name="a").iloc[0]
    return int(s["idtp"]), int(s["idfp"]), int(s["idfn"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0]); ap.add_argument("--prefix", default="movienet/titanic_bench"); ap.add_argument("--min-boxes", type=int, default=50)
    ap.add_argument("--rows", nargs="+", default=ROWS, help="benchmark rows (variants) to compare")
    ap.add_argument("--max-new", type=int, default=0, help="compute at most N uncached runs, then exit 3 (bounded memory: call in a loop)")
    ap.add_argument("--out", default=work_dir("reports", "strict_variants_titanic.md")); a = ap.parse_args()
    rows = a.rows; os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    cache_f = work_dir("reports", "strict_counts_cache.json")
    cache = json.load(open(cache_f)) if os.path.isfile(cache_f) else {}
    R = defaultdict(dict); nb = {}; new_n = 0
    fam = a.prefix.split("/")[0]
    for row in rows:
        for f in glob.glob(os.path.join(RUNS, row, fam, "*", "eval.json")):
            clip = fam + "/" + f.split("/")[-2]
            if not clip.startswith(a.prefix): continue
            src, gt_pkl, mode = resolve(clip); pred = os.path.join(os.path.dirname(f), "results", pred_name(src))
            if not os.path.isfile(pred): continue
            if clip not in nb: nb[clip] = sum(len(v[1]) for v in et._load_gt(gt_pkl).values())
            key = f"{row}|{clip}|{os.path.getmtime(pred):.0f}"
            if key not in cache:
                if a.max_new and new_n >= a.max_new:
                    sys.exit(3)
                new_n += 1
                cache[key] = strict_counts(pred, gt_pkl, mode); json.dump(cache, open(cache_f, "w"))
            R[clip][row] = dict(s=json.load(open(f))["IDF1_strict"], c=cache[key])
    grp = lambda c: (re.search(r"bench\d\d", c) or re.search(r".*", c)).group(0)          # clip length group: bench01 / bench05 / bench10 / bench30
    L = [f"# {a.prefix}: strict IDF1, three aggregation rules ({len(R)} clips with results)\n",
         f"A = mean per-clip strict IDF1 (all clips); B = mean per-clip over clips with >= {a.min_boxes} labelled boxes; "
         "C = pooled strict IDF1 (IDTP/IDFP/IDFN summed over all clips). n = clips per row.\n"]
    pooled = lambda cs: (2 * sum(x[0] for x in cs) / max(1, 2 * sum(x[0] for x in cs) + sum(x[1] for x in cs) + sum(x[2] for x in cs)))
    for g in sorted({grp(c) for c in R}):
        clips = sorted(c for c in R if grp(c) == g)
        common = [c for c in clips if all(r in R[c] for r in rows if any(r in R[x] for x in clips))]
        L += [f"\n## {g} ({len(clips)} clips, {sum(nb[c] >= a.min_boxes for c in clips)} with >= {a.min_boxes} boxes; "
              f"{len(common)} common to all rows)\n", "| row | n | A all | B >=%d boxes (n) | C pooled | common: A / B / C |" % a.min_boxes, "|---|---:|---:|---:|---:|---|"]
        for r in rows:
            cs = [c for c in clips if r in R[c]]
            if not cs: continue
            big = [c for c in cs if nb[c] >= a.min_boxes]
            A = np.mean([R[c][r]["s"] for c in cs]); B = np.mean([R[c][r]["s"] for c in big]) if big else float("nan")
            C = pooled([R[c][r]["c"] for c in cs])
            cb = [c for c in common if nb[c] >= a.min_boxes]
            com = (f"{np.mean([R[c][r]['s'] for c in common]):.3f} / " + (f"{np.mean([R[c][r]['s'] for c in cb]):.3f}" if cb else "-") +
                   f" / {pooled([R[c][r]['c'] for c in common]):.3f}") if common else "-"
            L.append(f"| {r} | {len(cs)} | {A:.3f} | {B:.3f} ({len(big)}) | {C:.3f} | {com} |")
    L += ["\n## labelled boxes per clip\n", ", ".join(f"{c.split('/')[1]} {nb[c]}" for c in sorted(R))]
    open(a.out, "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
