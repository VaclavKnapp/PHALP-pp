#!/usr/bin/env python
"""Strict IDF1 (and IDP / IDR) as a continuous function of the evaluation horizon, from the full-episode runs that already exist.

    python -m eval.horizon [--clips tbbt/s01e04_full tbbt/s01e06_full] [--rows ours noarmem ...]

For every row and episode the tracker output of the ONE full-episode run is cut into windows [s, s + L) for ~40 horizons L
(log-spaced, 10 s .. whole episode) and many start positions (stride L/8, at least 1 s), and every window is scored on its own,
exactly like eval.metrics.evaluate would score a clip made of those frames:
  * plain IDF1: global ID assignment over the window (max-weight bipartite matching of (GT id, pred id) co-occurrence counts,
    a pair co-occurs in a frame when IoU >= 0.5; motmetrics' IDF1 definition), IDF1 = 2 IDTP / (#GT boxes + #pred boxes);
  * strict IDF1: pred -> GT mapping by per-frame best-match votes inside the window (>= 5 votes, top beats runner-up by 50 %,
    eval.metrics._build_pred_to_gt_map, same tie-break), pred boxes kept only in frames where their mapped character is labelled
    (eval.metrics._filter_pred_strict), then the same IDF1.
Window scores are averaged over start positions and episodes. Check: the window = whole episode reproduces eval.json (printed).
NOTE: windows are sub-intervals of one continuous run, so the curve measures identity consistency over a time span of L inside a
long video (not a fresh run on a clip of length L).
Reads the runs of eval.run_benchmark ($PHALPPP_WORK/runs/<row>/<clip>/); writes $PHALPPP_WORK/figs/window_idf1.{json,png,pdf}.
"""
import argparse, json, os
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from eval import metrics as et            
from eval.datasets import pred_name, resolve
from phalppp.paths import work_dir         

ROWS = [("ours", "PHALP++ (ours)", "#d62728", "-", 3.0), ("noarmem", "PHALP++ w/o memory model", "#ff9896", "-", 1.8),
        ("face", "PHALP++ face-only", "#9467bd", "-", 1.5), ("vanilla", "PHALP", "#8c564b", "-", 1.5),
        ("motip", "MOTIP", "#1f77b4", "-", 1.5), ("memotr", "MeMOTR", "#2ca02c", "-", 1.5), ("sambamotr", "SambaMOTR", "#17becf", "-", 1.5),
        ("sam3_gtinit", "SAM 3 (GT-prompted once, oracle)", "#7f7f7f", "--", 1.5)]


def events(gt, pred):
    """Per GT frame (index t): n_gt; pair events (t, g, p) with IoU >= 0.5; vote events (t, g, p_best); pred events (t, p, gt ids)."""
    keys = sorted(gt, key=lambda k: int(os.path.splitext(k)[0]))
    ngt = np.zeros(len(keys), np.int64); pairs, votes, preds = [], [], []
    for t, k in enumerate(keys):
        gb, gi = gt[k]; pb, pi = pred.get(k, (np.zeros((0, 4)), []))
        ngt[t] = len(gi)
        for p in pi:
            preds.append((t, int(p), frozenset(int(g) for g in gi)))
        if len(gi) and len(pi):
            inter = et._bbox_intersection(np.asarray(gb, float), np.asarray(pb, float))
            ag = (gb[:, 2] * gb[:, 3])[:, None]; ap = (pb[:, 2] * pb[:, 3])[None, :]
            iou = inter / np.maximum(1e-9, ag + ap - inter)
            for a in range(len(gi)):
                for b in range(len(pi)):
                    if iou[a, b] >= 0.5:
                        pairs.append((t, int(gi[a]), int(pi[b])))
                if iou[a].max() >= 0.5:
                    votes.append((t, int(gi[a]), int(pi[int(np.argsort(-iou[a])[0])])))  # same tie-break as eval_tracking (exact IoU ties: SAM 3 duplicate boxes)
    return dict(ngt=ngt, pairs=np.array(pairs, np.int64).reshape(-1, 3), votes=np.array(votes, np.int64).reshape(-1, 3),
                pt=np.array([x[0] for x in preds], np.int64), pp=np.array([x[1] for x in preds], np.int64), pg=[x[2] for x in preds])


def idtp(tab):
    """max-weight bipartite matching of a (g, p) -> count dict."""
    if not tab:
        return 0
    gs = sorted({g for g, _ in tab}); ps = sorted({p for _, p in tab})
    gi = {g: i for i, g in enumerate(gs)}; pi = {p: i for i, p in enumerate(ps)}
    W = np.zeros((len(gs), len(ps)))
    for (g, p), c in tab.items():
        W[gi[g], pi[p]] = c
    r, c = linear_sum_assignment(-W)
    return int(W[r, c].sum())


def window(E, s, e):
    n_gt = int(E["ngt"][s:e].sum())
    P = E["pairs"]; P = P[(P[:, 0] >= s) & (P[:, 0] < e)]
    sel = (E["pt"] >= s) & (E["pt"] < e); n_pred = int(sel.sum())
    tab = defaultdict(int)
    for _, g, p in P:
        tab[(g, p)] += 1
    plain = (idtp(tab), n_gt, n_pred)
    V = E["votes"]; V = V[(V[:, 0] >= s) & (V[:, 0] < e)]
    vc = defaultdict(lambda: defaultdict(int))
    for _, g, p in V:
        vc[p][g] += 1
    mapping = {}
    for p, c in vc.items():
        top = sorted(c.items(), key=lambda x: -x[1]); tn = top[0][1]; run = top[1][1] if len(top) > 1 else 0
        if tn >= 5 and tn - run >= 0.5 * tn:
            mapping[p] = top[0][0]
    idx = np.nonzero(sel)[0]
    keep_tp = set()                                  # (t, p) kept by the strict filter
    for i in idx:
        p = int(E["pp"][i]); m = mapping.get(p)
        if m is not None and m in E["pg"][i]:
            keep_tp.add((int(E["pt"][i]), p))
    tab_s = defaultdict(int)
    for t, g, p in P:
        if (int(t), int(p)) in keep_tp:
            tab_s[(g, p)] += 1
    strict = (idtp(tab_s), n_gt, len(keep_tp))
    return plain, strict


def f1(x):
    tp, ng, npr = x
    return dict(IDF1=2 * tp / (ng + npr) if ng + npr else float("nan"), IDP=tp / npr if npr else float("nan"), IDR=tp / ng if ng else float("nan"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--clips", nargs="*", default=["tbbt/s01e04_full", "tbbt/s01e06_full"])
    ap.add_argument("--rows", nargs="*", default=[r[0] for r in ROWS]); ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--n-horizons", type=int, default=40); ap.add_argument("--tag", default="window_idf1"); a = ap.parse_args()
    out_dir = work_dir("figs"); os.makedirs(out_dir, exist_ok=True); runs = work_dir("runs")
    cache = os.path.join(out_dir, f"{a.tag}_events.npz.d"); os.makedirs(cache, exist_ok=True)
    import cv2, pickle
    res = defaultdict(lambda: defaultdict(list)); checks = []
    meta = {}
    for clip in a.clips:                             # one horizon grid in SECONDS shared by all episodes (up to the shortest one)
        src, gt_pkl, _ = resolve(clip)
        meta[clip] = (a.fps or cv2.VideoCapture(src).get(cv2.CAP_PROP_FPS) or 24.0, len(et._load_gt(gt_pkl)))
    Hs = np.geomspace(10.0, min(T / f for f, T in meta.values()), a.n_horizons)
    for clip in a.clips:
        src, gt_pkl, mode = resolve(clip); pname = pred_name(src)
        fps, T = meta[clip]
        gt = et._load_gt(gt_pkl)
        H = [min(T, int(round(h * fps))) for h in Hs]
        for r in a.rows:
            cf = os.path.join(cache, f"{r}__{clip.replace('/', '__')}.pkl")
            if os.path.isfile(cf):
                E = pickle.load(open(cf, "rb"))
            else:
                pred = et._load_pred(os.path.join(runs, r, clip, "results", pname))
                E = events(gt, pred); del pred; pickle.dump(E, open(cf, "wb"))
            full = window(E, 0, T); ev = json.load(open(os.path.join(runs, r, clip, "eval.json")))
            checks.append(f"{r:12s} {clip}: whole-episode window strict {f1(full[1])['IDF1']:.4f} (eval.json {ev['IDF1_strict']:.4f}), plain {f1(full[0])['IDF1']:.4f} (eval.json {ev['IDF1']:.4f})")
            print(checks[-1], flush=True)
            for L in H:  # noqa
                stride = max(int(fps), L // 8); starts = range(0, max(1, T - L + 1), stride)
                vals = [window(E, s, s + L) for s in starts]
                vals = [(f1(p), f1(q)) for p, q in vals]
                res[r][round(float(Hs[H.index(L)]), 3)].append(dict(
                    plain=float(np.nanmean([v[0]["IDF1"] for v in vals])), strict=float(np.nanmean([v[1]["IDF1"] for v in vals])),
                    IDP_strict=float(np.nanmean([v[1]["IDP"] for v in vals])), IDR_strict=float(np.nanmean([v[1]["IDR"] for v in vals])),
                    n_windows=len(vals), clip=clip, L_frames=int(L)))
    # average episodes per horizon (horizons are per-episode; bin to seconds)
    summary = {}
    for r in a.rows:
        secs = sorted(res[r]); summary[r] = {k: [] for k in ("sec", "strict", "plain", "IDP_strict", "IDR_strict")}
        for s in secs:
            L = res[r][s]; summary[r]["sec"].append(s)
            for k in ("strict", "plain", "IDP_strict", "IDR_strict"):
                summary[r][k].append(float(np.mean([x[k] for x in L])))
    json.dump(dict(summary=summary, checks=checks, clips=a.clips), open(os.path.join(out_dir, f"{a.tag}.json"), "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for r, lab, col, ls, lw in ROWS:
        if r in summary:
            x = np.array(summary[r]["sec"]) / 60.0
            ax.plot(x, summary[r]["strict"], ls, color=col, lw=lw, label=lab, zorder=3 if r == "ours" else 2)
    ax.set_xscale("log"); ax.set_xlabel("evaluation window [min] (windows of the full-episode runs)")
    ax.set_xticks([0.25, 0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(["0.25", "0.5", "1", "2", "5", "10", "20"])
    ax.set_ylabel("IDF1 (labelled characters)"); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
    ax.set_title(f"IDF1 vs. time horizon -- TBBT ({len(a.clips)} full episodes, windows averaged)")
    ax.legend(fontsize=8, loc="lower left", ncol=2, framealpha=0.9); fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{a.tag}.{ext}"), dpi=200)
    print("wrote", os.path.join(out_dir, f"{a.tag}.png"))


if __name__ == "__main__":
    main()
