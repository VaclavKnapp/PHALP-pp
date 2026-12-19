#!/usr/bin/env python
"""Long-range identity metrics that HOTA / IDF1 do not expose: re-entry recall after a gap, identity consistency vs. temporal
distance, consistency across shot cuts, fragments per identity.  Companion to trackeval_bridge.py for the paper's long-range tables.

    python -m eval.longrange_metrics --pred <demo_x.pkl> --gt <gt.pkl> [--match-mode iou|iob_gt] [--fps 24]
    python -m eval.longrange_metrics --variant ours --split bench_paper [--clips ...]
        -> $PHALPPP_WORK/longrange/<variant>_<split>.{json,md}; per clip <run_dir>/longrange.json

Definitions (all computed from the per-frame GT<->prediction matching of eval.metrics: Hungarian on the dataset's
criterion, IoU >= 0.5 for box GT, inside-GT ratio >= 0.5 (iob_gt) for the Hannah face / upper-body boxes):
* **re-entry event**: GT identity g is annotated at frame a, absent from the GT until frame b > a + 1 (gap = (b - a) / fps seconds),
  or one or more shot cuts lie between consecutive annotated frames a, b of g (a 'cut' event, whatever the gap).
  p_before = the prediction id matched to g in the last matched annotated frame before the gap (within 10 annotated frames),
  p_after = the first matched prediction id after the gap (within 10 annotated frames).  The event is *scored* when both exist;
  success = same id; a failure is a 'new-born' (p_after never seen before b) or a 'stolen' id (an older track).
  **Re-entry recall@>=g s** = successes / scored events with gap >= g; reported for g in --gaps (default 1, 5, 30 s) and separately for
  events that span a shot cut (cuts come from the 'shot' field PHALP(++) writes per frame; shot_changes = cut detector output).
  The paper's supplement scores every tracker on PHALP++'s cuts and reads the ids at least 8 frames away from a cut, because the
  TBBT labels switch up to 8 frames off the video cut; without that guard the recall is about one point lower (TBBT: 80.5 vs 81.2).
* **identity consistency vs. temporal distance**: for pairs of matched annotated frames of the same GT identity, the fraction with the
  same prediction id, binned by |t_i - t_j| in seconds ([0,1), [1,5), [5,30), [30,120), [120,inf)); up to 20k sampled pairs per identity.
  This is the temporal decomposition of association accuracy (AssA pools all temporal distances).
* **fragments per identity**: distinct prediction ids matched to g (identities with >= 10 annotated frames); **purity** of a prediction
  id: fraction of its matched frames that belong to its majority GT identity.
Sparse GT (AVA keyframes, PersonPath22 5 fps, PoseTrack labelled frames) is handled naturally: gaps are measured between annotated
frames in native frame units / fps, so a 5-fps annotation step (<= 0.25 s) never counts as an absence at g >= 1 s.
"""
import argparse, json, os, re
from collections import Counter, defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment

from phalppp.paths import work_dir
from eval import metrics as E     # installs the numpy._core shim, gives the loaders and the matching criteria
from eval.datasets import clips_of, dataset_of, fps_for, pred_name, resolve

RUNS = work_dir("runs"); OUT_ROOT = work_dir("longrange")
BINS = [(0, 1), (1, 5), (5, 30), (30, 120), (120, float("inf"))]


def _num(k):
    m = re.findall(r"\d+", os.path.splitext(os.path.basename(k))[0]); return int(m[-1]) if m else 0


def load_shots(pred_pkl):
    import joblib
    try:
        return {os.path.basename(str(k)): v.get("shot") for k, v in joblib.load(pred_pkl).items()}
    except Exception:
        return {}


def shot_ids(shots):
    """Shot index per frame number.  PHALP(++) writes ``shot`` = 1 on the first frame of a new shot and 0 elsewhere (a flag,
    not an id), so the shot of a frame is the number of flagged frames up to and including it.  Empty when the tracker wrote
    no shot field (no 'cut' events are scored then)."""
    if not any(v is not None for v in shots.values()):
        return {}
    out, sid = {}, 0
    for k in sorted(shots, key=_num):
        sid += 1 if shots[k] else 0
        out[_num(k)] = sid
    return out


def match_frames(gt, pred, mode, th):
    """-> {gt_id: [(frame_num, pred_id or None), ...] sorted}, {pred_id: Counter(gt_id)}, first-seen frame per pred id."""
    per_gt = defaultdict(list); purity = defaultdict(Counter); first_seen = {}
    for k in sorted(set(gt) | set(pred), key=_num):
        t = _num(k)
        for pid in pred.get(k, (None, []))[1]:
            first_seen.setdefault(int(pid), t)
        if k not in gt:
            continue
        gt_bb, gt_ids = gt[k]; pr_bb, pr_ids = pred.get(k, (np.zeros((0, 4)), []))
        assigned = {}
        if len(gt_bb) and len(pr_bb):
            d = E._distance_matrix(gt_bb, pr_bb, mode=mode, match_th=th)
            cost = np.where(np.isnan(d), 1e6, d)
            r, c = linear_sum_assignment(cost)
            for i, j in zip(r, c):
                if cost[i, j] < 1e5:
                    assigned[i] = int(pr_ids[j])
        for i, g in enumerate(gt_ids):
            p = assigned.get(i); per_gt[int(g)].append((t, p))
            if p is not None:
                purity[p][int(g)] += 1
    return per_gt, purity, first_seen


def analyse(gt, pred, mode, th, fps, shots, gaps=(1.0, 5.0, 30.0), rng=np.random.default_rng(0)):
    per_gt, purity, first_seen = match_frames(gt, pred, mode, th)
    shot_at = shot_ids(shots)                             # shot index per frame number (from the prediction pkl)
    events = []
    for g, seq in per_gt.items():
        seq.sort(key=lambda x: x[0])
        for i in range(1, len(seq)):
            a, b = seq[i - 1][0], seq[i][0]
            cut = bool(shot_at) and a in shot_at and b in shot_at and shot_at[a] != shot_at[b]
            if b - a <= 1 and not cut:               # an event = an absence from the GT, or a shot cut with the person on both sides
                continue
            before = next((p for _, p in reversed(seq[max(0, i - 10):i]) if p is not None), None)
            after = next((p for _, p in seq[i:i + 10] if p is not None), None)
            ev = dict(gt=g, gap_s=(b - a) / fps, cut=cut, scored=before is not None and after is not None)
            if ev["scored"]:
                ev["ok"] = before == after
                ev["kind"] = "ok" if ev["ok"] else ("newborn" if first_seen.get(after, -1) >= b else "stolen")
            events.append(ev)
    out = {"events": len(events), "scored": sum(e["scored"] for e in events), "reentry": {}}
    for g in list(gaps) + ["cut"]:
        sel = [e for e in events if e["scored"] and ((e["cut"]) if g == "cut" else (e["gap_s"] >= g))]
        ok = sum(e["ok"] for e in sel)
        out["reentry"][f"cut" if g == "cut" else f">={g:g}s"] = dict(n=len(sel), ok=ok, recall=(ok / len(sel)) if sel else None,
                                                                   newborn=sum(e.get("kind") == "newborn" for e in sel), stolen=sum(e.get("kind") == "stolen" for e in sel))
    # identity consistency vs temporal distance
    same = np.zeros(len(BINS)); tot = np.zeros(len(BINS))
    for g, seq in per_gt.items():
        m = [(t, p) for t, p in seq if p is not None]
        if len(m) < 2:
            continue
        n = len(m); npairs = n * (n - 1) // 2
        if npairs <= 20000:
            ii, jj = np.triu_indices(n, 1)
        else:
            ii = rng.integers(0, n, 20000); jj = rng.integers(0, n, 20000); keep = ii != jj; ii, jj = ii[keep], jj[keep]
        t = np.array([x[0] for x in m]); p = np.array([x[1] for x in m])
        dt = np.abs(t[ii] - t[jj]) / fps; eq = p[ii] == p[jj]
        for bi, (lo, hi) in enumerate(BINS):
            sel = (dt >= lo) & (dt < hi); same[bi] += eq[sel].sum(); tot[bi] += sel.sum()
    out["consistency"] = {f"[{lo:g},{hi:g})": dict(pairs=int(tot[i]), same=(float(same[i] / tot[i]) if tot[i] else None)) for i, (lo, hi) in enumerate(BINS)}
    frag = [len({p for _, p in seq if p is not None}) for g, seq in per_gt.items() if len(seq) >= 10]
    pur = [c.most_common(1)[0][1] / sum(c.values()) for c in purity.values() if sum(c.values()) >= 10]
    out["fragments_per_identity"] = float(np.mean(frag)) if frag else None
    out["identities"] = len(per_gt); out["pred_ids_matched"] = len(purity)
    out["purity_mean"] = float(np.mean(pur)) if pur else None; out["purity_lt_0.8"] = int(sum(p < 0.8 for p in pur))
    out["_events"] = events
    return out


def combine(results):
    """Pool events / pair counts across clips (the counts, not the means)."""
    ev = [e for r in results for e in r["_events"]]
    out = {"clips": len(results), "events": len(ev), "scored": sum(e["scored"] for e in ev), "reentry": {}}
    for key in results[0]["reentry"]:
        if key == "cut":
            sel = [e for e in ev if e["scored"] and e["cut"]]
        else:
            g = float(key[2:-1]); sel = [e for e in ev if e["scored"] and e["gap_s"] >= g]
        ok = sum(e["ok"] for e in sel)
        out["reentry"][key] = dict(n=len(sel), ok=ok, recall=(ok / len(sel)) if sel else None, newborn=sum(e.get("kind") == "newborn" for e in sel), stolen=sum(e.get("kind") == "stolen" for e in sel))
    out["consistency"] = {}
    for b in results[0]["consistency"]:
        pairs = sum(r["consistency"][b]["pairs"] for r in results)
        same = sum(r["consistency"][b]["pairs"] * (r["consistency"][b]["same"] or 0) for r in results)
        out["consistency"][b] = dict(pairs=pairs, same=(same / pairs) if pairs else None)
    f = [r["fragments_per_identity"] for r in results if r["fragments_per_identity"] is not None]
    out["fragments_per_identity"] = float(np.mean(f)) if f else None
    p = [r["purity_mean"] for r in results if r["purity_mean"] is not None]; out["purity_mean"] = float(np.mean(p)) if p else None
    return out


def fmt(name, r):
    re_ = " | ".join(f"{v['recall']*100:.1f} ({v['ok']}/{v['n']})" if v["recall"] is not None else f"- (0)" for v in r["reentry"].values())
    co = " | ".join(f"{v['same']*100:.1f}" if v["same"] is not None else "-" for v in r["consistency"].values())
    fr = f"{r['fragments_per_identity']:.2f}" if r["fragments_per_identity"] is not None else "-"
    pu = f"{r['purity_mean']*100:.1f}" if r["purity_mean"] is not None else "-"
    return f"| {name} | {re_} | {co} | {fr} | {pu} |"


def header(r):
    return ("| clip | " + " | ".join(f"re-entry recall {k}" for k in r["reentry"]) + " | " + " | ".join(f"consistency {b} s" for b in r["consistency"])
            + " | fragments / id | purity % |\n|---|" + "---:|" * (len(r["reentry"]) + len(r["consistency"]) + 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pred"); ap.add_argument("--gt"); ap.add_argument("--match-mode", default="iou", choices=("iou", "iob_gt", "iob_min", "iob_head")); ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--fps", type=float, default=None); ap.add_argument("--gaps", default="1,5,30"); ap.add_argument("--json", action="store_true")
    ap.add_argument("--variant"); ap.add_argument("--split"); ap.add_argument("--clips", nargs="*")
    args = ap.parse_args(); gaps = tuple(float(x) for x in args.gaps.split(","))
    if args.pred:
        r = analyse(E._load_gt(args.gt), E._load_pred(args.pred), args.match_mode, args.iou, args.fps or 24.0, load_shots(args.pred), gaps)
        r.pop("_events"); print(json.dumps(r, indent=2) if args.json else header(r) + "\n" + fmt(os.path.basename(args.pred), r)); return
    clips = args.clips or clips_of(args.split)
    by_ds = defaultdict(list); lines = []
    for clip in clips:
        src, gt_pkl, mode = resolve(clip); pred_pkl = os.path.join(RUNS, args.variant, clip, "results", pred_name(src))
        if not os.path.isfile(pred_pkl):
            print(f"  skip {clip}: no prediction"); continue
        r = analyse(E._load_gt(gt_pkl), E._load_pred(pred_pkl), mode, args.iou, fps_for(clip), load_shots(pred_pkl), gaps)
        json.dump({k: v for k, v in r.items() if k != "_events"}, open(os.path.join(RUNS, args.variant, clip, "longrange.json"), "w"), indent=2)
        by_ds[dataset_of(clip)].append((clip, r))
    if not by_ds:
        return
    os.makedirs(OUT_ROOT, exist_ok=True); summary = {}
    for ds, items in by_ds.items():
        comb = combine([r for _, r in items]); summary[ds] = {"clips": {c: {k: v for k, v in r.items() if k != "_events"} for c, r in items}, "combined": comb}
        lines.append(f"### {ds} ({args.variant}, {args.split})\n" + header(comb) + "\n" + "\n".join(fmt(c, r) for c, r in items) + "\n" + fmt("**COMBINED**", comb))
    text = "\n\n".join(lines); print(text)
    json.dump(summary, open(os.path.join(OUT_ROOT, f"{args.variant}_{args.split}.json"), "w"), indent=2)
    open(os.path.join(OUT_ROOT, f"{args.variant}_{args.split}.md"), "w").write(text + "\n")


if __name__ == "__main__":
    main()
