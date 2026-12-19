#!/usr/bin/env python
"""Benchmark report (read-only on finished runs): IDF1 and ID switches first, every other metric kept.

    python -m eval.report --split bench_paper --variants ours noarmem face vanilla memotr sambamotr motip sam3_gtinit [--names ...]
      -> $PHALPPP_WORK/reports/report_<split>.md  +  .csv (one row per variant x family, all metrics)

Per dataset family, over the clips EVERY listed variant finished (same clips for all rows):
  IDF1 / MOTA / Prec / Recall   frame-weighted mean of the per-clip values (eval.metrics; iob_gt on Hannah, IoU elsewhere); clips on
                                which a metric is undefined (no labelled box) are left out of its mean
  IDs / FP / FN                 summed over clips; IDs/1k frames normalises for length
  *_strict                      GT-only strict versions (headline on the sparsely labelled long-range families Hannah, TBBT)
  HOTA / DetA / AssA            mean of the per-clip TrackEval values (trackeval.json, where trackeval_bridge.py ran)
  long-range                    $PHALPPP_WORK/longrange/<variant>_<split>.json (eval.longrange_metrics): re-entry recall >= 5 s / >= 30 s / across cuts,
                                identity consistency over [30, 120) s, fragments per identity, purity
"""
import argparse, csv, json, os
from collections import defaultdict
import numpy as np

from phalppp.paths import work_dir
from eval.datasets import clips_of, family as fam

RUNS = work_dir("runs")
LONG = ("hannah", "tbbt", "movienet")
ORDER = ["hannah", "tbbt", "movienet", "chirla", "personpath", "dancetrack", "sportsmot", "mot", "posetrack", "pt21", "ava"]


def jload(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0]); ap.add_argument("--split", default="bench_paper"); ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--names", nargs="*"); ap.add_argument("--out", default=None); a = ap.parse_args()
    names = dict(zip(a.variants, a.names)) if a.names and len(a.names) == len(a.variants) else {v: v for v in a.variants}
    clips = clips_of(a.split)
    E = {v: {c: jload(os.path.join(RUNS, v, c, "eval.json")) for c in clips} for v in a.variants}
    T = {v: {c: jload(os.path.join(RUNS, v, c, "trackeval.json")) for c in clips} for v in a.variants}
    common = [c for c in clips if all(E[v][c] and E[v][c].get("IDF1") is not None for v in a.variants)]
    by = defaultdict(list)
    for c in common:
        by[fam(c)].append(c)
    rows = []
    for v in a.variants:
        lr = jload(work_dir("longrange", f"{v}_{a.split}.json")) or {}
        for f in [x for x in ORDER if x in by] + sorted(set(by) - set(ORDER)):
            cs = by[f]; w = np.array([E[v][c]["frames"] for c in cs], float); W = w.sum()
            def wm(k):              # a clip without labelled boxes has NaN metrics: it is left out of the mean
                x = np.array([E[v][c].get(k) or 0.0 for c in cs], float); ok = ~np.isnan(x)
                return float((x[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else float("nan")
            sm = lambda k: int(np.sum([E[v][c].get(k) or 0 for c in cs]))
            r = dict(variant=names[v], family=f, clips=len(cs), frames=int(W),
                     IDF1=wm("IDF1"), IDs=sm("IDs"), IDs_per_1k=1000.0 * sm("IDs") / W, MOTA=wm("MOTA"), Prec=wm("Prec"), Recall=wm("Recall"), FP=sm("FP"), FN=sm("FN"),
                     IDF1_strict=wm("IDF1_strict"), IDs_strict=sm("IDs_strict"), MOTA_strict=wm("MOTA_strict"))
            te = [T[v][c] for c in cs if T[v][c]]
            for k in ("HOTA", "DetA", "AssA"):
                r[k] = float(np.mean([t[k] for t in te])) if te else None
            comb = (lr.get(f) or lr.get({"mot": "mot17h"}.get(f, f)) or {}).get("combined") or {}
            re_ = comb.get("reentry", {}); cons = comb.get("consistency", {})
            r.update(reentry_5s=(re_.get(">=5s") or {}).get("recall"), reentry_30s=(re_.get(">=30s") or {}).get("recall"), reentry_cut=(re_.get("cut") or {}).get("recall"),
                     consistency_30_120=(cons.get("[30,120)") or {}).get("same"), fragments_per_id=comb.get("fragments_per_identity"), purity=comb.get("purity_mean"))
            rows.append(r)
    out = a.out or work_dir("reports", f"report_{a.split}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    fmt = lambda x, p=3: "-" if x is None else (f"{x:.{p}f}" if isinstance(x, float) else str(x))
    R = defaultdict(dict)
    for r in rows:
        R[r["family"]][r["variant"]] = r
    V = [names[v] for v in a.variants]; fams = [f for f in ORDER if f in R] + sorted(set(R) - set(ORDER))
    L = [f"# Benchmark report: {a.split} ({len(common)}/{len(clips)} clips finished by every row)\n",
         "IDF1 and ID switches lead; Hannah / TBBT / Titanic use the strict GT-only metrics (sparse labels: named characters only).\n",
         "\n## 1. Long-range: strict IDF1 / strict ID switches\n", "| tracker | " + " | ".join(f"{f} IDF1 | {f} IDs" for f in fams if f in LONG) + " |",
         "|---|" + "---:|---:|" * sum(f in LONG for f in fams)]
    for v in V:
        L.append(f"| {v} | " + " | ".join(f"{fmt(R[f][v]['IDF1_strict'])} | {R[f][v]['IDs_strict']}" for f in fams if f in LONG) + " |")
    L += ["\n## 2. All families: IDF1 / IDs (IDs per 1k frames)\n", "| tracker | " + " | ".join(fams) + " |", "|---|" + "---:|" * len(fams)]
    for v in V:
        L.append(f"| {v} | " + " | ".join(f"{fmt(R[f][v]['IDF1'])} / {R[f][v]['IDs']} ({R[f][v]['IDs_per_1k']:.1f})" for f in fams) + " |")
    L += ["\n## 3. Long-range metrics (Hannah, TBBT, Titanic)\n", "| tracker | family | re-entry >= 5 s | >= 30 s | across cuts | consistency 30-120 s | fragments / id | purity |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for v in V:
        for f in fams:
            if f in LONG:
                r = R[f][v]; L.append(f"| {v} | {f} | {fmt(r['reentry_5s'])} | {fmt(r['reentry_30s'])} | {fmt(r['reentry_cut'])} | {fmt(r['consistency_30_120'])} | {fmt(r['fragments_per_id'], 2)} | {fmt(r['purity'])} |")
    L += ["\n## 4. Every metric per family\n"]
    for f in fams:
        L += [f"\n### {f} ({R[f][V[0]]['clips']} clips, {R[f][V[0]]['frames']} frames)\n",
              "| tracker | IDF1 | IDs | IDs/1k | MOTA | Prec | Recall | FP | FN | HOTA | DetA | AssA | strict IDF1 | strict IDs | strict MOTA |",
              "|---|" + "---:|" * 14]
        for v in V:
            r = R[f][v]
            L.append(f"| {v} | {fmt(r['IDF1'])} | {r['IDs']} | {r['IDs_per_1k']:.1f} | {fmt(r['MOTA'])} | {fmt(r['Prec'])} | {fmt(r['Recall'])} | {r['FP']} | {r['FN']} | "
                     f"{fmt(r['HOTA'], 1)} | {fmt(r['DetA'], 1)} | {fmt(r['AssA'], 1)} | {fmt(r['IDF1_strict'])} | {r['IDs_strict']} | {fmt(r['MOTA_strict'])} |")
    open(out + ".md", "w").write("\n".join(L) + "\n"); print("\n".join(L[:12])); print("wrote", out + ".md", out + ".csv")


if __name__ == "__main__":
    main()
