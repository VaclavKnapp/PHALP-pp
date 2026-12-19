#!/usr/bin/env python
"""Paper tables (strict protocol) and figures from the finished runs of eval.run_benchmark.
    python -m eval.paper_figures   ->  $PHALPPP_WORK/reports/paper/*.{pdf,png} + PAPER_TABLES.{md,json}
Needs: the rows below on bench_paper, bench_titanic80, bench_pt21 and the ablation rows on abl_tbbt (eval.run_benchmark), and
$PHALPPP_WORK/figs/window_idf1.json from `python -m eval.horizon` for the time-horizon figure.
Titanic = rule B (per-clip mean over clips with >= 50 labelled boxes, same clips for every tracker).
95% CIs: percentile bootstrap over clips (2000 resamples, seed 0); ablation deltas are paired (same clips resampled)."""
import argparse, json, math, os, re
import sys
from eval.datasets import load_splits, resolve
from eval.metrics import _load_gt
from phalppp.paths import work_dir
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

if __name__ == "__main__":      # no options; --help prints the description above
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
RUNS = work_dir("runs"); OUT = work_dir("reports", "paper"); os.makedirs(OUT, exist_ok=True)
SPL = load_splits()
ROWS = [("ours", "PHALP++ (ours)", "#d62728"), ("noarmem", "PHALP++ w/o memory model", "#ff9896"), ("face", "PHALP + face cue", "#9467bd"),
        ("vanilla", "PHALP", "#8c564b"), ("motip", "MOTIP", "#1f77b4"), ("memotr", "MeMOTR", "#2ca02c"), ("sambamotr", "SambaMOTR", "#17becf"),
        ("sam3_gtinit", "SAM 3 (GT-prompted oracle)", "#7f7f7f")]
LAB = {r: l for r, l, _ in ROWS}; COL = {r: c for r, _, c in ROWS}
ABL = [("abl_noappe3d", "w/o 3D appearance"), ("abl_nopose", "w/o 3D pose"), ("abl_noloc", "w/o location"), ("abl_nonear", "w/o nearness"),
       ("abl_memnoface", "memory w/o face"), ("abl_memnoappe", "memory w/o appearance")]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
                     "legend.frameon": False, "savefig.dpi": 220, "font.family": "DejaVu Sans"})
rng = np.random.default_rng(0); B = 2000


def per_clip(row, clip):
    try:
        e = json.load(open(f"{RUNS}/{row}/{clip}/eval.json"))
    except FileNotFoundError:
        return None
    f = e["IDF1_strict"]
    return None if f is None or math.isnan(f) else dict(IDF1=f, IDP=e["IDP_strict"], IDR=e["IDR_strict"], IDs=e.get("IDs_strict", 0))


def fam(c):
    p = c.split("/")[0]
    return "Hannah" if p in ("01min", "02min", "05min", "10min", "hannahfull") else {"tbbt": "TBBT", "dancetrack": "DanceTrack", "movienet": "Titanic", "pt21": "PoseTrack21"}[p]


NB = {c: sum(len(v[1]) for v in _load_gt(resolve(c)[1]).values()) for c in SPL["bench_titanic80"]}   # labelled boxes per Titanic clip
DS = {"TBBT": [c for c in SPL["bench_paper"] if fam(c) == "TBBT"], "Hannah": [c for c in SPL["bench_paper"] if fam(c) == "Hannah"],
      "DanceTrack": [c for c in SPL["bench_paper"] if fam(c) == "DanceTrack"], "PoseTrack21": SPL["bench_pt21"],
      "Titanic": [c for c in SPL["bench_titanic80"] if NB.get(c, 0) >= 50]}
DATA = {(r, c): per_clip(r, c) for r, _, _ in ROWS for cl in DS.values() for c in cl}
for a, _ in ABL:
    for c in SPL["abl_tbbt"]:
        DATA[(a, c)] = per_clip(a, c)
for c in SPL["abl_tbbt"]:
    DATA[("ours", c)] = per_clip("ours", c)


def clips_ok(rows, clips):                     # clips scored for every row (same clips for all trackers); sorted -> bootstrap independent of split order
    return sorted(c for c in clips if all(DATA.get((r, c)) for r in rows))


def stat(row, clips, k="IDF1"):
    v = np.array([DATA[(row, c)][k] for c in clips], float); v = v[~np.isnan(v)]
    bs = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(v)


ALLR = [r for r, _, _ in ROWS]; T = {"datasets": {}, "ablation": {}}
for d, cl in DS.items():
    cs = clips_ok(ALLR, cl); T["datasets"][d] = {"n": len(cs)}
    for r in ALLR:
        T["datasets"][d][r] = dict(IDF1=stat(r, cs), IDP=stat(r, cs, "IDP"), IDR=stat(r, cs, "IDR"), IDs=int(sum(DATA[(r, c)]["IDs"] for c in cs)))

# ---------------------------------------------------------------- Fig 1: overview bars
fig, ax = plt.subplots(figsize=(7.2, 2.9)); dsn = list(DS); w = 0.85 / len(ROWS)
for i, (r, l, col) in enumerate(ROWS):
    m = [T["datasets"][d][r]["IDF1"] for d in dsn]; x = np.arange(len(dsn)) + (i - len(ROWS) / 2 + 0.5) * w
    ax.bar(x, [v[0] for v in m], w, color=col, label=l, hatch="//" if r == "sam3_gtinit" else None, edgecolor="white" if r != "sam3_gtinit" else "#444", lw=0.3)
    ax.errorbar(x, [v[0] for v in m], yerr=[[v[0] - v[1] for v in m], [v[2] - v[0] for v in m]], fmt="none", ecolor="#222", lw=0.6, capsize=1.2)
ax.set_xticks(range(len(dsn))); ax.set_xticklabels([f"{d}\n(n={T['datasets'][d]['n']})" for d in dsn]); ax.set_ylabel("strict IDF1"); ax.set_ylim(0, 1)
ax.grid(axis="x", visible=False); ax.legend(ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.22))
fig.tight_layout(); [fig.savefig(f"{OUT}/fig1_overview.{e}", bbox_inches="tight") for e in ("pdf", "png")]; plt.close(fig)

# ---------------------------------------------------------------- Fig 2: continuous horizon (TBBT full episodes)
if not os.path.isfile(work_dir("figs", "window_idf1.json")):
    sys.exit(f"{work_dir('figs', 'window_idf1.json')} not found: run `python -m eval.horizon` first (time-horizon figure)")
W = json.load(open(work_dir("figs", "window_idf1.json")))["summary"]
fig, ax = plt.subplots(figsize=(4.6, 3.2))
for r, l, col in ROWS[::-1]:
    s = np.array(W[r]["sec"]) / 60
    ax.plot(s, W[r]["strict"], color=col, lw=2.6 if r == "ours" else 1.4, ls="--" if r == "sam3_gtinit" else "-",
            label=("SAM 3 (GT-prompted once, oracle)" if r == "sam3_gtinit" else l), zorder=5 if r == "ours" else 2)
ax.set_xscale("log"); ax.set_xticks([0.25, 0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(["0.25", "0.5", "1", "2", "5", "10", "20"])
ax.set_ylim(0, 1); ax.set_xlabel("evaluation window [min]"); ax.set_ylabel("strict IDF1")
h, l = ax.get_legend_handles_labels(); ax.legend(h[::-1], l[::-1], fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
fig.tight_layout(); [fig.savefig(f"{OUT}/fig2_horizon_tbbt.{e}", bbox_inches="tight") for e in ("pdf", "png")]; plt.close(fig)

# ---------------------------------------------------------------- Fig 3: separately-run clips by length (Hannah + TBBT)
def minutes(c):
    if c.startswith("tbbt/"):
        n = c.split("/")[1]; return 20 if n.endswith("_full") else 5 if "_w05_" in n else 2 if "_w02_" in n else 3    # <ep>_mNN: 3-min clips
    m = re.match(r"hannahfull/bench(\d+)_", c) or re.match(r"(\d+)min/", c)
    return int(m.group(1)) if m else None
_lc = clips_ok(ALLR, [c for c in SPL["bench_paper"] if minutes(c)]); _bins = sorted({minutes(c) for c in _lc})
L = {"bins_min": _bins, "n_clips": [sum(minutes(c) == b for c in _lc) for b in _bins],
     "strict_idf1": {r: [float(np.mean([DATA[(r, c)]["IDF1"] for c in _lc if minutes(c) == b])) for b in _bins] for r in ALLR}}
fig, ax = plt.subplots(figsize=(4.6, 3.2)); xb = L["bins_min"]
for r, l, col in ROWS[::-1]:
    ax.plot(xb, L["strict_idf1"][r], color=col, lw=2.6 if r == "ours" else 1.4, ls="--" if r == "sam3_gtinit" else "-", marker="o", ms=4 if r == "ours" else 3, label=l, zorder=5 if r == "ours" else 2)
ax.set_xscale("log"); ax.set_xticks(xb); ax.set_xticklabels([f"{b}\n(n={n})" for b, n in zip(xb, L["n_clips"])]); ax.minorticks_off()
ax.set_ylim(0, 1); ax.set_xlabel("clip length [min] (each clip a separate run)"); ax.set_ylabel("strict IDF1")
h, l = ax.get_legend_handles_labels(); ax.legend(h[::-1], l[::-1], fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=2)
fig.tight_layout(); [fig.savefig(f"{OUT}/fig3_cliplength.{e}", bbox_inches="tight") for e in ("pdf", "png")]; plt.close(fig)

# ---------------------------------------------------------------- Fig 4: ablation deltas (paired bootstrap)
ab = sorted(SPL["abl_tbbt"]); groups = [("32 short clips (2-5 min)", [c for c in ab if not c.endswith("_full")]), ("2 full episodes (~20 min)", [c for c in ab if c.endswith("_full")])]
T["ablation"]["full"] = {g: stat("ours", cl) for g, cl in groups}
for a, l in ABL:
    T["ablation"][a] = {}
    for g, cl in groups:
        d = np.array([DATA[(a, c)]["IDF1"] - DATA[("ours", c)]["IDF1"] for c in cl])
        bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
        T["ablation"][a][g] = dict(abs=stat(a, cl), delta=(float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))),
                                   IDP=stat(a, cl, "IDP"), IDR=stat(a, cl, "IDR"), wins=int((d > 0).sum()), n=len(d))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
for ax, (g, cl) in zip(axs, groups):
    y = np.arange(len(ABL))[::-1]
    for yi, (a, l) in zip(y, ABL):
        m, lo, hi = T["ablation"][a][g]["delta"]; mem = a.startswith("abl_mem")
        ax.barh(yi, m, color="#d62728" if mem else "#1f77b4", alpha=0.85, height=0.6)
        if g.startswith("32"):
            ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="none", ecolor="#222", lw=0.8, capsize=2)
    ax.axvline(0, color="#222", lw=0.8); ax.set_yticks(y); ax.set_yticklabels([l for _, l in ABL]); ax.grid(axis="y", visible=False)
    f0 = T["ablation"]["full"][g][0]; ax.set_title(f"{g}: full model {f0:.3f}", fontsize=8.5); ax.set_xlabel("Δ strict IDF1 vs. full PHALP++")
fig.legend(handles=[Line2D([], [], color="#1f77b4", lw=6, label="association cue removed"), Line2D([], [], color="#d62728", lw=6, label="memory-bank cue removed"), Line2D([], [], color="#222", lw=0.8, marker="|", label="paired 95% bootstrap CI (short clips; n=2 episodes: no CI)")], fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.1))
fig.tight_layout(); [fig.savefig(f"{OUT}/fig4_ablation.{e}", bbox_inches="tight") for e in ("pdf", "png")]; plt.close(fig)

# ---------------------------------------------------------------- Fig 5: ID precision vs ID recall
fig, axs = plt.subplots(1, 5, figsize=(9.6, 2.2), sharex=True, sharey=True)
for ax, d in zip(axs, DS):
    for r, l, col in ROWS:
        p, rc = T["datasets"][d][r]["IDP"][0], T["datasets"][d][r]["IDR"][0]
        ax.scatter(rc, p, s=60 if r == "ours" else 26, color=col, marker="*" if r == "ours" else ("D" if r == "sam3_gtinit" else "o"), edgecolor="#222", lw=0.4, zorder=5 if r == "ours" else 3)
    for f in (0.2, 0.4, 0.6, 0.8):                                 # iso-IDF1 curves
        rr = np.linspace(f / (2 - f) + 1e-3, 1, 100); ax.plot(rr, f * rr / (2 * rr - f), color="#bbb", lw=0.6, zorder=1)
        ax.text(1.0, f / (2 - f), f"{f}", fontsize=5.5, color="#999", ha="right", va="bottom")
    ax.set_title(d, fontsize=8.5); ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.set_xlabel("ID recall"); ax.set_aspect("equal")
axs[0].set_ylabel("ID precision")
fig.legend(handles=[Line2D([], [], ls="", marker="*" if r == "ours" else ("D" if r == "sam3_gtinit" else "o"), color=c, mec="#222", ms=8 if r == "ours" else 5, label=l) for r, l, c in ROWS],
           ncol=8, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, 1.1))
fig.tight_layout(); [fig.savefig(f"{OUT}/fig5_precision_recall.{e}", bbox_inches="tight") for e in ("pdf", "png")]; plt.close(fig)

# ---------------------------------------------------------------- Fig 6: Titanic by length (rule B)
tg = {"5": "_bench05_", "10": "_bench10_", "30": "_bench30_"}; T["titanic_len"] = {}
fig, ax = plt.subplots(figsize=(4.6, 3.9))
for r, l, col in ROWS[::-1]:
    ys = []
    for k, pat in tg.items():
        cs = clips_ok(ALLR, [c for c in DS["Titanic"] if pat in c]); s_ = stat(r, cs); ys.append(s_[0]); T["titanic_len"].setdefault(k, {"n": len(cs)})[r] = s_
    ax.plot([5, 10, 30], ys, color=col, lw=2.6 if r == "ours" else 1.4, ls="--" if r == "sam3_gtinit" else "-", marker="o", ms=4 if r == "ours" else 3, label=l, zorder=5 if r == "ours" else 2)
ax.set_xscale("log"); ax.set_xticks([5, 10, 30]); ax.set_xticklabels([f"{k}\n(n={T['titanic_len'][k]['n']})" for k in tg]); ax.minorticks_off()
ax.set_ylim(0, 0.6); ax.set_xlabel("clip length [min] (clips with >= 50 labelled boxes)"); ax.set_ylabel("strict IDF1"); ax.set_title("Titanic (full movie)", fontsize=9)
h, l = ax.get_legend_handles_labels(); ax.legend(h[::-1], l[::-1], fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=2)
fig.tight_layout(); [fig.savefig(f"{OUT}/fig6_titanic.{e}", bbox_inches="tight") for e in ("pdf", "png")]; plt.close(fig)

# ---------------------------------------------------------------- tables
f3 = lambda s: f"{s[0]:.3f}"; ci = lambda s: f"{s[0]:.3f} [{s[1]:.2f}, {s[2]:.2f}]"
M = ["# PHALP++ final results (strict protocol: predictions scored only where the mapped character is labelled)", "",
     "Mean over clips; 95% bootstrap CI over clips in brackets. Same clips for every tracker. Titanic: clips with >= 50 labelled boxes.", "",
     "## Table 1: strict IDF1 per dataset", "", "| tracker | " + " | ".join(f"{d} (n={T['datasets'][d]['n']})" for d in DS) + " |", "|---" * (len(DS) + 1) + "|"]
best = {d: max((T["datasets"][d][r]["IDF1"][0], r) for r in ALLR if r != "sam3_gtinit")[1] for d in DS}
for r in ALLR:
    M.append(f"| {LAB[r]} | " + " | ".join(("**" + ci(T['datasets'][d][r]['IDF1']) + "**") if best[d] == r else ci(T["datasets"][d][r]["IDF1"]) for d in DS) + " |")
M += ["", "## Table 2: ID precision / ID recall / strict ID switches", "", "| tracker | " + " | ".join(f"{d} IDP / IDR / IDs" for d in DS) + " |", "|---" * (len(DS) + 1) + "|"]
for r in ALLR:
    M.append(f"| {LAB[r]} | " + " | ".join(f"{f3(T['datasets'][d][r]['IDP'])} / {f3(T['datasets'][d][r]['IDR'])} / {T['datasets'][d][r]['IDs']}" for d in DS) + " |")
M += ["", "## Table 3: Titanic by clip length (strict IDF1)", "", "| tracker | " + " | ".join(f"{k} min (n={T['titanic_len'][k]['n']})" for k in tg) + " |", "|---|---|---|---|"]
for r in ALLR:
    M.append(f"| {LAB[r]} | " + " | ".join(f3(T["titanic_len"][k][r]) for k in tg) + " |")
M += ["", "## Table 4: ablation on TBBT (strict IDF1 / IDP / IDR; Δ IDF1 vs. full with paired 95% CI; clips better than full)", "",
      "| variant | 32 short clips IDF1 | IDP / IDR | Δ IDF1 [95% CI] | clips better | 2 full episodes IDF1 | Δ |", "|---|---|---|---|---|---|---|"]
g0, g1 = groups[0][0], groups[1][0]
full_s = {g: (stat("ours", cl), stat("ours", cl, "IDP"), stat("ours", cl, "IDR")) for g, cl in groups}
M.append(f"| Full PHALP++ | **{f3(full_s[g0][0])}** | {f3(full_s[g0][1])} / {f3(full_s[g0][2])} | - | - | **{f3(full_s[g1][0])}** | - |")
for a, l in ABL:
    x, y = T["ablation"][a][g0], T["ablation"][a][g1]; dm, lo, hi = x["delta"]
    M.append(f"| {l} | {f3(x['abs'])} | {f3(x['IDP'])} / {f3(x['IDR'])} | {dm:+.3f} [{lo:+.3f}, {hi:+.3f}] | {x['wins']}/{x['n']} | {f3(y['abs'])} | {y['delta'][0]:+.3f} |")
open(f"{OUT}/PAPER_TABLES.md", "w").write("\n".join(M) + "\n"); json.dump(T, open(f"{OUT}/PAPER_TABLES.json", "w"), indent=1)
print("\n".join(M))
