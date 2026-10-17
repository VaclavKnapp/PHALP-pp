#!/usr/bin/env python
"""Supplementary figures + data for the memory reader (bank_attn) from a held-out (leave-one-dataset-out) run of
training.train_armem with --curves (curves.json, oof_scores.npz in --cv):
    python -m training.plot_curves --cv $PHALPPP_WORK/armem/final_cv   ->  <cv>/supp/armem_*.{pdf,png} + armem_*.csv
Training curves, ROC / precision-recall, AUC by situation and held-out dataset, decision-level top-1 accuracy and link
precision / recall, score histograms. Only pairs that were actually held out are scored (same pairs for every method)."""
import argparse, csv, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

from phalppp.paths import work_dir
_ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); _ap.add_argument("--cv", default=work_dir("armem", "final_cv")); _ap.add_argument("--out", default=None)
_a = _ap.parse_args(); CV = _a.cv; OUT = _a.out or os.path.join(CV, "supp"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
                     "legend.frameon": False, "savefig.dpi": 220})
M = {"bank_attn": ("memory reader (bank_attn)", "#d62728"), "rule": ("hand-set rule", "#1f77b4"), "face_max": ("max face similarity", "#9467bd")}
FOLD = {"chirla": "CHIRLA", "hannah": "Hannah", "personpath": "PersonPath", "tbbt": "TBBT"}
save = lambda fig, n: [fig.savefig(f"{OUT}/{n}.{e}", bbox_inches="tight") for e in ("pdf", "png")] and plt.close(fig)

# ---------------- training curves
C = json.load(open(f"{CV}/curves.json"))
with open(f"{OUT}/armem_training_curves.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["heldout_dataset", "epoch", "train_loss_running", "train_loss", "train_auc", "heldout_loss", "heldout_auc", "heldout_ap"])
    for c in C:
        for e in c["epochs"]:
            w.writerow([c["fold"], e["epoch"], e["train_loss_running"], e["train_loss"], e["train_auc"], e["heldout_loss"], e["heldout_auc"], e["heldout_ap"]])
fig, axs = plt.subplots(2, len(C), figsize=(2.3 * len(C), 4.0), sharex=True, squeeze=False)
for j, c in enumerate(C):
    ep = [e["epoch"] for e in c["epochs"]]
    a = axs[0, j]; a.plot(ep, [e["train_loss"] for e in c["epochs"]], color="#444", label="training clips")
    a.plot(ep, [e["heldout_loss"] for e in c["epochs"]], color="#d62728", label="held-out dataset"); a.set_title(f"held out: {FOLD.get(c['fold'], c['fold'])}", fontsize=8.5)
    b = axs[1, j]; b.plot(ep, [e["train_auc"] for e in c["epochs"]], color="#444"); b.plot(ep, [e["heldout_auc"] for e in c["epochs"]], color="#d62728")
    b.set_xlabel("epoch"); b.set_ylim(0.5, 1.0)
axs[0, 0].set_ylabel("decision cross-entropy"); axs[1, 0].set_ylabel("pair AUC"); axs[0, 0].legend(fontsize=7)
fig.tight_layout(); save(fig, "armem_training_curves")

# ---------------- out-of-fold performance curves
Z = np.load(f"{CV}/oof_scores.npz", allow_pickle=False)
dec_ok = np.isin(Z["pair_dec"], Z["eval_dec"]) & (Z["y"] >= 0) & (Z["fold"] != "")
y = Z["y"][dec_ok]; S = {k: Z[f"score_{k}"][dec_ok] for k in M}; bucket = Z["bucket"][dec_ok]; fold = Z["fold"][dec_ok]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.2))
rows = []
for k, (lab, col) in M.items():
    fpr, tpr, _ = roc_curve(y, S[k]); pr, rc, _ = precision_recall_curve(y, S[k]); auc, ap = roc_auc_score(y, S[k]), average_precision_score(y, S[k])
    a.plot(fpr, tpr, color=col, lw=2 if k == "bank_attn" else 1.3, label=f"{lab} (AUC {auc:.3f})"); b.plot(rc, pr, color=col, lw=2 if k == "bank_attn" else 1.3, label=f"{lab} (AP {ap:.3f})")
    for g in [None] + sorted(set(fold)):
        mk = np.ones(len(y), bool) if g is None else fold == g
        rows.append(dict(model=k, heldout="pooled" if g is None else g, n=int(mk.sum()), pos=int((y[mk] == 1).sum()), auc=roc_auc_score(y[mk], S[k][mk]), ap=average_precision_score(y[mk], S[k][mk])))
    np.savetxt(f"{OUT}/armem_roc_{k}.csv", np.c_[fpr, tpr][:: max(1, len(fpr) // 2000)], delimiter=",", header="fpr,tpr", comments="")
    np.savetxt(f"{OUT}/armem_pr_{k}.csv", np.c_[rc, pr][:: max(1, len(rc) // 2000)], delimiter=",", header="recall,precision", comments="")
a.plot([0, 1], [0, 1], color="#bbb", lw=0.8, ls="--"); a.set_xlabel("false positive rate"); a.set_ylabel("true positive rate"); a.legend(fontsize=7, loc="lower right")
b.axhline((y == 1).mean(), color="#bbb", lw=0.8, ls="--"); b.set_xlabel("recall"); b.set_ylabel("precision"); b.legend(fontsize=7, loc="lower left")
a.set_title(f"ROC, out-of-fold candidate pairs (n={len(y)})", fontsize=8.5); b.set_title("precision-recall", fontsize=8.5)
fig.tight_layout(); save(fig, "armem_roc_pr")

# ---------------- AUC by gap bucket and by held-out dataset
BK = [("cut", "shot cut"), ("reid<1s", "gap\n< 1 s"), ("reid1-5s", "gap\n1-5 s"), ("reid5-30s", "gap\n5-30 s"), ("reid>=30s", "gap\n>= 30 s")]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.8)); w = 0.26
for i, (k, (lab, col)) in enumerate(M.items()):
    v = []
    for bk, _ in BK:
        mk = bucket == bk; v.append(roc_auc_score(y[mk], S[k][mk]) if mk.sum() and len(set(y[mk])) == 2 else np.nan)
        rows.append(dict(model=k, heldout=f"bucket:{bk}", n=int(mk.sum()), pos=int((y[mk] == 1).sum()), auc=v[-1], ap=average_precision_score(y[mk], S[k][mk]) if mk.sum() and len(set(y[mk])) == 2 else np.nan))
    a.bar(np.arange(len(BK)) + (i - 1) * w, v, w, color=col, label=lab)
    fv = [next(r["auc"] for r in rows if r["model"] == k and r["heldout"] == g) for g in sorted(set(fold))]
    b.bar(np.arange(len(fv)) + (i - 1) * w, fv, w, color=col, label=lab)
a.set_xticks(range(len(BK))); a.set_xticklabels([f"{l}\n(n={(bucket == k).sum()})" for k, l in BK], fontsize=7); a.set_ylim(0.4, 1); a.set_ylabel("pair AUC"); a.axhline(0.5, color="#999", lw=0.7, ls="--")
a.set_title("by situation (shot cut, or re-entry after a gap)", fontsize=8.5); a.grid(axis="x", visible=False)
fig.legend(*a.get_legend_handles_labels(), fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.08))
gs = sorted(set(fold)); b.set_xticks(range(len(gs))); b.set_xticklabels([f"{FOLD.get(g, g)}\n(n={(fold == g).sum()})" for g in gs], fontsize=7); b.set_ylim(0.4, 1)
b.axhline(0.5, color="#999", lw=0.7, ls="--"); b.set_title("by held-out dataset", fontsize=8.5); b.grid(axis="x", visible=False)
fig.tight_layout(); save(fig, "armem_auc_breakdown")

# ---------------- score distributions
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.2))
for ax, (k, (lab, col)) in zip(axs, M.items()):
    s = S[k]; bins = np.linspace(np.nanmin(s), np.nanmax(s), 41)
    ax.hist(s[y == 0], bins, color="#999", alpha=0.7, density=True, label="different person"); ax.hist(s[y == 1], bins, color=col, alpha=0.7, density=True, label="same person")
    ax.set_title(lab, fontsize=8.5); ax.set_yticks([]); ax.set_xlabel("score")
axs[0].legend(fontsize=6.5); fig.tight_layout(); save(fig, "armem_score_hist")

# ---------------- decision level (how the reader is used: rank the candidates of ONE decision, link the best if accepted)
# per decision: top-1 correct (decisions with a true candidate), link precision / recall at the operating threshold
ACC = {"bank_attn": lambda v: v >= float(Z["tau"][0]), "rule": lambda v: v > -0.9, "face_max": lambda v: v >= 0.35}
pd_all = Z["pair_dec"][dec_ok]; order = np.argsort(pd_all, kind="stable"); starts = np.r_[0, np.nonzero(np.diff(pd_all[order]))[0] + 1, len(order)]
dec_rows = []
for k in M:
    sc = S[k][order]; yy = y[order]; bb = bucket[order]; ff = fold[order]; acc = ACC[k]
    per = []
    for a0, a1 in zip(starts[:-1], starts[1:]):
        j = a0 + int(np.argmax(sc[a0:a1])); has = bool((yy[a0:a1] == 1).any()); link = bool(acc(sc[j]))
        per.append((bb[a0], ff[a0], has, yy[j] == 1, link))
    per = np.array(per, dtype=object)
    for g, mk in [("pooled", np.ones(len(per), bool))] + [(f"bucket:{b}", per[:, 0] == b) for b, _ in BK] + [(f, per[:, 1] == f) for f in sorted(set(fold))]:
        P = per[mk]; has = P[:, 2].astype(bool); top = P[:, 3].astype(bool); link = P[:, 4].astype(bool)
        corr = (link & top).sum(); wrong = (link & ~top).sum()
        dec_rows.append(dict(model=k, subset=g, decisions=int(len(P)), with_true=int(has.sum()), top1_acc=float(top[has].mean()) if has.any() else np.nan,
                             link_precision=float(corr / max(1, corr + wrong)), link_recall=float(corr / max(1, has.sum()))))
with open(f"{OUT}/armem_heldout_decisions.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(dec_rows[0])); w.writeheader(); w.writerows(dec_rows)
fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.8)); w_ = 0.26
for i, (k, (lab, col)) in enumerate(M.items()):
    v = [next(r["top1_acc"] for r in dec_rows if r["model"] == k and r["subset"] == f"bucket:{bk}") for bk, _ in BK]
    a.bar(np.arange(len(BK)) + (i - 1) * w_, v, w_, color=col, label=lab)
    pr = next(r for r in dec_rows if r["model"] == k and r["subset"] == "pooled")
    b.scatter(pr["link_recall"], pr["link_precision"], s=70, color=col, edgecolor="#222", lw=0.4, label=lab, zorder=3)
a.set_xticks(range(len(BK))); a.set_xticklabels([f"{l}\n(n={next(r['with_true'] for r in dec_rows if r['model'] == 'rule' and r['subset'] == 'bucket:' + k)})" for k, l in BK], fontsize=7)
a.set_ylim(0, 1); a.set_ylabel("top-1 accuracy"); a.set_title("right candidate ranked first (decisions with a true match)", fontsize=8.5); a.grid(axis="x", visible=False)
b.set_xlim(0.5, 1); b.set_ylim(0.5, 1.01); b.set_xlabel("link recall"); b.set_ylabel("link precision"); b.set_title("links made at the operating threshold", fontsize=8.5); b.legend(fontsize=6.5, loc="lower left")
for k in M:
    pr = next(r for r in dec_rows if r["model"] == k and r["subset"] == "pooled"); b.annotate(f"top-1 {pr['top1_acc']:.2f}", (pr["link_recall"], pr["link_precision"]), xytext=(4, -12), textcoords="offset points", fontsize=6.5)
fig.tight_layout(); save(fig, "armem_decisions")
for r in dec_rows:
    if r["subset"] == "pooled" or not r["subset"].startswith("bucket"):
        print(f"{r['model']:10s} {r['subset']:12s} decisions {r['decisions']:5d} top-1 {r['top1_acc']:.3f}  link P {r['link_precision']:.3f} R {r['link_recall']:.3f}")

with open(f"{OUT}/armem_heldout_metrics.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    if r["heldout"] == "pooled" or not r["heldout"].startswith("bucket"):
        print(f"{r['model']:10s} {r['heldout']:12s} n {r['n']:6d} AUC {r['auc']:.3f} AP {r['ap']:.3f}")
