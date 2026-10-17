#!/usr/bin/env python
"""Train / evaluate the identity-memory readers on the cut + re-id decisions of the training splits (step 5 of training/README.md).

Released reader (bank_attn, trained on train_v2 + val_v2 with the CLIP-ReID appearance streams):

    CUDA_VISIBLE_DEVICES=0 python -m training.train_armem --models bank_attn --loss ce --folds dataset \
        --fold-datasets hannah,tbbt,chirla,personpath --vcut 1.0 --eval mem --epochs 12 --gt-keep-frac 0.25 --syn-gaps 8 \
        --split train_v2,val_v2 --final-only --seqs $PHALPPP_WORK/armem/seqs_clipreid \
        --appe-pca $PHALPPP_WORK/armem/appe_pca_clipreid.npz --out $PHALPPP_WORK/armem/final

Protocol: decisions (seqdata.decisions_for) of every clip of --split that has a sequence file; folds = leave-one-dataset-out
(or leave-one-clip-out with --folds clip); every model is trained on the other folds and scored out of fold; reported are
pair ROC-AUC / AP (overall, per gap bucket, per dataset) and decision-level outcomes at the training-fold F1-optimal threshold
(correct link / wrong link / missed / new-ok) next to the hand-set PHALP++ rule at its own thresholds (face >= 0.30 at cuts,
>= 0.40 in re-id, appearance fallback >= 0.5 at cuts).  --final trains every model on all folds and saves it for the online
scorer (<out>/<model>.pt, with a copy of the appearance PCA basis next to it); --final-only skips the cross-validation.
Training-side splits only; the benchmark splits are refused.
"""
from __future__ import annotations

import argparse, json, math, os, shutil, time
from typing import Dict
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from phalppp.armem import seqdata as S
from phalppp.armem.model import MODELS, NEEDS, NewHead, decision_ce, pair_bce
from phalppp.paths import work_dir
from eval.datasets import load_splits

BENCH_SPLITS = ("bench_paper", "bench_titanic80", "bench_pt21", "abl_tbbt")

FPS = {"hannah": 23.976, "dancetrack": 20.0, "mot17": 30.0, "mot20": 25.0, "ht21": 25.0, "sportsmot": 25.0, "chirla": 30.0,
       "personpath": 24.0, "ava": 24.0, "tbbt": 23.976, "posetrack": 25.0}
RULE_ACCEPT = -0.9      # seqdata.hand_features["rule"]: >= 0 face accepted, in [-1, -0.5] appearance fallback accepted, below = rejected


# --------------------------------------------------------------------------- materialised pairs
class PairStore:
    """Every (decision, candidate) pair of a decision list as padded arrays; stream tokens are built per batch."""

    def __init__(self, clips, decs, pca, max_face=S.FACE_CAP, max_appe=S.APPE_CAP):
        self.clips, self.pca = clips, pca
        self.decs = [d for d in decs if len(d.cands) > 0]
        P = sum(len(d.cands) for d in self.decs)
        self.hand = np.zeros((P, len(S.HAND_FEATS)), np.float32); self.state = np.zeros((P, S.STATE_TOK), np.float32)
        self.face = np.zeros((P, max_face, S.FACE_TOK), np.float32); self.face_mask = np.zeros((P, max_face), bool)
        self.appe = np.zeros((P, max_appe, S.APPE_TOK), np.float32); self.appe_mask = np.zeros((P, max_appe), bool)
        self.y = np.zeros(P, np.int64); self.group = np.zeros(P, np.int64); self.linked = np.zeros(P, bool)
        self.pair_dec = np.zeros(P, np.int64); self.pair_cand = np.zeros(P, np.int64)
        self.qfeat = np.zeros((len(self.decs), 4), np.float32)
        self.bucket = []; self.dataset = []; self.clip = []; self.mem_stage = []; self._virtual = []
        p = 0
        for gi, d in enumerate(self.decs):
            seq = clips[d.clip]
            self.qfeat[gi] = [float(seq.face_q[d.q]), float(seq.has_face[d.q]), float(d.kind == "cut"), float(seq.conf[d.q])]
            self.bucket.append(S.gap_bucket(d, FPS.get(d.dataset, 24.0))); self.dataset.append(d.dataset); self.clip.append(d.clip); self.mem_stage.append(d.mem_stage)
            self._virtual.append(d.virtual)
            for ci, c in enumerate(d.cands):
                Fm, Am, St = S.pair_tokens(seq, d, c, "bank", max_face, max_appe)
                self.face[p, :len(Fm)] = Fm[:max_face]; self.face_mask[p, :len(Fm)] = True
                self.appe[p, :len(Am)] = Am[:max_appe]; self.appe_mask[p, :len(Am)] = True
                self.state[p] = St
                h = S.hand_features(seq, d, c, St); self.hand[p] = [h[k] for k in S.HAND_FEATS]
                self.y[p] = c.label; self.group[p] = gi; self.linked[p] = c.linked; self.pair_dec[p] = gi; self.pair_cand[p] = ci
                p += 1
        self.bucket = np.asarray(self.bucket); self.dataset = np.asarray(self.dataset); self.clip = np.asarray(self.clip); self.mem_stage = np.asarray(self.mem_stage, bool)
        self.dec_of_pair = self.pair_dec
        self.n_pairs, self.n_decs = P, len(self.decs)
        self.virtual = np.asarray(self._virtual, bool)

    def with_virtual_cuts(self, frac=1.0, seed=0):
        """Append geometry-neutral copies of a fraction of the non-cut decisions as virtual cut decisions (training only)."""
        rng = np.random.RandomState(seed)
        src = [gi for gi in range(self.n_decs) if self.bucket[gi] != "cut" and rng.rand() < frac]
        if not src:
            return self
        sel = np.concatenate([np.where(self.pair_dec == gi)[0] for gi in src])
        remap = {gi: self.n_decs + i for i, gi in enumerate(src)}
        F = self.face[sel].copy(); A = self.appe[sel].copy(); St = self.state[sel].copy()
        for i in range(len(sel)):
            F[i], A[i], St[i] = S.virtual_cut(F[i], A[i], St[i])
        H = self.hand[sel].copy()
        H[:, S.HAND_FEATS.index("is_cut")] = 1.0; H[:, S.HAND_FEATS.index("iou_last")] = 0.0; H[:, S.HAND_FEATS.index("same_shot")] = 0.0
        self.face = np.concatenate([self.face, F]); self.face_mask = np.concatenate([self.face_mask, self.face_mask[sel]])
        self.appe = np.concatenate([self.appe, A]); self.appe_mask = np.concatenate([self.appe_mask, self.appe_mask[sel]])
        self.state = np.concatenate([self.state, St]); self.hand = np.concatenate([self.hand, H])
        self.y = np.concatenate([self.y, self.y[sel]]); self.linked = np.concatenate([self.linked, self.linked[sel]])
        self.pair_dec = np.concatenate([self.pair_dec, np.asarray([remap[int(g)] for g in self.pair_dec[sel]])]); self.group = self.pair_dec
        self.pair_cand = np.concatenate([self.pair_cand, self.pair_cand[sel]])
        q = self.qfeat[src].copy(); q[:, 2] = 1.0; self.qfeat = np.concatenate([self.qfeat, q])
        self.decs = self.decs + [self.decs[gi] for gi in src]          # same Decision objects (stream tokens unchanged: the stream carries no geometry)
        self.bucket = np.concatenate([self.bucket, np.asarray(["vcut"] * len(src))]); self.dataset = np.concatenate([self.dataset, self.dataset[src]])
        self.clip = np.concatenate([self.clip, self.clip[src]]); self.mem_stage = np.concatenate([self.mem_stage, np.ones(len(src), bool)])
        self.virtual = np.concatenate([self.virtual, np.ones(len(src), bool)])
        self.n_pairs += len(sel); self.n_decs += len(src)
        return self

    def batch(self, dec_ids, need, device, max_len=S.STREAM_MAX_LEN):
        dec_ids = np.asarray(dec_ids); sel = np.where(np.isin(self.pair_dec, dec_ids))[0]
        # local group ids 0..G-1 in the order of dec_ids
        remap = {int(g): i for i, g in enumerate(dec_ids)}
        b = {"y": torch.as_tensor(self.y[sel], device=device), "group": torch.as_tensor([remap[int(g)] for g in self.pair_dec[sel]], device=device),
             "state": torch.as_tensor(self.state[sel], device=device), "hand": torch.as_tensor(self.hand[sel], device=device),
             "qfeat": torch.as_tensor(self.qfeat[dec_ids], device=device), "sel": sel}
        if "bank" in need:
            b["face"] = torch.as_tensor(self.face[sel], device=device); b["face_mask"] = torch.as_tensor(self.face_mask[sel], device=device)
            b["appe"] = torch.as_tensor(self.appe[sel], device=device); b["appe_mask"] = torch.as_tensor(self.appe_mask[sel], device=device)
        if "stream" in need:
            X = np.zeros((len(sel), max_len, S.STREAM_TOK), np.float32); L = np.zeros(len(sel), np.int64); Q = np.zeros((len(sel), S.STREAM_TOK), np.float32)
            for i, p in enumerate(sel):
                d = self.decs[self.pair_dec[p]]; c = d.cands[self.pair_cand[p]]; seq = self.clips[d.clip]
                x = S.stream_tokens(seq, c, d.t, self.pca, max_len); X[i, :len(x)] = x; L[i] = len(x); Q[i] = S.query_token(seq, d.q, self.pca)
            Lm = int(L.max()) if len(L) else 1
            b["stream"] = torch.as_tensor(X[:, :Lm], device=device); b["stream_len"] = torch.as_tensor(L, device=device); b["query"] = torch.as_tensor(Q, device=device)
        return b


# --------------------------------------------------------------------------- training
def train_model(name, store: PairStore, dec_ids, device, loss="ce", epochs=30, lr=2e-3, bs=96, seed=0, wd=1e-4, verbose=False):
    torch.manual_seed(seed); np.random.seed(seed)
    model = MODELS[name]().to(device); new_head = NewHead().to(device)
    params = list(model.parameters()) + list(new_head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    n_steps = epochs * int(math.ceil(len(dec_ids) / bs)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, n_steps), pct_start=0.15)
    need = NEEDS[name]; rng = np.random.RandomState(seed)
    y_all = store.y[np.isin(store.pair_dec, dec_ids)]; pos_w = float(np.clip((y_all == 0).sum() / max(1, (y_all == 1).sum()), 1.0, 20.0)) ** 0.5
    for ep in range(epochs):
        model.train(); perm = rng.permutation(dec_ids); tot, nb = 0.0, 0
        for i in range(0, len(perm), bs):
            b = store.batch(perm[i:i + bs], need, device)
            logit = model(b)
            l = decision_ce(logit, b["y"], b["group"], new_head(b["qfeat"])) if loss == "ce" else pair_bce(logit, b["y"], pos_w)
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step(); sched.step()
            tot += l.item(); nb += 1
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            print(f"    {name} epoch {ep}: loss {tot / max(1, nb):.4f}")
    return model, new_head


@torch.no_grad()
def predict(name, model, new_head, store: PairStore, dec_ids, device, bs=256):
    """Per-pair probability P(same) = sigmoid(logit) and, for the decision-level reading, the softmax over [cands, NEW]."""
    model.eval(); need = NEEDS[name]
    p_pair = np.zeros(store.n_pairs, np.float32); p_soft = np.zeros(store.n_pairs, np.float32); p_new = np.zeros(store.n_decs, np.float32)
    for i in range(0, len(dec_ids), bs):
        ids = np.asarray(dec_ids[i:i + bs]); b = store.batch(ids, need, device)
        logit = model(b); nl = new_head(b["qfeat"])
        p_pair[b["sel"]] = torch.sigmoid(logit).cpu().numpy()
        # grouped softmax
        g = b["group"]; G = len(ids)
        mx = torch.full((G,), -1e4, device=device).scatter_reduce(0, g, logit, reduce="amax"); mx = torch.maximum(mx, nl)
        e = torch.exp(logit - mx[g]); den = torch.zeros(G, device=device).index_add_(0, g, e) + torch.exp(nl - mx)
        p_soft[b["sel"]] = (e / den[g]).cpu().numpy(); p_new[ids] = (torch.exp(nl - mx) / den).cpu().numpy()
    return p_pair, p_soft, p_new


# --------------------------------------------------------------------------- metrics
def auc_ap(y, s):
    y = np.asarray(y); s = np.asarray(s)
    if len(y) < 2 or len(set(y.tolist())) < 2:
        return float("nan"), float("nan")
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


def best_f1_threshold(y, s):
    y = np.asarray(y); s = np.asarray(s)
    if (y == 1).sum() == 0:
        return 0.5
    order = np.argsort(-s); ys = y[order]; tp = np.cumsum(ys == 1); fp = np.cumsum(ys == 0)
    f1 = 2 * tp / np.maximum(1, 2 * tp + fp + ((y == 1).sum() - tp))
    k = int(np.argmax(f1)); return float(s[order][k])


def best_decision_threshold(store: PairStore, dec_ids, score, grid=None):
    """Acceptance threshold maximising the decision-level link F1 (correct links vs wrong links + missed positives)."""
    sel = np.isin(store.pair_dec, dec_ids) & (store.y >= 0)
    if not sel.any() or (store.y[sel] == 1).sum() == 0:
        return 0.5
    grid = np.quantile(score[sel], np.linspace(0.02, 0.98, 49)) if grid is None else grid
    best, best_f1 = 0.5, -1.0
    for tau in np.unique(grid):
        d = decision_outcomes(store, dec_ids, score, lambda v, tau=tau: v >= tau)
        f1 = 2 * d.get("correct", 0) / max(1, 2 * d.get("correct", 0) + d.get("wrong", 0) + d.get("missed", 0))
        if f1 > best_f1:
            best, best_f1 = float(tau), f1
    return best


def decision_outcomes(store: PairStore, dec_ids, score, accept_fn):
    """Per decision: the best-scoring known candidate is linked if accept_fn(score) -> correct / wrong / missed / new_ok."""
    c = Counter()
    for gi in dec_ids:
        sel = np.where((store.pair_dec == gi) & (store.y >= 0))[0]
        has_pos = bool((store.y[sel] == 1).any()) if len(sel) else False
        if not len(sel):
            c["new_ok" if not has_pos else "missed"] += 1; continue
        k = sel[int(np.argmax(score[sel]))]
        if accept_fn(score[k]):
            c["correct" if store.y[k] == 1 else "wrong"] += 1
        else:
            c["missed" if has_pos else "new_ok"] += 1
    n = max(1, sum(c.values())); links = c["correct"] + c["wrong"]; pos = c["correct"] + c["missed"]
    return dict(c, n=n, link_precision=c["correct"] / max(1, links), link_recall=c["correct"] / max(1, pos), accuracy=(c["correct"] + c["new_ok"]) / n)


def report(store: PairStore, dec_ids, scores: Dict[str, np.ndarray], taus: Dict[str, float], fps_bucket=True):
    sel = np.where(np.isin(store.pair_dec, dec_ids) & (store.y >= 0))[0]
    y = store.y[sel]; out = {}
    buckets = store.bucket[store.pair_dec[sel]]; dsets = store.dataset[store.pair_dec[sel]]
    for name, s in scores.items():
        r = {"pairs": int(len(sel)), "pos": int((y == 1).sum())}
        r["auc"], r["ap"] = auc_ap(y, s[sel])
        r["by_bucket"] = {b: dict(zip(("auc", "ap"), auc_ap(y[buckets == b], s[sel][buckets == b])), n=int((buckets == b).sum()), pos=int((y[buckets == b] == 1).sum()))
                          for b in sorted(set(buckets))}
        r["by_dataset"] = {d: dict(zip(("auc", "ap"), auc_ap(y[dsets == d], s[sel][dsets == d])), n=int((dsets == d).sum()), pos=int((y[dsets == d] == 1).sum()))
                           for d in sorted(set(dsets))}
        tau = taus.get(name, 0.5)
        acc = (lambda v: v > RULE_ACCEPT) if name == "rule" else (lambda v, tau=tau: v >= tau)
        r["decisions"] = decision_outcomes(store, dec_ids, s, acc); r["tau"] = tau
        out[name] = r
    return out


# --------------------------------------------------------------------------- main
def fold_ids(store: PairStore, how: str, only=None):
    key = store.dataset if how == "dataset" else store.clip
    fams = sorted(set(key.tolist()))
    if how == "dataset" and len(fams) < 2:
        key = store.clip; fams = sorted(set(key.tolist()))
    if only:
        fams = [f for f in fams if f in only]
    return [(f, np.where(key != f)[0], np.where(key == f)[0]) for f in fams]


def fmt_table(rep: Dict[str, dict]):
    lines = ["| model | pairs (pos) | AUC | AP | AUC cut | AUC re-id <1 s | 1-5 s | 5-30 s | >= 30 s | decisions: correct / wrong / missed / new-ok | link P / R |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for name, r in rep.items():
        bb = r["by_bucket"]; d = r["decisions"]
        g = lambda k: (f"{bb[k]['auc']:.3f} (n{bb[k]['n']})" if k in bb and not np.isnan(bb[k]["auc"]) else "-")
        lines.append(f"| {name} | {r['pairs']} ({r['pos']}) | {r['auc']:.3f} | {r['ap']:.3f} | {g('cut')} | {g('reid<1s')} | {g('reid1-5s')} | {g('reid5-30s')} | {g('reid>=30s')} | "
                     f"{d.get('correct', 0)} / {d.get('wrong', 0)} / {d.get('missed', 0)} / {d.get('new_ok', 0)} | {d['link_precision']:.2f} / {d['link_recall']:.2f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seqs", default=S.SEQS); ap.add_argument("--split", default="train_v2", help="comma-separated training splits (eval/splits.json) whose clips may be used")
    ap.add_argument("--appe-pca", default=os.environ.get("ARMEM_APPE_PCA", work_dir("armem", "appe_pca_clipreid.npz")),
                    help="appearance PCA basis of the streams (stored with the checkpoint; the online reader projects the tracker's appearance with it)")
    ap.add_argument("--models", default="hand_lr,hand_mlp,bank_attn,stream_gru,stream_ema")
    ap.add_argument("--loss", default="ce", choices=["ce", "bce"]); ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--folds", default="dataset", choices=["dataset", "clip"])
    ap.add_argument("--train-keying", default="gt,trk"); ap.add_argument("--eval-keying", default="trk")
    ap.add_argument("--max-cands", type=int, default=48); ap.add_argument("--out", required=True); ap.add_argument("--final", action="store_true")
    ap.add_argument("--vcut", type=float, default=0.0, help="virtual-cut augmentation: fraction of non-cut training decisions copied as geometry-neutral cut decisions")
    ap.add_argument("--eval", default="mem", choices=["mem", "all"], help="evaluate on the decisions that reach PHALP++'s memory stage (default) or on all")
    ap.add_argument("--gt-keep-frac", type=float, default=1.0, help="fraction of the GT-keyed decisions that are NOT memory-stage (short-gap continuations) kept for training")
    ap.add_argument("--fold-datasets", default=None, help="comma-separated datasets held out as folds (others are training data only); default: every dataset")
    ap.add_argument("--syn-gaps", type=int, default=0, help="synthetic long-gap decisions per identity and clip (training only; gaps of --syn-gap-s seconds cut out of the stream)")
    ap.add_argument("--syn-gap-s", default="5,60")
    ap.add_argument("--curves", action="store_true", help="log per-epoch train / held-out loss + AUC per fold and save the out-of-fold scores (oof_scores.npz, curves.json)")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--verbose", action="store_true"); ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--exclude", default="01min/C135_MICKEY_s05", help="comma-separated clips never used (this Hannah clip shares movie frames with a benchmark clip)")
    ap.add_argument("--final-only", action="store_true", help="skip the cross-validation: train on every clip and save the checkpoints (thresholds from the training decisions)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    splits = load_splits(); allowed = set(c for sp in a.split.split(",") for c in splits[sp])
    assert not any(sp in BENCH_SPLITS for sp in a.split.split(",")), "training splits only"
    bench = set(c for sp in BENCH_SPLITS for c in splits.get(sp, []))
    assert not allowed & bench, "a training clip is also a benchmark clip"
    excluded = set(c for c in a.exclude.split(",") if c)
    clips = {k: v for k, v in S.load_clips(seqs_dir=a.seqs).items() if k in allowed and k not in excluded}
    print(f"{len(clips)} clips of {a.split} with sequence files (excluded: {sorted(excluded)}); device {device}")
    pca = S.FacePCA()
    if not pca.ready():
        print(f"  face PCA-{S.FACE_PCA_DIM} fitted on the train clips: explained {pca.fit(list(clips.values())):.3f}")
    t0 = time.time()
    stores = {}
    for keying in sorted(set(a.train_keying.split(",")) | set(a.eval_keying.split(","))):
        decs = S.decisions_for(clips, keying, max_cands=a.max_cands, seed=a.seed)
        if keying == "gt" and a.gt_keep_frac < 1.0:
            rng0 = np.random.RandomState(a.seed + 3); n0 = len(decs)
            decs = [d for d in decs if d.mem_stage or rng0.rand() < a.gt_keep_frac]
            print(f"  keying gt: kept {len(decs)} of {n0} decisions (all memory-stage ones + {a.gt_keep_frac:.2f} of the continuations)")
        if a.syn_gaps > 0:
            lo, hi = (float(x) for x in a.syn_gap_s.split(",")); rng = np.random.RandomState(a.seed + 7); n_syn = 0
            for name in sorted(clips):
                syn = S.synthetic_gap_decisions(clips[name], n_per_identity=a.syn_gaps, gap_s=(lo, hi), fps=FPS.get(clips[name].dataset, 24.0), rng=rng, keying=keying)
                decs += syn; n_syn += len(syn)
            print(f"  keying {keying}: + {n_syn} synthetic long-gap decisions ({lo}-{hi} s; training only)")
        stores[keying] = PairStore(clips, decs, pca)
        print(f"  keying {keying}: {stores[keying].n_decs} decisions with candidates, {stores[keying].n_pairs} pairs ({(stores[keying].y == 1).sum()} pos, {(stores[keying].y < 0).sum()} unknown)  [{time.time() - t0:.0f}s]")
        for row in S.summarize(decs, lambda d: FPS.get(d.dataset, 24.0), mem_only=(a.eval == "mem")):
            print("    %-10s %-9s decisions %5d (with positive %5d)  labelled pairs %6d (pos %5d)" % row)
        if a.vcut > 0:
            n0 = stores[keying].n_decs; stores[keying].with_virtual_cuts(a.vcut, a.seed)
            print(f"    + {stores[keying].n_decs - n0} virtual-cut decisions for training")
    train_keys = a.train_keying.split(","); eval_key = a.eval_keying
    ev = stores[eval_key]
    eval_ok = ~ev.virtual & (ev.mem_stage if a.eval == "mem" else np.ones(ev.n_decs, bool))      # evaluated decisions
    models = a.models.split(",")
    # out-of-fold scores on the evaluation store
    oof = {m: np.zeros(ev.n_pairs, np.float32) for m in models}; oof_soft = {m: np.zeros(ev.n_pairs, np.float32) for m in models}
    taus = {m: [] for m in models}; curves = []; pair_fold = np.full(ev.n_pairs, "", dtype=object)
    folds = [] if a.final_only else fold_ids(ev, a.folds, set(a.fold_datasets.split(",")) if a.fold_datasets else None)
    print(f"\n{len(folds)} folds ({a.folds}); training keyings {train_keys}, evaluation keying {eval_key}, loss {a.loss}")
    for fname, tr_ev, te_ev in folds:
        te_ev = te_ev[eval_ok[te_ev]]
        if len(te_ev) == 0:
            continue
        # training decisions: those of the training keyings whose clip is not in the held-out fold
        held_clips = set(ev.clip[te_ev].tolist())
        for m in models:
            t1 = time.time()
            sd = {}
            for k in train_keys:
                st = stores[k]; ids = np.where(~np.isin(st.clip, list(held_clips)))[0]
                if k == eval_key:
                    ids = tr_ev
                sd[k] = ids
            # one model trained on the union of the training keyings: fit sequentially on a merged store is simplest when the
            # keyings share the same clips -> train on each keying's store in alternation (same model, same optimiser)
            cb = None
            if a.curves:
                tr_mon = tr_ev[eval_ok[tr_ev]]; tr_mon = np.sort(np.random.default_rng(1234).choice(tr_mon, min(len(tr_mon), 4000), replace=False))
                cur = dict(fold=fname, model=m, n_train_monitor=int(len(tr_mon)), n_heldout=int(len(te_ev)), epochs=[])
                def cb(ep, tl, model, new_head, cur=cur, tr_mon=tr_mon, te_ev=te_ev, m=m):
                    h = eval_curve_point(m, model, new_head, ev, te_ev, device, a); t = eval_curve_point(m, model, new_head, ev, tr_mon, device, a)
                    cur["epochs"].append(dict(epoch=ep + 1, train_loss_running=tl, train_loss=t["loss"], train_auc=t["auc"], heldout_loss=h["loss"], heldout_auc=h["auc"], heldout_ap=h["ap"]))
                    print(f"    [curve] fold {fname} {m} epoch {ep + 1}: train loss {tl:.4f} (eval {t['loss']:.4f}, AUC {t['auc']:.3f}) | held-out loss {h['loss']:.4f} AUC {h['auc']:.3f} AP {h['ap']:.3f}", flush=True)
                curves.append(cur)
            model, new_head = train_union(m, stores, sd, device, a, on_epoch=cb)
            pp, ps, _ = predict(m, model, new_head, ev, te_ev, device)
            pair_fold[np.isin(ev.pair_dec, te_ev)] = fname
            if a.curves:
                json.dump(curves, open(os.path.join(a.out, "curves.json"), "w"), indent=1, default=float)
            oof[m][np.isin(ev.pair_dec, te_ev)] = pp[np.isin(ev.pair_dec, te_ev)]; oof_soft[m][np.isin(ev.pair_dec, te_ev)] = ps[np.isin(ev.pair_dec, te_ev)]
            # threshold from the training part of the evaluation keying (in-sample)
            tr_real = tr_ev[eval_ok[tr_ev]]
            ptr, _, _ = predict(m, model, new_head, ev, tr_real, device)
            taus[m].append(best_decision_threshold(ev, tr_real, ptr))
            te_mask = np.isin(ev.pair_dec, te_ev) & (ev.y >= 0)
            auc, apv = auc_ap(ev.y[te_mask], pp[te_mask])
            print(f"  fold {fname:<28} {m:<16} AUC {auc:.3f} AP {apv:.3f}  (n {te_mask.sum()}, pos {(ev.y[te_mask] == 1).sum()}, tau {taus[m][-1]:.2f}, {time.time() - t1:.0f}s)")
    scores = {"rule": ev.hand[:, S.HAND_FEATS.index("rule")], "face_max": ev.hand[:, S.HAND_FEATS.index("face_max")]}
    scores.update({m: oof[m] for m in models})
    tau_final = {"rule": RULE_ACCEPT, "face_max": 0.35}; tau_final.update({m: float(np.median(taus[m])) if taus[m] else 0.5 for m in models})
    # also report the OOF scores at the decision-level threshold chosen on the whole OOF set (optimistic reference, marked *)
    all_ids = np.where(eval_ok)[0]
    if folds:                                  # score only decisions that were held out in some fold (datasets outside --fold-datasets
        held = np.concatenate([te for _, _, te in folds])   # are training data only and have no out-of-fold score)
        all_ids = all_ids[np.isin(all_ids, held)]
    tau_oof = {m: best_decision_threshold(ev, all_ids, oof[m]) for m in models}
    if not folds:                              # --final-only: the learned models have no out-of-fold scores (all zeros) -> do not report them
        scores = {k: v for k, v in scores.items() if k not in models}
    rep = report(ev, all_ids, scores, tau_final)
    print(f"\n== out-of-fold, evaluation keying {eval_key}, decisions: {a.eval} ({len(all_ids)}); thresholds from the training folds (decision-level F1)")
    print(fmt_table(rep))
    rep_oof = report(ev, all_ids, {m: oof[m] for m in models}, tau_oof) if folds else {}
    print(f"\n== same OOF scores at the threshold tuned on the OOF decisions themselves (optimistic reference): " + ", ".join(f"{m} tau {tau_oof[m]:.2f}" for m in models))
    print(fmt_table(rep_oof))
    for name in rep:
        bd = rep[name]["by_dataset"]
        if len(bd) > 1:
            print(f"  {name:<16} per dataset AUC: " + "  ".join(f"{d} {v['auc']:.3f} (n {v['n']})" for d, v in bd.items()))
    json.dump({"args": vars(a), "folds": [f for f, _, _ in folds], "report": rep, "taus": tau_final, "report_oof_tau": rep_oof, "tau_oof": tau_oof},
              open(os.path.join(a.out, "report.json"), "w"), indent=1, default=float)
    if a.curves and folds:
      try:
        json.dump(curves, open(os.path.join(a.out, "curves.json"), "w"), indent=1, default=float)
        np.savez_compressed(os.path.join(a.out, "oof_scores.npz"), y=ev.y, pair_dec=ev.pair_dec, eval_dec=all_ids, fold=pair_fold.astype(str),
                            bucket=ev.bucket[ev.pair_dec].astype(str), dataset=ev.dataset[ev.pair_dec].astype(str), clip=ev.clip[ev.pair_dec].astype(str),
                            **{f"score_{k}": np.asarray(v, np.float32) for k, v in scores.items()}, **{f"soft_{m}": oof_soft[m] for m in models},
                            tau=np.array([tau_final[m] for m in models]), models=np.array(models))
        print(f"saved curves.json + oof_scores.npz under {a.out}")
      except Exception as e:                     # never lose the report because of the extra outputs
        import traceback; traceback.print_exc(); print(f"WARNING: saving curves / OOF scores failed: {e}")
    if folds:
        open(os.path.join(a.out, "report.md"), "w").write(fmt_table(rep) + "\n\nOOF-tuned thresholds (optimistic):\n" + fmt_table(rep_oof) + "\n")
    else:
        open(os.path.join(a.out, "report.md"), "w").write(f"--final-only: no held-out evaluation of {', '.join(models)} (trained on every clip). "
                                                          "Run the same arguments without --final-only for out-of-fold numbers.\n\nRule baselines on the same decisions:\n" + fmt_table(rep) + "\n")
    if a.final or a.final_only:
        pca_name = os.path.basename(a.appe_pca)
        if os.path.isfile(a.appe_pca) and os.path.abspath(a.appe_pca) != os.path.abspath(os.path.join(a.out, pca_name)):
            shutil.copy2(a.appe_pca, os.path.join(a.out, pca_name))      # the online reader finds the basis next to the checkpoint
        if os.path.isfile(S.FACE_PCA_PATH) and any("stream" in NEEDS[m] for m in models):
            shutil.copy2(S.FACE_PCA_PATH, os.path.join(a.out, os.path.basename(S.FACE_PCA_PATH)))
        for m in models:
            sd = {k: np.arange(stores[k].n_decs) for k in train_keys}
            model, new_head = train_union(m, stores, sd, device, a)
            tau = tau_final[m]
            if a.final_only:                       # no folds: decision-level threshold on the (in-sample) training decisions of the evaluation keying
                ptr, _, _ = predict(m, model, new_head, ev, all_ids, device); tau = best_decision_threshold(ev, all_ids, ptr)
            torch.save({"type": m, "state_dict": model.state_dict(), "new_head": new_head.state_dict(), "tau": float(tau), "loss": a.loss,
                        "face_pca": os.path.basename(S.FACE_PCA_PATH), "appe_pca": pca_name, "train_keying": train_keys, "clips": sorted(clips),
                        "excluded": sorted(excluded)}, os.path.join(a.out, f"{m}.pt"))
            print(f"  saved {m}.pt (tau {tau:.2f})")
        print(f"final models saved under {a.out}")


def train_union(m, stores, dec_ids_by_keying, device, a, on_epoch=None):
    """Train one model on the decisions of several keyings (alternating batches)."""
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    model = MODELS[m]().to(device); new_head = NewHead().to(device)
    params = list(model.parameters()) + list(new_head.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    bs = 96; need = NEEDS[m]
    plan = [(k, ids) for k, ids in dec_ids_by_keying.items() if len(ids)]
    n_steps = a.epochs * sum(int(math.ceil(len(ids) / bs)) for _, ids in plan)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(1, n_steps), pct_start=0.15)
    rng = np.random.RandomState(a.seed)
    for ep in range(a.epochs):
        model.train(); batches = []
        for k, ids in plan:
            perm = rng.permutation(ids); batches += [(k, perm[i:i + bs]) for i in range(0, len(perm), bs)]
        rng.shuffle(batches); tot = 0.0
        for k, ids in batches:
            b = stores[k].batch(ids, need, device); logit = model(b)
            l = decision_ce(logit, b["y"], b["group"], new_head(b["qfeat"])) if a.loss == "ce" else pair_bce(logit, b["y"], 2.0)
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step(); sched.step(); tot += l.item()
        if a.verbose and (ep % 10 == 0 or ep == a.epochs - 1):
            print(f"      {m} epoch {ep}: loss {tot / max(1, len(batches)):.4f}")
        if on_epoch is not None:
            on_epoch(ep, tot / max(1, len(batches)), model, new_head)
    return model, new_head


@torch.no_grad()
def eval_curve_point(m, model, new_head, store, dec_ids, device, a, bs=256):
    """Decision-CE loss and pair AUC / AP of the current weights on dec_ids (monitoring only, never used for model selection)."""
    model.eval(); need = NEEDS[m]; tot, nb = 0.0, 0
    for i in range(0, len(dec_ids), bs):
        b = store.batch(np.asarray(dec_ids[i:i + bs]), need, device); logit = model(b)
        l = decision_ce(logit, b["y"], b["group"], new_head(b["qfeat"])) if a.loss == "ce" else pair_bce(logit, b["y"], 2.0)
        tot += float(l); nb += 1
    pp, _, _ = predict(m, model, new_head, store, dec_ids, device)
    mask = np.isin(store.pair_dec, dec_ids) & (store.y >= 0); auc, apv = auc_ap(store.y[mask], pp[mask])
    model.train()
    return dict(loss=tot / max(1, nb), auc=auc, ap=apv)


if __name__ == "__main__":
    main()
