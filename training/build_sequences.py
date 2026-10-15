#!/usr/bin/env python
"""Identity-labelled observation streams for training the memory reader (step 2 of training/README.md).

Reads the per-frame output pkl of a finished PHALP++ collection run (the record of every confirmed track that was
*detected* in the frame carries its bbox, HMAR appearance, face embedding + quality, 3D camera translation and the shot
flag) and the clip's ground truth, labels every observation with a GT identity (Hannah: inside-GT ratio >= 0.5 and
unique, like phalppp.tracker.learned_assoc.GTOracle; box-GT datasets: per-frame Hungarian on IoU >= 0.5), and writes one compact npz
per clip:

    t, tid, gt, bbox, conf, face (512, f16), face_q, face_q_det, face_size, face_frontal, appe (PCA-96 of HMAR, f16),
    cam (3), frame table (ft, fshot, fgt: cut flag and number of GT boxes per processed frame; -1 = frame not labelled)

    python -m training.build_sequences --variant collect --split train_v2 [--clips ...] [--out $PHALPPP_WORK/armem/seqs]
        [--pca $PHALPPP_WORK/armem/appe_pca_hmar.npz] [--pca-fit-clips 80] [--force]

The decision matrices (cut / re-id events, GT-keyed and tracker-keyed histories, bank re-simulation) are built from these
files by phalppp.armem.seqdata; the HMAR appearance PCA basis (--pca) is fitted once (on --pca-fit-clips clips spread over the
datasets, or on the first clip processed) and reused afterwards.  The released reader replaces this appearance column by CLIP-ReID
features (training.add_reid_feats + training.make_reid_seqs).  Training-side splits only.
"""
from __future__ import annotations

import argparse, json, os, re, time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import joblib
import numpy as np

from phalppp.armem.pca import APPE_DIM, AppePCA
from phalppp.paths import work_dir
from eval import metrics as et                                     # numpy._core shim + GT loader
from eval.datasets import clips_of, dataset_of, pred_name, resolve

RUNS = work_dir("runs")
OUT = work_dir("armem", "seqs")
PCA_PATH = work_dir("armem", "appe_pca_hmar.npz")


def _num(k):
    m = re.findall(r"\d+", os.path.splitext(os.path.basename(k))[0])
    return int(m[-1]) if m else 0


def find_pred(variant, clip, fallback=()):
    """Results pkl of a finished run of `clip` ($PHALPPP_WORK/runs/<variant>/<clip>/results/demo_<name>.pkl), first variant that has one."""
    for v in (variant,) + tuple(fallback):
        p = os.path.join(RUNS, v, clip, "results", pred_name(resolve(clip)[0]))
        if os.path.isfile(p):
            return p, v
    return None, None


# --------------------------------------------------------------------------- labels
def label_frame(gt_bb, gt_ids, det_bb, mode):
    """GT identity per detection box (-1 = none / ambiguous)."""
    n = len(det_bb)
    lab = -np.ones(n, np.int64)
    if n == 0 or len(gt_bb) == 0:
        return lab
    inter = et._bbox_intersection(np.asarray(gt_bb, np.float64), np.asarray(det_bb, np.float64))     # (G, N)
    if mode == "iob_gt":
        iob = inter / np.maximum(1e-6, (gt_bb[:, 2] * gt_bb[:, 3])[:, None])
        for j in range(n):
            inside = np.where(iob[:, j] >= 0.5)[0]
            if len(inside) == 1:
                lab[j] = int(gt_ids[inside[0]])
        return lab
    area_g = (gt_bb[:, 2] * gt_bb[:, 3])[:, None]; area_d = (det_bb[:, 2] * det_bb[:, 3])[None, :]
    iou = inter / np.maximum(1e-6, area_g + area_d - inter)
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(-iou)
    for i, j in zip(r, c):
        if iou[i, j] >= 0.5:
            lab[j] = int(gt_ids[i])
    return lab


# --------------------------------------------------------------------------- appearance PCA
# --------------------------------------------------------------------------- extraction
def extract(pred_pkl, gt_pkl, clip, match_mode, pca: AppePCA, fps=None):
    raw = joblib.load(pred_pkl)
    gt = et._load_gt(gt_pkl)
    keys = sorted(raw, key=_num)
    rows = {k: [] for k in ("t", "tid", "gt", "conf", "face_q", "face_q_det", "face_size", "face_frontal")}
    bbox, face, appe_raw, cam = [], [], [], []
    ft, fshot, fgt = [], [], []
    img_hw = None
    for k in keys:
        rec = raw[k]; t = int(rec["time"]); base = os.path.basename(k)
        g = gt.get(base)
        ft.append(t); fshot.append(int(rec.get("shot", 0))); fgt.append(len(g[0]) if g is not None else -1)
        tt = rec.get("tracked_time", [])
        idx = [i for i, x in enumerate(tt) if int(x) == 0]
        if not idx:
            continue
        if img_hw is None and rec.get("size"):
            img_hw = [int(v) for v in rec["size"][0]]
        bb = np.asarray([rec["bbox"][i] for i in idx], np.float64).reshape(-1, 4)
        lab = label_frame(*(g if g is not None else (np.zeros((0, 4)), [])), bb, match_mode) if g is not None else -np.ones(len(idx), np.int64)
        for j, i in enumerate(idx):
            ed = rec["extra_data"][i] if i < len(rec.get("extra_data", [])) else None
            ed = ed if isinstance(ed, dict) else {}
            fe = ed.get("face_emb")
            fe = np.asarray(fe, np.float32).reshape(-1) if fe is not None else np.zeros(512, np.float32)
            if fe.size != 512:
                fe = np.zeros(512, np.float32)
            rows["t"].append(t); rows["tid"].append(int(rec["tid"][i])); rows["gt"].append(int(lab[j]))
            rows["conf"].append(float(rec["conf"][i]) if i < len(rec.get("conf", [])) else 1.0)
            rows["face_q"].append(float(ed.get("face_quality", 0.0) or 0.0)); rows["face_q_det"].append(float(ed.get("face_quality_det", 0.0) or 0.0))
            rows["face_size"].append(float(ed.get("face_min_side", 0.0) or 0.0)); rows["face_frontal"].append(float(ed.get("face_frontal", 0.0) or 0.0))
            bbox.append(bb[j]); face.append(fe)
            a = np.asarray(rec["appe"][i], np.float32).reshape(-1) if i < len(rec.get("appe", [])) else np.zeros(4096, np.float32)
            appe_raw.append(a if a.size == 4096 else np.zeros(4096, np.float32))
            c = np.asarray(rec["camera"][i], np.float32).reshape(-1) if i < len(rec.get("camera", [])) else np.zeros(3, np.float32)
            cam.append(c if c.size == 3 else np.zeros(3, np.float32))
    n = len(rows["t"])
    out = {k: np.asarray(v, np.int64 if k in ("t", "tid", "gt") else np.float32) for k, v in rows.items()}
    out["bbox"] = np.asarray(bbox, np.float32).reshape(-1, 4)
    out["face"] = np.asarray(face, np.float32).reshape(-1, 512).astype(np.float16)
    out["cam"] = np.asarray(cam, np.float32).reshape(-1, 3)
    A = np.asarray(appe_raw, np.float32).reshape(-1, 4096)
    if not pca.ready():
        var = pca.fit(A)
        print(f"  fitted appearance PCA-{APPE_DIM} on {len(A)} vectors of {clip} (explained {var:.3f}) -> {pca.path}")
    out["appe"] = (pca(A) if n else np.zeros((0, APPE_DIM), np.float32)).astype(np.float16)
    out["ft"] = np.asarray(ft, np.int64); out["fshot"] = np.asarray(fshot, np.int64); out["fgt"] = np.asarray(fgt, np.int64)
    out["meta"] = json.dumps({"clip": clip, "dataset": dataset_of(clip), "match_mode": match_mode, "pred": pred_pkl, "gt": gt_pkl,
                              "img_hw": img_hw, "n_obs": n, "n_frames": len(keys), "n_labelled": int((out["gt"] >= 0).sum()),
                              "n_cuts": int(sum(1 for s in fshot[1:] if s == 1)), "fps": fps})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--variant", default="collect", help="collection run under $PHALPPP_WORK/runs/<variant>")
    ap.add_argument("--split", default="train_v2", help="split of eval/splits.json (comma-separated for several)"); ap.add_argument("--clips", nargs="*")
    ap.add_argument("--fallback-variants", nargs="*", default=[], help="runs of these variants are used when the primary variant has none for a clip")
    ap.add_argument("--out", default=OUT); ap.add_argument("--force", action="store_true")
    ap.add_argument("--pca", default=PCA_PATH, help="HMAR appearance PCA basis (fitted here if missing)")
    ap.add_argument("--pca-fit-clips", type=int, default=0, help="fit the PCA basis (if missing) on vectors sampled from this many clips spread over the datasets")
    a = ap.parse_args()
    clips = a.clips or [c for s in a.split.split(",") for c in clips_of(s)]
    pca = AppePCA(a.pca); os.makedirs(a.out, exist_ok=True)
    if not pca.ready() and a.pca_fit_clips > 0:                  # fit the appearance basis on a sample spread over many clips / datasets
        rs = np.random.RandomState(0); pool = []
        by_ds = {}
        for c in clips:
            by_ds.setdefault(dataset_of(c), []).append(c)
        picks = [c for ds in sorted(by_ds) for c in list(rs.permutation(by_ds[ds]))[:max(1, a.pca_fit_clips // max(1, len(by_ds)))]]
        for c in picks:
            pred, _ = find_pred(a.variant, c, a.fallback_variants)
            if pred is None:
                continue
            try:
                raw = joblib.load(pred)
            except Exception:
                continue
            A = [np.asarray(v, np.float32).reshape(-1) for rec in raw.values() for v in rec.get("appe", [])]
            A = [x for x in A if x.size == 4096]
            if A:
                pool.append(np.stack(A)[rs.choice(len(A), min(300, len(A)), replace=False)])
        if pool:
            var = pca.fit(np.concatenate(pool))
            print(f"  fitted appearance PCA-{APPE_DIM} on {sum(len(x) for x in pool)} vectors from {len(pool)} clips of {len(by_ds)} datasets (explained {var:.3f}) -> {pca.path}")
    done, missing = [], []
    for clip in clips:
        dst = os.path.join(a.out, clip.replace("/", "__") + ".npz")
        pred, v = find_pred(a.variant, clip, a.fallback_variants)
        if pred is None:
            missing.append(clip); continue
        if os.path.isfile(dst) and not a.force and os.path.getmtime(dst) >= os.path.getmtime(pred):
            done.append(clip); continue
        _, gt, mode = resolve(clip)
        if not os.path.isfile(gt):
            print(f"  no GT for {clip}: {gt}"); missing.append(clip); continue
        t0 = time.time()
        try:
            d = extract(pred, gt, clip, mode, pca)
        except Exception as e:                                   # a half-written pkl of a running job
            print(f"  FAILED {clip} ({v}): {e}"); missing.append(clip); continue
        np.savez_compressed(dst, **d)
        m = json.loads(d["meta"])
        print(f"  {clip:<45} [{v}] obs {m['n_obs']:>6} labelled {m['n_labelled']:>6} frames {m['n_frames']:>5} cuts {m['n_cuts']:>3}  {time.time() - t0:.0f}s")
        done.append(clip)
    print(f"{len(done)} clips ready in {a.out}; {len(missing)} without a prediction yet" + (": " + " ".join(missing[:12]) + (" ..." if len(missing) > 12 else "") if missing else ""))


if __name__ == "__main__":
    main()
