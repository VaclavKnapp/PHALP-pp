#!/usr/bin/env python
"""Body re-id embeddings for every observation of the memory-reader streams (step 3 of training/README.md).

    CUDA_VISIBLE_DEVICES=g python -m training.add_reid_feats --seqs $PHALPPP_WORK/armem/seqs --out $PHALPPP_WORK/armem/reid_raw \
        --model clipreid_msmt17_sie [--shard i --nshard 4]

Reads each clip's frames once, in order, crops every observation box (xywh, source pixels) and stores the L2-normalised embedding
(f16) as <out>/<clip>.npz {reid (N, D), t (N,)} aligned row-for-row with the stream.  Clips already done are skipped.
The next step (training.make_reid_seqs) fits the PCA and writes stream copies whose 'appe' is the re-id PCA.  Frames are read from
the clip's source (eval.datasets.resolve), so the dataset must be in place under $PHALPPP_DATA.
"""
import argparse, glob, json, os, time
import cv2
import numpy as np

from eval.datasets import clip_range, resolve


def frame_iter(clip, ts):
    """yield (t, bgr) for the sorted PHALP times ts (0-based processed-frame index), reading sequentially."""
    src = resolve(clip)[0]; r = clip_range(clip); off = r[0] if r else 0
    want = set(int(t) for t in ts); tmax = max(want)
    if os.path.isdir(src):
        files = sorted(glob.glob(os.path.join(src, "*.jpg")))
        for t in sorted(want):
            i = off + t
            if 0 <= i < len(files):
                yield t, cv2.imread(files[i])
    else:
        cap = cv2.VideoCapture(src)
        for t in range(tmax + 1):
            ok, img = cap.read()
            if not ok:
                break
            if t in want:
                yield t, img


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0]); ap.add_argument("--seqs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="clipreid_msmt17_sie"); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    from phalppp.tracker.appearance import build_appearance
    enc = build_appearance(a.model, device="cuda")
    files = sorted(glob.glob(os.path.join(a.seqs, "*.npz")))
    sizes = [(os.path.getsize(f), f) for f in files]; sizes.sort(reverse=True)
    mine = [f for i, (_, f) in enumerate(sizes) if i % a.nshard == a.shard]             # big clips spread over the shards
    for f in mine:
        o = os.path.join(a.out, os.path.basename(f))
        if os.path.isfile(o):
            continue
        z = np.load(f, allow_pickle=True); meta = json.loads(str(z["meta"])); clip = meta["clip"]
        t = z["t"].astype(np.int64); bb = z["bbox"].astype(np.float32); t0 = time.time()
        E = None; by_t = {}
        for i, ti in enumerate(t):
            by_t.setdefault(int(ti), []).append(i)
        done = 0
        for ti, img in frame_iter(clip, list(by_t)):
            rows = by_t[ti]; b = bb[rows]; xyxy = np.c_[b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]]
            e = enc(img, xyxy)
            if E is None:
                E = np.zeros((len(t), e.shape[1]), np.float16)
            E[rows] = e.astype(np.float16); done += len(rows)
        if E is None:
            print(f"  {clip}: no frames read, skipped", flush=True); continue
        np.savez(o + ".tmp.npz", reid=E, t=t); os.replace(o + ".tmp.npz", o)
        print(f"  {clip:<50} {done}/{len(t)} obs embedded ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
