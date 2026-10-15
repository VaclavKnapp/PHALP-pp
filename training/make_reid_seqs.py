#!/usr/bin/env python
"""Fit a PCA-96 basis on re-id embeddings sampled over the training clips and write copies of the streams whose 'appe' column is
the projected re-id embedding, everything else unchanged (step 4 of training/README.md).

    python -m training.make_reid_seqs --seqs $PHALPPP_WORK/armem/seqs --raw $PHALPPP_WORK/armem/reid_raw \
        --out $PHALPPP_WORK/armem/seqs_clipreid --pca $PHALPPP_WORK/armem/appe_pca_clipreid.npz --fit-split train_v2
Train the reader on --out with --appe-pca <pca>; online, run the tracker with appearance.name=<same re-id model> so the bank and the
query carry the same 1280-d embedding that the stored PCA expects.
"""
import argparse, glob, os
import numpy as np

from phalppp.armem.pca import AppePCA
from eval.datasets import clips_of


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0]); ap.add_argument("--seqs", required=True); ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--pca", required=True); ap.add_argument("--fit-split", default="train_v2"); ap.add_argument("--dim", type=int, default=96)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    fit_clips = set(c.replace("/", "__") for c in clips_of(a.fit_split))
    files = sorted(glob.glob(os.path.join(a.seqs, "*.npz")))
    have = [f for f in files if os.path.isfile(os.path.join(a.raw, os.path.basename(f)))]
    print(f"{len(have)}/{len(files)} streams have re-id embeddings")
    rs = np.random.RandomState(0); sample = []
    for f in have:
        if os.path.basename(f)[:-4] not in fit_clips:
            continue
        R = np.load(os.path.join(a.raw, os.path.basename(f)))["reid"]
        sample.append(R[rs.choice(len(R), min(len(R), 60), replace=False)].astype(np.float32))
    pca = AppePCA(a.pca); var = pca.fit(np.concatenate(sample), dim=a.dim)
    print(f"PCA-{a.dim} on {sum(len(s) for s in sample)} vectors from {len(sample)} training clips, explained {var:.3f} -> {a.pca}")
    for f in have:
        z = dict(np.load(f, allow_pickle=True)); r = np.load(os.path.join(a.raw, os.path.basename(f)))
        assert len(r["t"]) == len(z["t"]) and (r["t"] == z["t"]).all(), f
        z["appe"] = pca(r["reid"].astype(np.float32)).astype(np.float16)
        np.savez(os.path.join(a.out, os.path.basename(f)), **z)
    print(f"wrote {len(have)} streams to {a.out}")


if __name__ == "__main__":
    main()
