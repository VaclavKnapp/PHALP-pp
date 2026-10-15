"""PCA basis of the memory-bank body appearance (the reader sees 96-d projections of the 1280-d CLIP-ReID features)."""
from __future__ import annotations

import os

import numpy as np

APPE_DIM = 96


class AppePCA:
    def __init__(self, path):
        self.path = path; self.mu = None; self.W = None
        if path and os.path.isfile(path):
            d = np.load(path); self.mu, self.W = d["mu"].astype(np.float32), d["W"].astype(np.float32)

    def ready(self):
        return self.W is not None

    def fit(self, X, dim=APPE_DIM, seed=0):
        X = np.asarray(X, np.float32)
        if len(X) > 3000:                                                       # thin SVD of a 3000 x D sample
            X = X[np.random.RandomState(seed).choice(len(X), 3000, replace=False)]
        mu = X.mean(0); Xc = X - mu
        _, s, vt = np.linalg.svd(Xc, full_matrices=False)
        self.mu, self.W = mu, vt[:dim].T.astype(np.float32)                   # (D, dim)
        var = float((s[:dim] ** 2).sum() / (s ** 2).sum())
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        np.savez(self.path, mu=self.mu, W=self.W, explained=var, n=len(X))
        return var

    def __call__(self, X):
        return ((np.asarray(X, np.float32) - self.mu) @ self.W).astype(np.float32)
