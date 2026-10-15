"""Single place for every on-disk location PHALP++ uses.

All model weights live under one cache directory, ``$PHALPPP_CACHE`` (default ``~/.cache/phalppp``)::

    $PHALPPP_CACHE/
        phalp/3D/...                     PHALP / HMAR assets (+ models/smpl/SMPL_NEUTRAL.pkl, licence-gated)
        phalp/weights/...                HMAR and pose-predictor checkpoints
        yolo/yolo11x-seg.pt              person detector (Ultralytics)
        insightface/models/antelopev2/   face detector + landmarks (InsightFace)
        adaface/cvlface_adaface_ir101_webface12m/   face recogniser (CVLface AdaFace IR-101)
        clip/ViT-B-16.pt                 OpenAI CLIP ViT-B/16 (base of CLIP-ReID)
        clipreid/vit_clipreid_sie_olp_msmt17.pth    CLIP-ReID body re-id weights
        phalppp/bank_attn.pt             PHALP++ learned memory reader
        phalppp/appe_pca_clipreid.npz    its appearance PCA basis

``scripts/download_weights.py`` fills this directory.  Benchmark data is located through ``$PHALPPP_DATA`` (see eval/README.md).
"""
from __future__ import annotations

import os

CACHE = os.path.abspath(os.path.expanduser(os.environ.get("PHALPPP_CACHE", "~/.cache/phalppp")))


def cache(*parts: str) -> str:
    return os.path.join(CACHE, *parts)


PHALP_DIR = cache("phalp")
SMPL_PATH = cache("phalp", "3D", "models", "smpl", "SMPL_NEUTRAL.pkl")
YOLO_DIR = cache("yolo")
INSIGHTFACE_ROOT = cache("insightface")              # FaceAnalysis(root=...) -> <root>/models/<name>
ADAFACE_DIR = cache("adaface")
CLIP_BASE = cache("clip", "ViT-B-16.pt")
CLIPREID_DIR = cache("clipreid")
PHALPPP_WEIGHTS = cache("phalppp")
ARMEM_MODEL = cache("phalppp", "bank_attn.pt")
APPE_PCA = cache("phalppp", "appe_pca_clipreid.npz")


def resolve_weight(path: str | None) -> str | None:
    """Config paths may be absolute, relative to the working directory, or relative to the cache (``phalppp/bank_attn.pt``)."""
    if not path:
        return path
    p = os.path.expanduser(str(path))
    if os.path.isabs(p) or os.path.exists(p):
        return p
    return cache(p)


def data_root() -> str:
    """Root of the benchmark datasets (``$PHALPPP_DATA``, default ``./data``)."""
    return os.path.abspath(os.path.expanduser(os.environ.get("PHALPPP_DATA", "data")))


def work_dir(*parts: str) -> str:
    """Root for generated experiment files (tracker runs, sequences, trained models): ``$PHALPPP_WORK``, default ``./work``."""
    return os.path.join(os.path.abspath(os.path.expanduser(os.environ.get("PHALPPP_WORK", "work"))), *parts)
