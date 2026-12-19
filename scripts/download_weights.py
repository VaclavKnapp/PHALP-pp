#!/usr/bin/env python
"""Download every model PHALP++ needs into $PHALPPP_CACHE (default ~/.cache/phalppp).

    python scripts/download_weights.py                         # everything that can be fetched automatically
    python scripts/download_weights.py --smpl ~/Downloads/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl
    python scripts/download_weights.py --from-local /data/old_cache [--link]   # copy (or symlink) from existing folders
    python scripts/download_weights.py --check                 # only report what is present / missing

What is fetched, from where (each file stays under its own licence, see THIRD_PARTY_NOTICES.md):
  phalp     PHALP / HMAR assets and checkpoints          https://www.cs.utexas.edu/~pavlakos/phalp/ (PHALP's own downloader)
  smpl      SMPL neutral body model                      licence-gated: https://smpl.is.tue.mpg.de -> pass the file with --smpl
  yolo      Ultralytics YOLO11x-seg                      https://github.com/ultralytics/assets/releases
  face      InsightFace antelopev2 (detection+landmarks) https://github.com/deepinsight/insightface/releases (non-commercial)
  adaface   CVLface AdaFace IR-101 WebFace12M            https://huggingface.co/minchul/cvlface_adaface_ir101_webface12m
  clip      OpenAI CLIP ViT-B/16                         https://openaipublic.azureedge.net/clip/models/...
  clipreid  CLIP-ReID ViT-B/16 SIE+OLP MSMT17            authors' Google Drive release (needs `pip install gdown`)
  phalppp   PHALP++ memory reader + its appearance PCA   https://phalp-plus-plus.github.io/static/weights/
TransNetV2 weights ship with the `transnetv2-pytorch` pip package.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import shutil
import sys
import tempfile
import urllib.request
import zipfile

from phalppp import paths

PHALP_URL = "https://www.cs.utexas.edu/~pavlakos/phalp"
# ---------------------------------------------------------------------------------------------------------------------
# PHALP++ weights, served by the project page.  The sha256 sums are those of the files evaluated in the paper.
PHALPPP_RELEASE = "https://phalp-plus-plus.github.io/static/weights"
PHALPPP_ASSETS = {
    "bank_attn.pt": (f"{PHALPPP_RELEASE}/bank_attn.pt",
                     "42685f4a75e2a30cb036dbad929c7d121e88bea65a1b9847f7ac4c5b3e505122"),
    "appe_pca_clipreid.npz": (f"{PHALPPP_RELEASE}/appe_pca_clipreid.npz",
                              "bd4dee7d312fb0d60f3a258e0215629ca9bd15c7493b77ce3aaa7c25717f81ec"),
}
# ---------------------------------------------------------------------------------------------------------------------
CLIPREID_GDRIVE = {"vit_clipreid_sie_olp_msmt17.pth": "1sPZbWTv2_stXBGutjHMvE87pAbSAgVaz"}   # README of Syliz517/CLIP-ReID, ViT-CLIP-ReID-SIE-OLP / MSMT17
CLIP_B16_URL = "https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt"
YOLO_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/{name}"
ANTELOPEV2_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/antelopev2.zip"
ADAFACE_REPO = "minchul/cvlface_adaface_ir101_webface12m"

# sha256 of the files used for the paper results (checked with --verify)
SHA256 = {
    "phalp/3D/head_faces.npy": "6c64e99054d998259203e2f1889dd3448422fad3bdebc367da8a8a1ef091af0f",
    "phalp/3D/mean_std.npy": "8cabe619487e64d8c3acf0fc610cef05521c3857db842811b15cfbd4ce8524e5",
    "phalp/3D/smpl_mean_params.npz": "84e584c970136795717f3d9acf4dd8a5514f127c4af6bb18878f2d47c5f1fbcb",
    "phalp/3D/SMPL_to_J19.pkl": "a66e340412ebd320a5c694bee5fb2674f700736709bbdd93859e970f0e59f47c",
    "phalp/3D/texture.npz": "d5f677c0cdda60d143a64b40cdd5b1ca393da3b6a876f97e994c0c32a592ff79",
    "phalp/3D/bmap_256.npy": "761eb4b57a3134c1334ac9532695efa4d81fa93f8e72019c9ef871c179e16e3a",
    "phalp/3D/fmap_256.npy": "3507311124689065d5d7ab610b669f42a0adb145330a40601346a7fe40768168",
    "phalp/weights/hmar_v2_weights.pth": "6e47c70a55b1d5e961193f3432d8852bee2e5fd813a3c3b6e5bd743bc25b6983",
    "phalp/weights/pose_predictor.pth": "dfc0e36d675761cd5bdca719d2dc62a24b08cf9b776c3e50df04abb7ae2101ef",
    "phalp/weights/pose_predictor.yaml": "37468bc9836702ea0b43b5f91b5f118e71d155acdc7c106f5e73fb2ae63660f9",
    "yolo/yolo11x-seg.pt": "4e53a5f5fd3ee2ae3361c62169c6bb3ed4ae251dd0e57606e230955aa52d919c",
    "clipreid/vit_clipreid_sie_olp_msmt17.pth": "4b558a0fee208661164bc4feb4bfec4dab2ffe7cf30524523e5b2a41edc43aea",
    "adaface/cvlface_adaface_ir101_webface12m/pretrained_model/model.pt": "e312d79222d28027f146ed495e182e48fe0dddf404cdbbdabcccdbdd07cc3758",
    "insightface/models/antelopev2/scrfd_10g_bnkps.onnx": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
    "insightface/models/antelopev2/glintr100.onnx": "4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf",
}

# relative path in the cache -> (url, sha256 or None)
FILES = {
    "phalp": {f"phalp/3D/{f}": (f"{PHALP_URL}/{u}", None) for f, u in [
        ("head_faces.npy", "3D/head_faces.npy"), ("mean_std.npy", "3D/mean_std.npy"), ("smpl_mean_params.npz", "3D/smpl_mean_params.npz"),
        ("SMPL_to_J19.pkl", "3D/SMPL_to_J19.pkl"), ("texture.npz", "3D/texture.npz"), ("bmap_256.npy", "bmap_256.npy"), ("fmap_256.npy", "fmap_256.npy")]}
    | {f"phalp/weights/{f}": (f"{PHALP_URL}/weights/{u}", None) for f, u in [
        ("hmar_v2_weights.pth", "hmar_v2_weights.pth"), ("pose_predictor.pth", "pose_predictor_40006.ckpt"), ("pose_predictor.yaml", "config_40006.yaml")]}
    | {f"phalp/ava/{f}": (f"{PHALP_URL}/ava/{u}", None) for f, u in [("ava_labels.pkl", "ava_labels.pkl"), ("ava_class_mapping.pkl", "ava_class_mappping.pkl")]},
    "yolo": {"yolo/yolo11x-seg.pt": (YOLO_URL.format(name="yolo11x-seg.pt"), None)},
    "clip": {"clip/ViT-B-16.pt": (CLIP_B16_URL, "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f")},
    "phalppp": {f"phalppp/{k}": v for k, v in PHALPPP_ASSETS.items()},
}
ANTELOPEV2_FILES = ("1k3d68.onnx", "2d106det.onnx", "genderage.onnx", "glintr100.onnx", "scrfd_10g_bnkps.onnx")
GROUPS = ("phalp", "smpl", "yolo", "face", "adaface", "clip", "clipreid", "phalppp")
# alternative locations searched by --from-local (relative to each given folder)
ALIASES = {"clipreid/": ["reid/clipreid/", ""], "phalppp/": [""], "insightface/models/antelopev2": ["models/antelopev2", "antelopev2"],
           "adaface/": [""], "clip/": [""], "yolo/": [""]}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    print(f"  downloading {url}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    os.replace(tmp, dst)


def place(src, dst, link):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        os.remove(dst) if not os.path.isdir(dst) or os.path.islink(dst) else shutil.rmtree(dst)
    if link:
        os.symlink(os.path.abspath(src), dst)
    elif os.path.isdir(src):
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)
    print(f"  {'linked' if link else 'copied'} {src} -> {dst}")


def from_local(rel, roots):
    """First existing candidate for cache path `rel` inside the --from-local folders."""
    cands = [rel]
    for prefix, alts in ALIASES.items():
        if rel.startswith(prefix):
            cands += [a + rel[len(prefix):] if prefix.endswith("/") else a for a in alts]
    for root in roots:
        for c in cands:
            p = os.path.join(root, c)
            if os.path.exists(p):
                return p
    return None


class _ChumpyArray:
    """Stand-in for chumpy.Ch while unpickling the official SMPL file: keeps the pickled state, whose ``x`` is the array."""

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {})


class _SMPLUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return _ChumpyArray if module.split(".")[0] == "chumpy" else super().find_class(module, name)


def load_smpl(src):
    """-> (the model dict of an SMPL pkl with plain numpy / scipy arrays, whether the file stored chumpy arrays).
    The official file is a Python 2 pickle in which some arrays are chumpy objects; their values are read from the pickled
    state, so chumpy itself is not needed."""
    import numpy as np
    with open(src, "rb") as f:
        data = _SMPLUnpickler(f, encoding="latin1").load()
    if not isinstance(data, dict) or "v_template" not in data:
        raise RuntimeError(f"{src} is not an SMPL model pkl (expected the neutral model of 'SMPL for Python')")
    had_chumpy = False
    for k, v in list(data.items()):
        if isinstance(v, _ChumpyArray):
            if "x" not in v.__dict__:
                raise RuntimeError(f"{src}: cannot read the chumpy object stored under {k!r}; use the neutral model of "
                                   f"'SMPL for Python' from https://smpl.is.tue.mpg.de")
            data[k] = np.array(v.__dict__["x"]); had_chumpy = True
    return data, had_chumpy


def install_smpl(src, link=False, convert_only=False):
    """Install the licence-gated SMPL pkl as a plain Python 3 pickle of numpy / scipy arrays, which is what smplx reads.
    ``convert_only`` (--from-local): a file that is already plain is copied / linked as it is."""
    data, had_chumpy = load_smpl(src)
    if convert_only and not had_chumpy:
        place(src, paths.SMPL_PATH, link); return
    os.makedirs(os.path.dirname(paths.SMPL_PATH), exist_ok=True)
    if os.path.lexists(paths.SMPL_PATH):
        os.remove(paths.SMPL_PATH)                        # never write through a symlink into another cache
    with open(paths.SMPL_PATH, "wb") as f:
        pickle.dump(data, f)
    print(f"  SMPL {'converted' if had_chumpy else 'copied'} -> {paths.SMPL_PATH}")


def get_antelopev2(roots, link):
    dst = paths.cache("insightface", "models", "antelopev2")
    if all(os.path.isfile(os.path.join(dst, f)) for f in ANTELOPEV2_FILES):
        return True
    src = from_local("insightface/models/antelopev2", roots)
    if src:
        place(src, dst, link); return True
    with tempfile.TemporaryDirectory() as td:
        z = os.path.join(td, "antelopev2.zip"); fetch(ANTELOPEV2_URL, z)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(td)
        found = [os.path.join(r, f) for r, _, fs in os.walk(td) for f in fs if f.endswith(".onnx")]
        os.makedirs(dst, exist_ok=True)
        for p in found:                                   # the archive layout varies between releases: flatten
            shutil.move(p, os.path.join(dst, os.path.basename(p)))
    return all(os.path.isfile(os.path.join(dst, f)) for f in ANTELOPEV2_FILES)


def get_adaface(roots, link):
    dst = paths.cache("adaface", "cvlface_adaface_ir101_webface12m")
    if os.path.isfile(os.path.join(dst, "pretrained_model", "model.pt")):
        return True
    src = from_local("adaface/cvlface_adaface_ir101_webface12m", roots)
    if src:
        place(src, dst, link); return True
    from huggingface_hub import snapshot_download
    print(f"  downloading {ADAFACE_REPO}")
    snapshot_download(repo_id=ADAFACE_REPO, local_dir=dst)
    return os.path.isfile(os.path.join(dst, "pretrained_model", "model.pt"))


def get_clipreid(roots, link):
    ok = True
    for name, gid in CLIPREID_GDRIVE.items():
        dst = os.path.join(paths.CLIPREID_DIR, name)
        if os.path.isfile(dst):
            continue
        src = from_local(f"clipreid/{name}", roots)
        if src:
            place(src, dst, link); continue
        try:
            import gdown
        except ImportError:
            print(f"  ! {name}: `pip install gdown` (or download https://drive.google.com/file/d/{gid} manually to {dst})"); ok = False; continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        gdown.download(id=gid, output=dst, quiet=False)
        ok &= os.path.isfile(dst)
    return ok


def get_files(group, roots, link):
    ok = True
    for rel, (url, digest) in FILES[group].items():
        dst = paths.cache(rel)
        if not os.path.exists(dst):
            src = from_local(rel, roots)
            try:
                place(src, dst, link) if src else fetch(url, dst)
            except Exception as e:
                print(f"  ! {rel}: {e}"); ok = False; continue
    return ok


def verify_all():
    ok = True
    for rel, digest in list(SHA256.items()) + [(r, d) for g in FILES.values() for r, (_, d) in g.items() if d and r not in SHA256]:
        p = paths.cache(rel)
        if os.path.isfile(p):
            good = sha256(p) == digest; ok &= good
            print(f"  {'ok      ' if good else 'MISMATCH'} {rel}")
    return ok


def check():
    need = [paths.cache(r) for g in ("phalp", "yolo", "clip", "phalppp") for r in FILES[g]] + [paths.SMPL_PATH]
    need += [paths.cache("insightface", "models", "antelopev2", f) for f in ANTELOPEV2_FILES]
    need += [paths.cache("adaface", "cvlface_adaface_ir101_webface12m", "pretrained_model", "model.pt")]
    need += [os.path.join(paths.CLIPREID_DIR, n) for n in CLIPREID_GDRIVE]
    missing = [p for p in need if not os.path.exists(p)]
    print(f"cache: {paths.CACHE}\n  {len(need) - len(missing)} / {len(need)} files present")
    for p in missing:
        print(f"  missing: {os.path.relpath(p, paths.CACHE)}")
    return not missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=",".join(GROUPS), help=f"comma-separated subset of {','.join(GROUPS)}")
    ap.add_argument("--smpl", default=None, help="path to the SMPL neutral model pkl downloaded from https://smpl.is.tue.mpg.de")
    ap.add_argument("--from-local", action="append", default=[], metavar="DIR",
                    help="take files from an existing folder laid out like $PHALPPP_CACHE (repeatable); missing ones are downloaded")
    ap.add_argument("--link", action="store_true", help="with --from-local: symlink instead of copying")
    ap.add_argument("--verify", action="store_true", help="check sha256 sums against the files used for the paper (where known)")
    ap.add_argument("--check", action="store_true", help="only report which files are present")
    args = ap.parse_args()
    if args.check:
        return 0 if check() else 1
    groups = [g.strip() for g in args.only.split(",") if g.strip()]
    roots = [os.path.abspath(os.path.expanduser(r)) for r in args.from_local]
    print(f"PHALP++ cache: {paths.CACHE}")
    status = {}
    for g in groups:
        print(f"[{g}]")
        try:
            if g in FILES:
                status[g] = get_files(g, roots, args.link)
            elif g == "smpl":
                if args.smpl:
                    install_smpl(args.smpl)
                elif not os.path.isfile(paths.SMPL_PATH) and (src := from_local("phalp/3D/models/smpl/SMPL_NEUTRAL.pkl", roots)):
                    install_smpl(src, args.link, convert_only=True)     # an existing PHALP cache holds the chumpy pickle
                status[g] = os.path.isfile(paths.SMPL_PATH)
                if not status[g]:
                    print("  ! SMPL is licence-gated: register at https://smpl.is.tue.mpg.de, download the neutral model "
                          "(SMPL for Python, e.g. basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl) and re-run with --smpl <file>")
            elif g == "face":
                status[g] = get_antelopev2(roots, args.link)
            elif g == "adaface":
                status[g] = get_adaface(roots, args.link)
            elif g == "clipreid":
                status[g] = get_clipreid(roots, args.link)
            else:
                raise ValueError(f"unknown group {g!r}")
        except Exception as e:
            print(f"  ! {g}: {type(e).__name__}: {e}"); status[g] = False
    if args.verify:
        print("[verify]"); status["sha256"] = verify_all()
    print("summary: " + "  ".join(f"{g}={'ok' if v else 'MISSING'}" for g, v in status.items()))
    return 0 if all(status.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
