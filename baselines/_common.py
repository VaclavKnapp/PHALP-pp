"""Helpers shared by the baseline adapters (adapter contract in baselines/README.md).

Every adapter is run from the repository root as ``python -m baselines.<adapter> --source ... --out ...``.  Trackers with their
own Python environment are handled by :func:`maybe_reexec`: if ``$<NAME>_PYTHON`` points to another interpreter, the adapter
re-executes itself there (repository root on ``PYTHONPATH``); otherwise it runs in the current interpreter.  Third-party
repository checkouts (``$<NAME>_ROOT``) are imported with :func:`add_repo`, the one place where ``sys.path`` is extended --
that is how those research repositories are meant to be used (they are not pip-installable packages).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def baselines_dir(*parts: str) -> str:
    """Default home of baseline checkouts / checkpoints: ``$PHALPPP_BASELINES``, else ``$PHALPPP_WORK/baselines`` (./work/baselines)."""
    root = os.environ.get("PHALPPP_BASELINES")
    if not root:
        from phalppp.paths import work_dir
        root = work_dir("baselines")
    return os.path.join(os.path.abspath(os.path.expanduser(root)), *parts)


def env_path(var: str, *default_parts: str) -> str:
    """``$var`` if set, else ``baselines_dir(*default_parts)``."""
    v = os.environ.get(var)
    return os.path.abspath(os.path.expanduser(v)) if v else baselines_dir(*default_parts)


def default_yolo() -> str:
    """The person detector shared by PHALP++ and the detection-based baselines (YOLO11x-seg, $PHALPPP_CACHE/yolo)."""
    from phalppp.paths import YOLO_DIR
    return os.path.join(YOLO_DIR, "yolo11x-seg.pt")


def maybe_reexec(module: str, python_var: str, extra_env: dict | None = None) -> None:
    """Re-execute ``python -m baselines.<module> <argv>`` with the interpreter in ``$python_var`` (if set and different)."""
    py = os.environ.get(python_var)
    if not py or os.environ.get("_PHALPPP_BASELINE_CHILD") == module:
        return
    if os.path.realpath(py) == os.path.realpath(sys.executable):
        return
    if not os.path.exists(py):
        sys.exit(f"${python_var}={py} does not exist (see baselines/README.md)")
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["_PHALPPP_BASELINE_CHILD"] = module
    for k, v in (extra_env or {}).items():
        env.setdefault(k, v)
    os.execve(py, [py, "-m", f"baselines.{module}"] + sys.argv[1:], env)


def add_repo(path: str, var: str, sub: str = "") -> str:
    """Put a third-party repository checkout on ``sys.path`` (``$var`` names the checkout in the error message)."""
    p = os.path.join(path, sub) if sub else path
    if not os.path.isdir(p):
        sys.exit(f"{p} not found: clone the upstream repository and set ${var} (see baselines/README.md)")
    if p not in sys.path:
        sys.path.insert(0, p)
    return p


def contract_args(description: str) -> argparse.ArgumentParser:
    """The contract flags every adapter accepts (tracker-specific flags are added by the caller)."""
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="video file or folder of frames")
    ap.add_argument("--out", required=True, help="run folder; writes <out>/results/demo_<name>.pkl")
    ap.add_argument("--start-frame", type=int, default=0, help="first 0-based frame index (inclusive)")
    ap.add_argument("--end-frame", type=int, default=-1, help="last 0-based frame index (exclusive); -1 = to the end")
    return ap


def frame_iter(source: str, s: int = 0, e: int = -1, pil: bool = False):
    """Yield ``(frame_key, image)`` for 0-based indices s <= i < e (e < 0: to the end), one frame at a time.

    Keys: the file name for an image folder, ``f"{i+1:06d}.jpg"`` for a video.  Images are BGR ``np.ndarray`` (OpenCV), or RGB
    ``PIL.Image`` with ``pil=True`` (image files are then decoded by PIL, as the PIL-based upstream loaders do)."""
    import cv2
    s = max(0, int(s))
    if os.path.isdir(source):
        files = sorted(f for f in os.listdir(source) if f.lower().endswith(IMG_EXT))
        files = files[s:] if e < 0 else files[s:e]
        for f in files:
            p = os.path.join(source, f)
            if pil:
                from PIL import Image
                yield f, Image.open(p).convert("RGB")
            else:
                img = cv2.imread(p)
                assert img is not None, p
                yield f, img
    else:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video {source}")
        i = 0
        while i < s and cap.grab():          # sequential skip: frame-exact
            i += 1
        while e < 0 or i < e:
            ok, img = cap.read()
            if not ok:
                break
            if pil:
                from PIL import Image
                yield f"{i + 1:06d}.jpg", Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            else:
                yield f"{i + 1:06d}.jpg", img
            i += 1
        cap.release()


def prefetch(gen, n: int = 8):
    """Run a generator in a background thread with a bounded queue (decode / pre-process while the GPU works)."""
    import queue, threading
    q = queue.Queue(maxsize=n); END = object()

    def work():
        try:
            for item in gen:
                q.put(item)
        except BaseException as ex:          # surface reader errors in the main thread
            q.put(ex)
        q.put(END)
    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q.get()
        if item is END:
            return
        if isinstance(item, BaseException):
            raise item
        yield item


def clip_name(source: str) -> str:
    return os.path.splitext(os.path.basename(os.path.normpath(source)))[0]


def write_results(out_dir: str, source: str, out: dict, tag: str, t0: float, extra: str = "") -> str:
    """Write ``<out>/results/demo_<name>.pkl`` and print the contract's one-line summary."""
    import joblib
    os.makedirs(os.path.join(out_dir, "results"), exist_ok=True)
    pkl = os.path.join(out_dir, "results", f"demo_{clip_name(source)}.pkl")
    joblib.dump(out, pkl)
    n = len(out); ids = {t for v in out.values() for t in v["tracked_ids"]}
    dt = time.time() - t0; h, rem = divmod(int(dt), 3600); m, s = divmod(rem, 60)
    print(f"{tag}: {n} frames, {len(ids)} ids{extra}, time elapsed : {h}:{m:02d}:{s:02d} ({dt / max(1, n):.3f} s/frame) -> {pkl}", flush=True)
    return pkl


def detr_preprocess(img_bgr, dev, short: int = 800, long: int = 1536):
    """MeMOTR / SambaMOTR input (their data/seq_dataset.SeqDataset): BGR->RGB, cv2 resize short side 800 (long side <= 1536),
    ImageNet normalisation; returns a CHW float tensor on ``dev``."""
    import cv2, torch
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    scale = short / min(h, w)
    if max(h, w) * scale > long:
        scale = long / max(h, w)
    img = cv2.resize(img, (int(w * scale), int(h * scale)))
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(3, 1, 1)
    t = torch.from_numpy(img).to(dev, non_blocking=True).permute(2, 0, 1).float().div_(255.0)
    return (t - mean) / std
