"""Shot-boundary detectors: ``detect_cuts(frame_paths or video, read_frame) -> sorted list of cut frame indices``.

A cut index ``t`` means frame ``t`` is the first frame of a new shot (PHALP's
``list_of_shots`` convention).
"""
from __future__ import annotations

import logging
import os
from typing import Callable, List, Sequence

import cv2
import numpy as np

log = logging.getLogger(__name__)


def _write_tmp_video(frames: Sequence, read_frame: Callable, path: str, fps: float = 24.0) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    writer = None
    try:
        for f in frames:
            im = np.ascontiguousarray(read_frame(f))
            if writer is None:
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (im.shape[1], im.shape[0]))
            writer.write(im)
    finally:
        if writer is not None:
            writer.release()


def pyscenedetect_cuts(frames, read_frame, tmp_path, detector=None) -> List[int]:
    """What PHALP.get_list_of_shots does (temp video + PySceneDetect)."""
    from scenedetect import AdaptiveDetector, detect
    _write_tmp_video(frames, read_frame, tmp_path)
    try:
        scenes = detect(tmp_path, detector or AdaptiveDetector())
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
    idx = set()
    for s in scenes:
        for tc in s:
            idx.add(int(getattr(tc, "frame_num", None) if getattr(tc, "frame_num", None) is not None else tc.get_frames()))
    idx = sorted(idx)[1:-1]
    return [int(i) for i in idx if 0 < int(i) < len(frames)]


class TransNetV2Cuts:
    """TransNetV2 (Souček & Lokoč 2020) through the ``transnetv2-pytorch`` package.

    The network scores every frame on 48x27 RGB thumbnails; frames whose
    single-frame probability exceeds ``threshold`` start a new shot.
    """

    def __init__(self, threshold: float = 0.5, device: str = "cuda"):
        import torch
        from transnetv2_pytorch import TransNetV2
        self.threshold = float(threshold)
        self.device = device
        # The package flips torch into global deterministic mode in its constructor
        # (use_deterministic_algorithms, cudnn flags, CUBLAS_WORKSPACE_CONFIG).  That
        # would slow down and possibly break every other model in this process, so
        # snapshot the global state and restore it afterwards.
        snap = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic,
                torch.backends.cudnn.benchmark, os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
        try:
            self.model = TransNetV2().to(device).eval()
        finally:
            torch.use_deterministic_algorithms(snap[0])
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = snap[1], snap[2]
            if snap[3] is None:
                os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
            else:
                os.environ["CUBLAS_WORKSPACE_CONFIG"] = snap[3]
        self._torch = torch

    @staticmethod
    def _thumb(im):
        return cv2.cvtColor(cv2.resize(im, (48, 27), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

    def predict_frames(self, frames, read_frame):
        """Single-frame boundary probabilities (N,) using the package's own 100-frame windowing."""
        torch = self._torch
        thumbs = np.stack([self._thumb(read_frame(f)) for f in frames]).astype(np.uint8)   # (N, 27, 48, 3)
        single, _many = self.model.predict_frames(torch.from_numpy(thumbs).to(self.device), quiet=True)
        return single.cpu().numpy().reshape(-1)[:len(frames)]

    def __call__(self, frames, read_frame) -> List[int]:
        p = self.predict_frames(frames, read_frame)
        scenes = self.model.predictions_to_scenes(p, threshold=self.threshold)   # [start, end] per shot
        cuts = [int(sc[0]) for sc in scenes[1:]]
        return [c for c in cuts if 0 < c < len(frames)]
