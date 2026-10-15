"""Shared fixtures: a config factory, a fake PHALP feature backend, and a
synthetic detection generator so the association logic can be exercised
without Detectron2 / HMAR / InsightFace."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf


from phalppp.phalp.configs.base import FullConfig  # noqa: E402
from phalppp.phalp.external.deep_sort_ import nn_matching  # noqa: E402
from phalppp.phalp.external.deep_sort_.detection import Detection  # noqa: E402
from phalppp.phalp.external.deep_sort_.tracker import Tracker  # noqa: E402

UV_HW = 256          # Track.update hard-codes 256x256 UV maps
FACE_DIM = 512
APPE_DIM = 4096
POSE_DIM = 229
H, W = 720, 1280


def make_cfg(mode="phalp_plus", **overrides):
    cfg = OmegaConf.structured(FullConfig())
    cfg.phalp.mode = mode
    cfg.phalp.past_lookback = 3
    cfg.phalp.n_init = 3
    cfg.phalp.max_age_track = 50
    cfg.phalp.track_history = 7
    cfg.phalp.predict = "TPL"
    cfg.render.enable = False
    cfg.use_gt = False
    cfg.verbose = False
    if mode == "phalp_plus":
        cfg.memory.enabled = True
        cfg.face.enabled = True
    for k, v in overrides.items():
        OmegaConf.update(cfg, k, v)
    return cfg


class FakePHALP:
    """Minimal stand-in for the feature/prediction backend used by the
    tracker: identity predictors and a closed-form texture distance."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device("cpu")

    def get_pose_distance(self, track_pose, detect_pose):
        track_pose, detect_pose = np.asarray(track_pose), np.asarray(detect_pose)
        if self.cfg.phalp.pose_distance == "smpl":
            track_pose = track_pose[:, :-3]
            detect_pose = detect_pose[:, :-3]
        if len(track_pose) == 0 or len(detect_pose) == 0:
            return np.zeros((len(track_pose), len(detect_pose)))
        a2, b2 = np.square(track_pose).sum(axis=1), np.square(detect_pose).sum(axis=1)
        r2 = -2.0 * np.dot(track_pose, detect_pose.T) + a2[:, None] + b2[None, :]
        return np.clip(r2, 0.0, float(np.inf))

    def get_uv_distance_batch(self, t_uvs, d_uvs, pairs_i, pairs_j, chunk=64):
        t_uvs, d_uvs = np.asarray(t_uvs), np.asarray(d_uvs)
        pairs_i, pairs_j = np.asarray(pairs_i), np.asarray(pairs_j)
        dist = np.zeros(pairs_i.size)
        cov = np.zeros(pairs_i.size)
        for k, (i, j) in enumerate(zip(pairs_i, pairs_j)):
            t, d = t_uvs[i], d_uvs[j]
            m = (t[3] > 0.5) & (d[3] > 0.5)
            if not m.any():
                continue
            et = np.array([t[c][m].mean() for c in range(3)])
            ed = np.array([d[c][m].mean() for c in range(3)])
            dist[k] = 100.0 * float(np.sum((et - ed) ** 2))
            cov[k] = m.sum() / UV_HW / UV_HW / 2
        return dist, cov

    def forward_for_tracking(self, vectors, attibute="A", time=1):
        if attibute == "P":
            p_features = np.asarray(vectors[0])
            return torch.from_numpy(np.ascontiguousarray(p_features[:, -1, :])).float()
        if attibute == "L":
            l_features = np.asarray(vectors[0])
            last = l_features[:, -1, :].copy()
            # [j2d(90), x_p_, y_p_, depth, x_pi, y_pi, n_pi, 1, 1, 0]
            last[:, 90:] = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0])
            return torch.from_numpy(last).float()
        raise ValueError(attibute)


class World:
    """Synthetic identities with stable appearance / pose / face / texture."""

    def __init__(self, n_people=4, seed=0):
        self.rng = np.random.RandomState(seed)
        self.appe = self.rng.randn(n_people, APPE_DIM).astype(np.float32) * 300.0
        self.pose = self.rng.randn(n_people, POSE_DIM).astype(np.float32) * 0.2
        self.face = self.rng.randn(n_people, FACE_DIM).astype(np.float32)
        self.face /= np.linalg.norm(self.face, axis=1, keepdims=True)
        self.rgb = self.rng.uniform(0.2, 0.8, size=(n_people, 3)).astype(np.float32)

    def det(self, t, person, x, y, face=True, face_q=0.8, conf=0.95,
            appe=None, face_emb=None, loca_nan=False, face_size=50.0):
        """Detection of ``person`` at normalised image position (x, y)."""
        noise = self.rng.randn
        appe_v = (self.appe[person] if appe is None else appe) + noise(APPE_DIM).astype(np.float32) * 3.0
        pose_v = self.pose[person] + noise(POSE_DIM).astype(np.float32) * 0.01
        pose_v[-3:] = [0.0, 0.0, 1.0]
        j2d = np.tile(np.array([x, y], dtype=np.float32), (45, 1)).reshape(-1)
        cam = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        loca_v = np.concatenate([j2d, cam, cam, cam]).astype(np.float32)
        if loca_nan:
            loca_v[:] = np.nan
        uv = np.zeros((4, UV_HW, UV_HW), dtype=np.float32)
        uv[:3] = self.rgb[person][:, None, None]
        uv[3] = 1.0
        if face:
            f = (self.face[person] if face_emb is None else face_emb) + noise(FACE_DIM).astype(np.float32) * 0.02
            f /= np.linalg.norm(f)
            extra = {"face_emb": f.astype(np.float32), "face_quality": float(face_q),
                     "face_bbox": np.array([x * W - 20, y * H - 90, x * W + 20, y * H - 40], dtype=np.float32),
                     "face_min_side": float(face_size)}
        else:
            extra = {"face_emb": np.zeros(FACE_DIM, dtype=np.float32), "face_quality": 0.0,
                     "face_bbox": None}
        bw, bh = 100.0, 200.0
        bbox = np.array([x * W - bw / 2, y * H - bh / 2, bw, bh], dtype=np.float64)
        data = {
            "bbox": bbox, "mask": [], "conf": float(conf),
            "appe": appe_v, "pose": pose_v, "loca": loca_v, "uv": uv,
            "embedding": np.zeros(8, dtype=np.float32),
            "center": np.array([x * W, y * H]), "scale": np.array([bw, bh]),
            "smpl": {}, "camera": cam.copy(), "camera_bbox": cam.copy(),
            "3d_joints": np.zeros((45, 3), dtype=np.float32), "2d_joints": j2d.copy(),
            "size": [H, W], "img_path": f"{t:06d}.jpg", "img_name": f"{t:06d}.jpg",
            "class_name": 0, "time": int(t), "ground_truth": int(person),
            "annotations": [], "extra_data": extra,
        }
        return Detection(data)


def make_tracker(cfg):
    backend = FakePHALP(cfg)
    metric = nn_matching.NearestNeighborDistanceMetric(cfg, cfg.phalp.hungarian_th, cfg.phalp.past_lookback)
    return Tracker(cfg, metric, max_age=cfg.phalp.max_age_track, n_init=cfg.phalp.n_init,
                   phalp_tracker=backend, dims=[APPE_DIM, APPE_DIM, 99])


def step(tracker, dets, t, shot=0):
    tracker.cfg.phalp.shot = int(shot)
    tracker.predict()
    tracker.update(dets, t, f"{t:06d}.jpg", int(shot))
    # confirmed tracks matched at this frame -- what the output writer reports
    return {t_.track_id: t_ for t_ in tracker.tracks if t_.is_confirmed() and t_.time_since_update == 0}


@pytest.fixture
def world():
    return World()
