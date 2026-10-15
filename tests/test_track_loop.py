"""Smoke test of ``PHALP.track()`` -- the per-frame bookkeeping, back-fill,
merge relabelling, shot handling and partial-result saving -- with the
detector / HMAR / predictors replaced by the synthetic world.

Detectron2 is imported lazily by the release and is not needed here."""
import os
import sys
import types

import numpy as np
import pytest
import torch

from conftest import H, W, FakePHALP, World, make_cfg


pytest.importorskip("scenedetect")
pytest.importorskip("pycocotools.mask")

from phalppp.phalp.trackers.PHALP import PHALP  # noqa: E402


class _FakeIO:
    def __init__(self, cfg, n_frames):
        self.cfg = cfg
        self.n_frames = n_frames
        self.closed = 0

    def get_frames_from_source(self):
        return {"list_of_frames": [f"/fake/{t:06d}.jpg" for t in range(self.n_frames)],
                "additional_data": {}, "video_name": "synthetic"}

    @staticmethod
    def read_frame(frame_path):
        return np.zeros((H, W, 3), dtype=np.uint8)

    def close_video(self):
        self.closed += 1


class LoopPHALP(PHALP):
    """PHALP with every model replaced by the synthetic world."""

    def __init__(self, cfg, world, script, shots=(), fail_at=None):
        torch.nn.Module.__init__(self)
        self.cfg = cfg
        self.device = torch.device("cpu")
        self.world = world
        self.script = script          # frame -> list of (person, x, y, kwargs)
        self.shots = list(shots)
        self.fail_at = fail_at
        self.visualizer = None
        self.detector_x = None
        self.io_manager = _FakeIO(cfg, max(script) + 1)
        self._backend = FakePHALP(cfg)
        self.default_setup()

    # --- replaced stages -------------------------------------------------
    def get_detections(self, image, frame_name, t_, additional_data=None, measurments=None):
        n = len(self.script.get(t_, []))
        z = np.zeros((n, 4))
        return z, z, np.zeros((n, 2, 2), dtype=bool), np.ones(n), np.zeros(n, dtype=int), [1] * n, [[]] * n

    def get_human_features(self, image, seg_mask, bbox, bbox_pad, score, frame_name, cls_id, t_, measurments, gt=1, ann=None, extra_data=None):
        if self.fail_at is not None and t_ == self.fail_at:
            raise RuntimeError("boom")
        dets = []
        for person, x, y, kw in self.script.get(t_, []):
            d = self.world.det(t_, person, x, y, **kw)
            d.detection_data["img_path"] = frame_name
            dets.append(d)
        return dets

    def get_list_of_shots(self, list_of_frames):
        return self.shots

    def get_pose_distance(self, a, b):
        return self._backend.get_pose_distance(a, b)

    def get_uv_distance_batch(self, *a, **k):
        return self._backend.get_uv_distance_batch(*a, **k)

    def forward_for_tracking(self, *a, **k):
        return self._backend.forward_for_tracking(*a, **k)


def _loop_cfg(tmp_path, **over):
    cfg = make_cfg("phalp_plus", **over)
    cfg.video.output_dir = str(tmp_path)
    cfg.video.source = "synthetic.mp4"
    cfg.base_tracker = "PHALPPlus"
    cfg.track_dataset = "demo"
    cfg.detect_shots = True
    return cfg


def _ids_per_frame(out):
    return {os.path.basename(k): sorted(v["tracked_ids"]) for k, v in out.items()}


def test_track_loop_backfill_reid_merge_and_relabel(tmp_path, world):
    script = {}
    for t in range(10):                                   # two people
        script[t] = [(0, 0.2, 0.5, {}), (1, 0.8, 0.5, {})]
    for t in range(10, 26):                               # person 0 gone
        script[t] = [(1, 0.8, 0.5, {})]
    for t in range(26, 31):                               # back, no face -> fragment
        script[t] = [(1, 0.8, 0.5, {}), (0, 0.5, 0.3, {"face": False})]
    for t in range(31, 36):                               # face visible -> merge
        script[t] = [(1, 0.8, 0.5, {}), (0, 0.5, 0.3, {})]
    cfg = _loop_cfg(tmp_path)
    phalp = LoopPHALP(cfg, world, script)
    out, pkl_path = phalp.track()

    assert os.path.isfile(pkl_path)
    ids = _ids_per_frame(out)
    # back-fill: tentative frames of the two first tracks are written out
    assert ids["000000.jpg"] == [1, 2] and ids["000002.jpg"] == [1, 2]
    # fragment (id 3) was relabelled to id 1 everywhere; no id twice in a frame
    for fname, rec in out.items():
        assert len(rec["tid"]) == len(set(rec["tid"])), fname
        assert 3 not in rec["tid"]
        assert len(rec["tid"]) == len(rec["bbox"]) == len(rec["tracked_time"]) == len(rec["conf"])
    for t in range(26, 36):
        assert ids[f"{t:06d}.jpg"] == [1, 2], t
    for t in range(10, 26):
        assert ids[f"{t:06d}.jpg"] == [2], t
    # the re-anchored / relabelled frames carry the right boxes
    rec = out["/fake/000028.jpg"]
    i = rec["tid"].index(1)
    assert rec["tracked_time"][i] == 0 and abs(rec["bbox"][i][0] - (0.5 * W - 50)) < 1e-6
    assert phalp.io_manager.closed == 1
    assert "memory_diag" not in rec


def test_track_loop_merge_of_tentative_fragment_backfills_old_id(tmp_path, world):
    script = {}
    for t in range(6):
        script[t] = [(0, 0.2, 0.5, {})]
    for t in range(6, 20):
        script[t] = []
    script[20] = [(0, 0.6, 0.6, {"face": False})]            # fragment born (tentative)
    for t in range(21, 25):
        script[t] = [(0, 0.6, 0.6, {})]                       # face at 21 -> merge while tentative
    out, _ = LoopPHALP(_loop_cfg(tmp_path), world, script).track()
    ids = _ids_per_frame(out)
    for t in range(20, 25):
        assert ids[f"{t:06d}.jpg"] == [1], t                  # frame 20 back-filled under id 1
    for t in range(6, 20):
        assert ids[f"{t:06d}.jpg"] == [], t
    rec = out["/fake/000020.jpg"]
    assert rec["tid"] == [1] and rec["tracked_time"] == [0]


def test_track_loop_byte_low_conf_keeps_appe_bank_clean(tmp_path, world):
    script = {t: [(0, 0.2, 0.5, {})] for t in range(5)}
    for t in range(5, 9):
        script[t] = [(0, 0.2, 0.5, {"conf": 0.5})]
    cfg = _loop_cfg(tmp_path, **{"phalp.byte_low_th": 0.3, "phalp.low_th_c": 0.8})
    phalp = LoopPHALP(cfg, world, script)
    out, _ = phalp.track()
    assert all(_ids_per_frame(out)[f"{t:06d}.jpg"] == [1] for t in range(9))
    track = phalp.tracker.tracks[0]
    assert max(e.time for e in track.memory.appe.entries()) == 4     # low-conf frames not admitted
    assert max(e.time for e in track.memory.face.entries()) >= 5     # faces still are


def test_track_loop_shot_frames_and_diag(tmp_path, world):
    script = {}
    for t in range(8):
        script[t] = [(0, 0.2, 0.5, {}), (1, 0.8, 0.5, {})]
    for t in range(8, 14):                                 # cut: swapped positions
        script[t] = [(1, 0.2, 0.5, {}), (0, 0.8, 0.5, {})]
    cfg = _loop_cfg(tmp_path, **{"memory.save_diag": True})
    phalp = LoopPHALP(cfg, world, script, shots=[8])
    out, _ = phalp.track()
    rec = out["/fake/000008.jpg"]
    assert rec["shot"] == 1 and rec["memory_diag"]["shot"] == 1
    assert out["/fake/000007.jpg"]["shot"] == 0
    ids = _ids_per_frame(out)
    assert all(ids[f"{t:06d}.jpg"] == [1, 2] for t in range(14))
    # identities followed the faces, not the positions
    last = out["/fake/000013.jpg"]
    j = last["tid"].index(1)
    assert abs(last["bbox"][j][0] - (0.8 * W - 50)) < 1e-6
    assert phalp.tracker.tracked_memory_diag == {}           # moved into the records


def test_track_loop_saves_partial_results_and_raises(tmp_path, world):
    script = {t: [(0, 0.2, 0.5, {})] for t in range(12)}
    cfg = _loop_cfg(tmp_path)
    phalp = LoopPHALP(cfg, world, script, fail_at=7)
    with pytest.raises(RuntimeError, match="boom"):
        phalp.track()
    partial = os.path.join(str(tmp_path), "results", "demo_synthetic_partial.pkl")
    assert os.path.isfile(partial)
    assert not os.path.isfile(os.path.join(str(tmp_path), "results", "demo_synthetic.pkl"))
    import joblib
    out = joblib.load(partial)
    assert len(out) == 7


def test_track_loop_frame_window(tmp_path, world):
    script = {t: [(0, 0.2, 0.5, {})] for t in range(20)}
    cfg = _loop_cfg(tmp_path, **{"phalp.start_frame": 5, "phalp.end_frame": -1})
    out, _ = LoopPHALP(cfg, world, script).track()
    assert sorted(os.path.basename(k) for k in out)[0] == "000005.jpg" and len(out) == 15
    cfg = _loop_cfg(tmp_path, **{"phalp.start_frame": 5, "phalp.end_frame": 9})
    out, _ = LoopPHALP(cfg, world, script).track()
    assert len(out) == 4


def test_track_loop_save_appe_switch(tmp_path, world):
    script = {t: [(0, 0.2, 0.5, {})] for t in range(5)}
    out, _ = LoopPHALP(_loop_cfg(tmp_path), world, script).track()
    assert "appe" in out["/fake/000004.jpg"] and len(out["/fake/000004.jpg"]["appe"]) == 1
    out, _ = LoopPHALP(_loop_cfg(tmp_path, **{"phalp.save_appe": False}), world, script).track()
    assert "appe" not in out["/fake/000004.jpg"]


def test_get_list_of_shots_on_synthetic_video(tmp_path):
    """Real PySceneDetect on a two-shot synthetic clip; indices refer to the
    frame list that was passed in (here a window starting at frame 10)."""
    cv2 = pytest.importorskip("cv2")
    frames_dir = tmp_path / "img"
    frames_dir.mkdir()
    rng = np.random.RandomState(0)
    names = []
    for t in range(80):
        base = 30 if t < 50 else 220
        img = np.clip(base + rng.randint(-5, 5, size=(120, 160, 3)), 0, 255).astype(np.uint8)
        p = str(frames_dir / f"{t:06d}.jpg")
        cv2.imwrite(p, img)
        names.append(p)
    cfg = make_cfg("phalp_plus")
    cfg.detect_shots = True
    cfg.video.output_dir = str(tmp_path)
    cfg.video_seq = "synthetic"
    phalp = PHALP.__new__(PHALP)
    phalp.cfg = cfg

    class IO:
        @staticmethod
        def read_frame(p):
            return cv2.imread(p)
    phalp.io_manager = IO()
    try:
        shots = phalp.get_list_of_shots(names[10:])
    except Exception as e:  # codec not available in this OpenCV build
        pytest.skip(f"video encode/decode unavailable: {e}")
    assert shots == [40]
    assert not os.path.exists(os.path.join(str(tmp_path), "_TMP", "synthetic_shots.mp4"))
    assert phalp.get_list_of_shots([]) == []
