import numpy as np
import pytest

from phalppp.phalp.trackers import face_extractor as fe


class _Face:
    def __init__(self, bbox, emb, score=0.9):
        self.bbox = np.array(bbox, dtype=np.float32)
        self.normed_embedding = emb / np.linalg.norm(emb)
        self.det_score = score


class _Cfg:
    embedding_dim = 16
    lazy_init = True
    model_name = "fake"
    det_size = 640
    det_thresh = 0.5
    ctx_id = -1
    face_min_side = 20.0
    face_full_side = 60.0
    use_masks = True
    mask_min_coverage = 0.3
    face_iou_dedup = 0.5
    allowed_modules = ["detection", "recognition"]


class _FakeExtractor(fe.FaceExtractor):
    """Face detector double: returns every known face fully inside the crop,
    in crop coordinates (as InsightFace would)."""

    def __init__(self, faces_full):
        super().__init__(_Cfg(), device="cpu")
        self._faces_full = faces_full
        self._app = object()          # skip lazy loading

    def _lazy_load(self):
        pass

    def _detect_in_crop(self, body_crop, idx, origin=None):
        x1, y1, x2, y2 = origin
        out = []
        for bb, emb, score in self._faces_full:
            fx1, fy1, fx2, fy2 = bb
            if fx1 >= x1 and fy1 >= y1 and fx2 <= x2 and fy2 <= y2:
                out.append(_Face([fx1 - x1, fy1 - y1, fx2 - x1, fy2 - y1], emb, score))
        return out


def test_resolve_ctx_id():
    assert fe.resolve_ctx_id(3, "cpu") == 3
    assert fe.resolve_ctx_id(None, "cuda:2") == 2
    assert fe.resolve_ctx_id(None, "cuda") == 0
    assert fe.resolve_ctx_id(None, "mps") == -1
    assert fe.resolve_ctx_id(None, "cpu") == -1


def test_helpers():
    mask = np.zeros((100, 100), dtype=bool)
    mask[:50, :] = True
    assert fe._mask_coverage(mask, np.array([10, 40, 20, 60])) == pytest.approx(0.5)
    assert fe._mask_coverage(mask, np.array([10, 60, 20, 80])) == 0.0
    assert fe._mask_coverage(mask, np.array([-5, -5, -1, -1])) == 0.0
    assert fe._head_prior(np.array([45, 5, 55, 15]), (0, 0, 100, 200)) == pytest.approx(1.0)
    assert fe._head_prior(np.array([45, 185, 55, 195]), (0, 0, 100, 200)) < 0.5
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
    cl = fe._cluster_by_iou(boxes, 0.5)
    assert cl[0] == cl[1] != cl[2]


def test_size_factor_quality_ramp():
    ext = _FakeExtractor([])
    assert ext._size_factor(10) == 0.0
    assert ext._size_factor(40) == pytest.approx(0.5)
    assert ext._size_factor(100) == 1.0


def test_face_assigned_by_mask_and_not_duplicated_across_bodies():
    rng = np.random.RandomState(0)
    H, W = 400, 400
    image = np.zeros((H, W, 3), dtype=np.uint8)
    emb_a, emb_b = rng.randn(16), rng.randn(16)
    # body A: big box on the left that also contains person B's face (overlap)
    body_a = [0, 0, 260, 400]
    body_b = [200, 0, 400, 400]
    face_a = ([40, 20, 100, 80], emb_a, 0.9)
    face_b = ([210, 20, 250, 60], emb_b, 0.95)
    mask_a = np.zeros((H, W), dtype=bool); mask_a[:, :200] = True
    mask_b = np.zeros((H, W), dtype=bool); mask_b[:, 200:] = True

    ext = _FakeExtractor([face_a, face_b])
    out = ext.extract(image, np.array([body_a, body_b], dtype=np.float32), masks=[mask_a, mask_b])
    assert len(out) == 2
    assert out[0]["face_quality"] > 0 and out[1]["face_quality"] > 0
    assert np.allclose(out[0]["face_emb"], emb_a / np.linalg.norm(emb_a), atol=1e-6)
    assert np.allclose(out[1]["face_emb"], emb_b / np.linalg.norm(emb_b), atol=1e-6)
    assert out[0]["face_mask_cov"] == pytest.approx(1.0)
    assert out[0]["face_min_side"] == 60.0
    assert out[0]["face_quality"] == pytest.approx(0.9 * 1.0)
    assert out[1]["face_quality"] == pytest.approx(0.95 * 0.5)     # 40 px -> half ramp
    assert np.allclose(out[0]["face_bbox"], face_a[0])

    # Without masks the big box also sees face B; the IoU de-dup gives each
    # physical face to exactly one body, so the two outputs still differ.
    out2 = ext.extract(image, np.array([body_a, body_b], dtype=np.float32), masks=None)
    assert not np.allclose(out2[0]["face_emb"], out2[1]["face_emb"])
    assert np.allclose(out2[1]["face_emb"], emb_b / np.linalg.norm(emb_b), atol=1e-6)


def test_face_outside_mask_is_rejected():
    rng = np.random.RandomState(1)
    H, W = 300, 300
    image = np.zeros((H, W, 3), dtype=np.uint8)
    emb = rng.randn(16)
    body = [0, 0, 300, 300]
    mask = np.zeros((H, W), dtype=bool); mask[:, 150:] = True
    ext = _FakeExtractor([([20, 20, 80, 80], emb, 0.9)])
    out = ext.extract(image, np.array([body], dtype=np.float32), masks=[mask])
    assert out[0]["face_quality"] == 0.0 and out[0]["face_bbox"] is None
    out = ext.extract(image, np.array([body], dtype=np.float32), masks=None)
    assert out[0]["face_quality"] > 0


def test_single_body_prefers_own_face_over_larger_background_face():
    rng = np.random.RandomState(2)
    H, W = 400, 400
    image = np.zeros((H, W, 3), dtype=np.uint8)
    own = ([150, 10, 200, 60], rng.randn(16), 0.8)           # head region, 50 px
    bg = ([20, 200, 120, 300], rng.randn(16), 0.99)         # bigger, lower, outside mask
    mask = np.zeros((H, W), dtype=bool); mask[:, 130:220] = True
    ext = _FakeExtractor([own, bg])
    out = ext.extract(image, np.array([[0, 0, 400, 400]], dtype=np.float32), masks=[mask])
    assert np.allclose(out[0]["face_emb"], own[1] / np.linalg.norm(own[1]), atol=1e-6)


def test_empty_and_tiny_inputs():
    ext = _FakeExtractor([])
    assert ext.extract(np.zeros((10, 10, 3), dtype=np.uint8), np.zeros((0, 4))) == []
    out = ext.extract(np.zeros((50, 50, 3), dtype=np.uint8), np.array([[0, 0, 5, 5]], dtype=np.float32))
    assert out[0]["face_quality"] == 0.0 and out[0]["face_emb"].shape == (16,)


def _kps(yaw_ratio, eye_dist=40.0):
    """Five landmarks with the nose offset by yaw_ratio * eye_dist."""
    le = np.array([100.0, 100.0]); re = le + [eye_dist, 0.0]
    mid = 0.5 * (le + re)
    nose = np.array([mid[0] + yaw_ratio * eye_dist, 120.0])
    return np.array([le, re, nose, [105.0, 140.0], [135.0, 140.0]])


def test_frontal_factor_ramps_with_yaw():
    ext = _FakeExtractor([])
    assert ext._frontal_factor(None) == 1.0
    assert ext._frontal_factor(np.zeros((3, 2))) == 1.0
    assert ext._frontal_factor(_kps(0.0)) == 1.0
    assert ext._frontal_factor(_kps(0.3)) == 1.0
    assert ext._frontal_factor(_kps(0.6)) == pytest.approx(0.5)
    assert ext._frontal_factor(_kps(0.95)) == 0.0
    assert ext._frontal_factor(_kps(0.0, eye_dist=0.0)) == 0.0
    ext.cfg.use_frontalness = False
    assert ext._frontal_factor(_kps(0.95)) == 1.0


def test_profile_face_gets_lower_quality():
    rng = np.random.RandomState(3)
    image = np.zeros((300, 300, 3), dtype=np.uint8)
    body = np.array([[0, 0, 300, 300]], dtype=np.float32)

    class _KpsFace(_Face):
        def __init__(self, bbox, emb, score, kps):
            super().__init__(bbox, emb, score)
            self.kps = kps

    class _Ext(_FakeExtractor):
        def _detect_in_crop(self, crop, idx, origin=None):
            return [_KpsFace([20, 20, 100, 100], self._faces_full[0][1], 0.9, self._kps)]

    ext = _Ext([([20, 20, 100, 100], rng.randn(16), 0.9)])
    ext._kps = _kps(0.0)
    frontal = ext.extract(image, body)[0]
    ext._kps = _kps(0.75)
    profile = ext.extract(image, body)[0]
    assert frontal["face_quality"] == pytest.approx(0.9)
    assert profile["face_quality"] == pytest.approx(0.9 * 0.25)
    assert profile["face_frontal"] == pytest.approx(0.25)


def test_full_frame_detection_mode_assigns_by_body_box():
    rng = np.random.RandomState(4)
    H, W = 400, 400
    image = np.zeros((H, W, 3), dtype=np.uint8)
    emb_a, emb_b = rng.randn(16), rng.randn(16)
    faces = [([40, 20, 100, 80], emb_a, 0.9), ([240, 20, 300, 80], emb_b, 0.95), ([150, 300, 200, 350], rng.randn(16), 0.8)]

    class _FrameExt(_FakeExtractor):
        calls = 0

        def _detect_in_crop(self, crop, idx, origin=None):
            self.calls += 1
            assert origin == (0, 0, W, H)          # one full-frame pass only
            return [_Face(bb, emb, s) for bb, emb, s in self._faces_full]

    cfg = _Cfg(); cfg.detect_mode = "frame"
    ext = _FrameExt(faces)
    ext.cfg = cfg; ext.detect_mode = "frame"
    bodies = np.array([[0, 0, 200, 250], [200, 0, 400, 250]], dtype=np.float32)
    out = ext.extract(image, bodies, masks=None)
    assert ext.calls == 1
    assert np.allclose(out[0]["face_emb"], emb_a / np.linalg.norm(emb_a), atol=1e-6)
    assert np.allclose(out[1]["face_emb"], emb_b / np.linalg.norm(emb_b), atol=1e-6)
    # the face outside both boxes was ignored; invalid mode is rejected
    with pytest.raises(ValueError):
        bad = _Cfg(); bad.detect_mode = "nope"
        fe.FaceExtractor(bad, device="cpu")
