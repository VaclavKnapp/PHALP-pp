import numpy as np
import pytest

from conftest import FACE_DIM, FakePHALP, World, make_cfg
from phalppp.phalp.external.deep_sort_ import nn_matching as nm
from phalppp.phalp.trackers.memory_bank import TrackMemoryBank


def test_sanitize_cost_maps_non_finite_to_inf_cost():
    c = nm.sanitize_cost(np.array([[0.0, np.nan], [np.inf, -np.inf]]))
    assert c[0, 0] == 0.0
    assert (c[0, 1], c[1, 0], c[1, 1]) == (nm.INF_COST,) * 3
    assert np.isfinite(c).all()


def _bundle(world, dets):
    appe = np.array([d.detection_data["appe"] for d in dets])
    loca = np.array([d.detection_data["loca"] for d in dets])
    pose = np.array([d.detection_data["pose"] for d in dets])
    uv = np.array([d.detection_data["uv"] for d in dets])
    face = np.array([d.detection_data["extra_data"]["face_emb"] for d in dets])
    fq = np.array([d.detection_data["extra_data"]["face_quality"] for d in dets], dtype=np.float32)
    return [appe, loca, pose, uv, face, fq]


def _sample(det):
    dd = det.detection_data
    return [dd["appe"], dd["loca"], dd["pose"], dd["uv"], dd["extra_data"]["face_emb"], dd["extra_data"]["face_quality"]]


def test_pdist_nan_detection_never_becomes_free_match():
    cfg = make_cfg("vanilla")
    backend = FakePHALP(cfg)
    world = World()
    track_sample = [_sample(world.det(0, 0, 0.5, 0.5))]
    good = world.det(1, 0, 0.5, 0.5)
    bad = world.det(1, 1, 0.5, 0.5, loca_nan=True)
    cost = nm._pdist(cfg, track_sample, _bundle(world, [good, bad]), None, backend)
    assert cost.shape == (1, 2)
    assert np.isfinite(cost).all()
    assert cost[0, 0] < cfg.phalp.hungarian_th
    assert cost[0, 1] >= nm.INF_COST


def test_pdist_location_and_identity_ordering():
    cfg = make_cfg("vanilla")
    backend = FakePHALP(cfg)
    world = World()
    track_sample = [_sample(world.det(0, 0, 0.5, 0.5))]
    same_near = world.det(1, 0, 0.51, 0.5)
    same_far = world.det(1, 0, 0.9, 0.5)
    other_near = world.det(1, 1, 0.51, 0.5)
    cost = nm._pdist(cfg, track_sample, _bundle(world, [same_near, same_far, other_near]), None, backend)[0]
    assert cost[0] < cost[2] < cost[1]
    assert cost[0] < cfg.phalp.hungarian_th
    assert cost[1] > cfg.phalp.hungarian_th


def test_pdist_face_term_rewards_and_penalises_boundedly():
    cfg = make_cfg("face")
    backend = FakePHALP(cfg)
    world = World()
    base = world.det(0, 0, 0.5, 0.5)
    sample = [_sample(base)]
    same = world.det(1, 0, 0.5, 0.5, face_q=0.9)
    wrong_face = world.det(1, 0, 0.5, 0.5, face_q=0.9, face_emb=world.face[1])
    no_face = world.det(1, 0, 0.5, 0.5, face=False)
    comps = {}
    cost = nm._pdist(cfg, sample, _bundle(world, [same, wrong_face, no_face]), None, backend, out_components=comps)[0]
    base_cost = comps["base_min"]
    md = cfg.face.face_max_dev
    assert cost[0] == pytest.approx(base_cost[0] * (1 - md), rel=1e-3)
    assert cost[1] == pytest.approx(base_cost[1] * (1 + md), rel=1e-3)
    assert cost[2] == pytest.approx(base_cost[2], rel=1e-3)
    assert np.isnan(comps["face_sim"][2])


def _track_with_memory(cfg, world, person, n=3, face=True, appe=None):
    class T:
        pass
    t = T()
    t.memory = TrackMemoryBank(cfg.memory)
    t.memory.bind_face_threshold(cfg.face.quality_threshold)
    for i in range(n):
        d = world.det(i, person, 0.5, 0.5, face=face, appe=appe).detection_data
        ed = d["extra_data"]
        t.memory.update(face_emb=ed["face_emb"] if face else None, face_quality=ed["face_quality"],
                        appe_emb=d["appe"], appe_quality=1.0, time=i, face_size_min=50.0)
    return t


def test_memory_cost_hierarchy():
    cfg = make_cfg("phalp_plus")
    world = World()
    t_face = _track_with_memory(cfg, world, 0)
    t_nofc = _track_with_memory(cfg, world, 1, face=False)
    d_same = world.det(9, 0, 0.1, 0.1)
    d_p1 = world.det(9, 1, 0.1, 0.1)
    d_p2 = world.det(9, 2, 0.1, 0.1)
    d_p1_noface = world.det(9, 1, 0.1, 0.1, face=False)
    dets = [d_same, d_p1, d_p2, d_p1_noface]
    appe = np.array([d.detection_data["appe"] for d in dets])
    face = np.array([d.detection_data["extra_data"]["face_emb"] for d in dets])
    fq = np.array([d.detection_data["extra_data"]["face_quality"] for d in dets])
    cost = nm.memory_cost(cfg, [t_face, t_nofc], appe, face, fq)
    # face track: face match accepted, wrong faces rejected with no appe fallback
    assert cost[0, 0] < 0.2
    assert cost[0, 1] >= nm.INF_COST and cost[0, 2] >= nm.INF_COST
    # face track vs detection without face -> appearance fallback (different person -> INF)
    assert cost[0, 3] >= nm.INF_COST
    # face-less track: appearance fallback accepts the same person (both with and without a face)
    assert cost[1, 1] < 1.0 and cost[1, 3] < 1.0
    assert cost[1, 2] >= nm.INF_COST
    # appearance fallback can be disabled
    cost2 = nm.memory_cost(cfg, [t_face, t_nofc], appe, face, fq, use_appe=False)
    assert cost2[1, 1] >= nm.INF_COST
    # stricter thresholds
    cost3 = nm.memory_cost(cfg, [t_face], appe, face, fq, tau_face=1.5)
    assert (cost3 >= nm.INF_COST).all()
    # tau_q override: a low-quality face is ignored, appearance decides
    fq_low = fq.copy(); fq_low[0] = 0.15
    c4 = nm.memory_cost(cfg, [t_face], appe, face, fq_low, tau_q=0.2)
    assert c4[0, 0] < 1.0 and c4[0, 0] > 0.0   # appe path (scaled by appe_distance_scale)
    assert nm._cross_shot_cost is nm.memory_cost


def test_memory_cost_empty():
    cfg = make_cfg("phalp_plus")
    assert nm.memory_cost(cfg, [], np.zeros((0, 4)), np.zeros((0, FACE_DIM)), np.zeros(0)).shape == (0, 0)


def test_metric_cross_shot_bypass_and_rename():
    cfg = make_cfg("phalp_plus")
    world = World()
    metric = nm.NearestNeighborDistanceMetric(cfg, cfg.phalp.hungarian_th, 3)
    t = _track_with_memory(cfg, world, 0)
    d = world.det(5, 0, 0.5, 0.5)
    feats = _bundle(world, [d]) + [np.array([50.0], dtype=np.float32)]
    cfg.phalp.shot = 1
    cost = metric.distance(feats, np.array([7]), dims=None, phalp_tracker=None, tracks=[t])
    assert cost.shape == (1, 1) and cost[0, 0] < 0.2
    assert metric._last_components is None
    cfg.phalp.shot = 0
    metric.samples = {7: [_sample(d)]}
    metric.rename_target(7, 9)
    assert 9 in metric.samples and 7 not in metric.samples
    cost = metric.distance(feats, np.array([9]), dims=None, phalp_tracker=FakePHALP(cfg), tracks=[t])
    assert cost.shape == (1, 1)
    assert metric._last_components["targets"] == [9]


def test_texture_distance_batched_matches_pairwise():
    cfg = make_cfg("vanilla")
    world = World()
    a_uv = np.array([world.det(0, p, 0.5, 0.5).detection_data["uv"] for p in (0, 1)])
    b_uv = np.array([world.det(0, p, 0.5, 0.5).detection_data["uv"] for p in (0, 1, 2)])

    class Pairwise:
        def get_uv_distance(self, t, d):
            m = (t[3] > 0.5) & (d[3] > 0.5)
            et = np.array([t[c][m].mean() for c in range(3)])
            ed = np.array([d[c][m].mean() for c in range(3)])
            return et, ed, m.sum() / 256 / 256 / 2

    r_batched = nm._texture_distance(cfg, FakePHALP(cfg), a_uv, b_uv)
    r_pair = nm._texture_distance(cfg, Pairwise(), a_uv, b_uv)
    assert r_batched.shape == (2, 3)
    assert r_batched[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert r_batched[0, 1] > 0 and r_batched[1, 1] == pytest.approx(0.0, abs=1e-6)
    assert np.allclose(r_batched, r_pair)
