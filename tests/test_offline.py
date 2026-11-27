"""Offline identity clustering (phalppp/offline.py) on synthetic results; CPU only, no weights."""
import numpy as np
import pytest

from phalppp import offline

D = 512


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def at_cosine(a, c, rng):
    """unit vector with cosine c to the unit vector a"""
    o = rng.randn(len(a)).astype(np.float32); o -= (o @ a) * a
    return unit(c * a + np.sqrt(1 - c * c) * unit(o))


def results(tracks, n_frames, cuts=()):
    """tracks: {id: dict(frames=range, box=[x, y, w, h], face=vector or None, q=quality, appe=vector or None, lost=frames reported as lost)}"""
    raw = {}
    for t in range(n_frames):
        rec = dict(time=t, shot=int(t in cuts), frame_path=f"{t:06d}.jpg", tid=[], bbox=[], tracked_time=[], tracked_ids=[], tracked_bbox=[], conf=[], extra_data=[])
        for i, tr in tracks.items():
            lost = t in tr.get("lost", ())
            if t not in tr["frames"] and not lost:
                continue
            rec["tid"].append(i); rec["bbox"].append(list(tr["box"])); rec["tracked_time"].append(1 if lost else 0); rec["conf"].append(0.9)
            face = tr.get("face")
            rec["extra_data"].append(dict(face_emb=np.zeros(D, np.float32) if face is None else face, face_quality=0.0 if face is None else tr.get("q", 0.8),
                                          face_bbox=None, appe_mem=tr.get("appe")))
            if not lost:
                rec["tracked_ids"].append(i); rec["tracked_bbox"].append(list(tr["box"]))
        raw[rec["frame_path"]] = rec
    return raw


LEFT, RIGHT = [100, 100, 80, 200], [600, 100, 80, 200]


def test_defaults_are_the_config_defaults():
    from omegaconf import OmegaConf
    from phalppp.tracker.config import OfflineConfig
    c = OmegaConf.structured(OfflineConfig)
    assert {k: type(v)(c[k]) for k, v in offline.DEFAULTS.items()} == offline.DEFAULTS


def test_split_identity_is_merged_and_neighbour_is_not():
    rng = np.random.RandomState(0); a, b = unit(rng.randn(D)), unit(rng.randn(D))
    raw = results({1: dict(frames=range(0, 50), box=LEFT, face=at_cosine(a, 0.95, rng)),
                   2: dict(frames=range(0, 150), box=RIGHT, face=b),
                   3: dict(frames=range(100, 150), box=LEFT, face=at_cosine(a, 0.95, rng))}, 150)
    out, info = offline.cluster_results(raw)
    assert info["identity_of"] == {1: 1, 3: 1} and info["tracks"] == 3 and info["identities"] == 2 and info["face_merges"] == 1
    assert out["000120.jpg"]["tracked_ids"] == [2, 1] and out["000120.jpg"]["tid"] == [2, 1] and out["000120.jpg"]["online_tid"] == [2, 3]
    assert raw["000120.jpg"]["tracked_ids"] == [2, 3]                       # the input is not modified
    assert offline.is_offline(out) and not offline.is_offline(raw)


def test_co_occurrence_blocks_a_merge_unless_faces_are_nearly_identical():
    rng = np.random.RandomState(1); a = unit(rng.randn(D))

    def run(cos, together, n=200):       # two tracks side by side for `together` frames, faces at cosine `cos`
        raw = results({1: dict(frames=range(0, n), box=LEFT, face=a), 2: dict(frames=range(n - together, 2 * n - together), box=RIGHT, face=at_cosine(a, cos, rng))}, 2 * n)
        return offline.cluster_results(raw)[1]["identity_of"]
    assert run(0.45, 0) == {1: 1, 2: 1}            # above tau, never together
    assert run(0.45, 10) == {1: 1, 2: 1}           # a short overlap is tolerated (co_frames)
    assert run(0.45, 30) == {}                     # two distinct boxes for 30 frames: two people
    assert run(0.90, 30) == {1: 1, 2: 1}           # nearly identical faces and a short overlap (<= rho of the shorter track)
    assert run(0.90, 120) == {}                    # ... but not when they are side by side for most of their life
    assert run(0.20, 0) == {}                      # below tau


def test_overlapping_boxes_are_not_a_conflict():
    rng = np.random.RandomState(2); a = unit(rng.randn(D)); near = [105, 100, 80, 200]      # IoU with LEFT about 0.88: one person tracked twice
    raw = results({1: dict(frames=range(0, 100), box=LEFT, face=a), 2: dict(frames=range(40, 140), box=near, face=at_cosine(a, 0.5, rng))}, 140)
    out, info = offline.cluster_results(raw)
    assert info["identity_of"] == {1: 1, 2: 1}
    rec = out["000050.jpg"]                         # both tracks observed here: one entry is kept everywhere
    assert rec["tracked_ids"] == [1] and rec["tid"] == [1] and len(rec["tracked_bbox"]) == 1
    assert all(len(rec[k]) == 1 for k in ("bbox", "tracked_time", "conf", "extra_data", "online_tid"))


def test_faceless_track_is_attached_by_appearance():
    rng = np.random.RandomState(3); a, b = unit(rng.randn(D)), unit(rng.randn(D)); pa, pb = unit(rng.randn(8)), unit(rng.randn(8))
    pca = (np.zeros(8, np.float32), np.eye(8, dtype=np.float32))
    tracks = {1: dict(frames=range(0, 60), box=LEFT, face=a, appe=pa), 2: dict(frames=range(0, 200), box=RIGHT, face=b, appe=pb),
              3: dict(frames=range(100, 160), box=LEFT, face=None, appe=at_cosine(pa, 0.95, rng))}
    out, info = offline.cluster_results(results(tracks, 200), pca)
    assert info["identity_of"] == {1: 1, 3: 1} and info["attached"] == 1 and info["face_merges"] == 0 and info["appearance_stage"]
    assert offline.cluster_results(results(tracks, 200), pca, appearance=False)[1]["identity_of"] == {}
    assert offline.cluster_results(results(tracks, 200), None)[1]["identity_of"] == {}                   # no PCA basis: faces only
    assert offline.cluster_results(results(tracks, 200), pca, a_window=20)[1]["identity_of"] == {}       # too far apart in time
    tracks[3]["appe"] = unit(pa + pb)               # looks like both people: no margin, stays alone
    assert offline.cluster_results(results(tracks, 200), pca)[1]["identity_of"] == {}


def test_relabel_prefers_observed_then_longer_track():
    raw = results({1: dict(frames=range(0, 5), box=LEFT, lost=range(5, 10)), 2: dict(frames=range(5, 30), box=RIGHT), 3: dict(frames=range(8, 10), box=LEFT)}, 30)
    out = offline.relabel(raw, {1: 1, 2: 1, 3: 1})
    r = out["000006.jpg"]; assert r["tid"] == [1] and r["online_tid"] == [2] and r["tracked_time"] == [0] and r["tracked_bbox"] == [RIGHT]     # observed 2 beats lost 1
    r = out["000008.jpg"]; assert r["online_tid"] == [2] and r["tracked_ids"] == [1] and r["bbox"] == [RIGHT]                                   # 2 is longer than 3
    for rec in out.values():
        assert len(set(rec["tid"])) == len(rec["tid"])
        assert [i for i, s in zip(rec["tid"], rec["tracked_time"]) if s == 0] == rec["tracked_ids"]


def test_unknown_option_and_bad_mode():
    with pytest.raises(TypeError):
        offline.cluster_tracks(offline.Tracks(ids=[], frames={}), taus=0.3)
    from phalppp.run import load_config, run_tracker
    with pytest.raises(Exception):
        run_tracker(load_config(overrides=["tracking_mode=batch"]))
