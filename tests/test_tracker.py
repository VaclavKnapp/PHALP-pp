"""End-to-end association scenarios on synthetic identities.

The fake backend (see conftest) keeps PHALP's real cost function and the
real memory bank / matching code; only feature extraction and the learned
predictors are replaced."""
import numpy as np
import pytest

from conftest import World, make_cfg, make_tracker, step


def _ids(tracker):
    return sorted(t.track_id for t in tracker.tracks if t.is_confirmed())


def _confirmed_matches(tracker):
    return {t.track_id: t for t in tracker.tracks if t.is_confirmed() and t.time_since_update == 0}


def test_vanilla_two_people_keep_ids_and_have_no_memory(world):
    cfg = make_cfg("vanilla")
    tr = make_tracker(cfg)
    for t in range(12):
        step(tr, [world.det(t, 0, 0.3 + 0.005 * t, 0.5), world.det(t, 1, 0.7 - 0.005 * t, 0.5)], t)
    assert _ids(tr) == [1, 2]
    assert all(t.memory is None for t in tr.tracks)
    assert tr.retired_tracks == []
    assert tr.tracked_cost == {}          # only stored in use_gt mode


def test_phalp_plus_memory_populated_and_face_free_runs_fine(world):
    cfg = make_cfg("phalp_plus")
    tr = make_tracker(cfg)
    for t in range(6):
        step(tr, [world.det(t, 0, 0.5, 0.5), world.det(t, 1, 0.8, 0.5, face=False)], t)
    tracks = {t.track_id: t for t in tr.tracks}
    assert tracks[1].memory.has_face() and tracks[1].memory.has_appe()
    assert not tracks[2].memory.has_face() and tracks[2].memory.has_appe()


def test_reid_after_long_occlusion_keeps_identity(world):
    """Person 0 leaves for 20 frames and comes back far away: the spatial
    cost rejects the match, the face memory recovers it."""
    cfg = make_cfg("phalp_plus")
    tr = make_tracker(cfg)
    for t in range(10):
        step(tr, [world.det(t, 0, 0.2, 0.5), world.det(t, 1, 0.8, 0.5)], t)
    assert _ids(tr) == [1, 2]
    for t in range(10, 30):
        step(tr, [world.det(t, 1, 0.8, 0.5)], t)
    assert _ids(tr) == [1, 2]                      # id 1 lost but alive (max_age 50)
    live = step(tr, [world.det(30, 0, 0.5, 0.3), world.det(30, 1, 0.8, 0.5)], 30)
    assert sorted(live) == [1, 2]                  # re-identified, no new id
    assert tr._next_id == 3
    # location history was re-anchored, so the next frame matches spatially
    live = step(tr, [world.det(31, 0, 0.51, 0.3), world.det(31, 1, 0.8, 0.5)], 31)
    assert sorted(live) == [1, 2]


def test_reid_requires_face_evidence_by_default(world):
    cfg = make_cfg("phalp_plus")
    tr = make_tracker(cfg)
    for t in range(6):
        step(tr, [world.det(t, 0, 0.2, 0.5)], t)
    for t in range(6, 20):
        step(tr, [], t)
    live = step(tr, [world.det(20, 0, 0.7, 0.5, face=False)], 20)
    assert list(live) == []                        # new tentative track, not confirmed yet
    assert tr._next_id == 3
    # appearance-only re-id is opt-in
    cfg2 = make_cfg("phalp_plus", **{"memory.reid_use_appe": True, "memory.reid_appe_sim_threshold": 0.9})
    tr2 = make_tracker(cfg2)
    for t in range(6):
        step(tr2, [world.det(t, 0, 0.2, 0.5)], t)
    for t in range(6, 20):
        step(tr2, [], t)
    live = step(tr2, [world.det(20, 0, 0.7, 0.5, face=False)], 20)
    assert list(live) == [1]


def test_reid_does_not_steal_a_stranger(world):
    cfg = make_cfg("phalp_plus")
    tr = make_tracker(cfg)
    for t in range(6):
        step(tr, [world.det(t, 0, 0.2, 0.5)], t)
    for t in range(6, 12):
        step(tr, [], t)
    for t in range(12, 16):
        live = step(tr, [world.det(t, 2, 0.6, 0.5)], t)
    assert list(live) == [2]                       # stranger got a fresh id
    assert 1 in _ids(tr)                           # old track still waiting


def test_shot_change_uses_memory_and_swaps_positions(world):
    cfg = make_cfg("phalp_plus")
    tr = make_tracker(cfg)
    for t in range(8):
        step(tr, [world.det(t, 0, 0.2, 0.5), world.det(t, 1, 0.8, 0.5)], t)
    # cut: the two people swap sides of the frame
    live = step(tr, [world.det(8, 1, 0.2, 0.5), world.det(8, 0, 0.8, 0.5)], 8, shot=1)
    assert live[1].track_data["history"][-1]["ground_truth"] == 0
    assert live[2].track_data["history"][-1]["ground_truth"] == 1
    assert all(not t.dormant for t in tr.tracks)
    for t in range(9, 14):
        live = step(tr, [world.det(t, 1, 0.2, 0.5), world.det(t, 0, 0.8, 0.5)], t)
    assert live[1].track_data["history"][-1]["ground_truth"] == 0


def test_shot_change_dormancy_then_face_reid(world):
    """At the cut person 0 shows no face and a different appearance (new
    clothes / lighting): the track goes dormant instead of chasing a
    stale location, and a later face brings it back under the same id."""
    cfg = make_cfg("phalp_plus")
    tr = make_tracker(cfg)
    for t in range(8):
        step(tr, [world.det(t, 0, 0.2, 0.5), world.det(t, 1, 0.8, 0.5)], t)
    new_appe = world.rng.randn(4096).astype(np.float32) * 300.0
    live = step(tr, [world.det(8, 1, 0.8, 0.5), world.det(8, 0, 0.2, 0.5, face=False, appe=new_appe)], 8, shot=1)
    assert list(live) == [2]
    t1 = {t.track_id: t for t in tr.tracks}[1]
    assert t1.dormant and t1.is_confirmed()
    # Dormant tracks sit out spatial matching: person 0's old track does not
    # grab the detection even though it sits exactly at the old location.
    for t in range(9, 12):
        live = step(tr, [world.det(t, 1, 0.8, 0.5), world.det(t, 0, 0.2, 0.5, face=False, appe=new_appe)], t)
    assert t1.dormant and 1 not in live
    assert t1.track_id not in tr.metric.samples
    # Face shows up -> the young fragment (id 3, created at the cut) is
    # absorbed into id 1 and the dormant track is retired from the live set.
    live = step(tr, [world.det(12, 1, 0.8, 0.5), world.det(12, 0, 0.2, 0.5, appe=new_appe)], 12)
    assert sorted(live) == [1, 2]
    merges = tr.pop_id_merges()
    assert merges == [(3, 1, 8)]
    assert tr.pop_id_merges() == []
    assert not any(t.track_id == 3 for t in tr.tracks)
    assert {t.track_id for t in tr.tracks} == {1, 2}
    t1 = {t.track_id: t for t in tr.tracks}[1]
    assert t1.is_confirmed() and not t1.dormant and t1.pending_backfill == 0


def test_dormant_track_is_reidentified_directly_and_ages_out(world):
    cfg = make_cfg("phalp_plus", **{"phalp.max_age_track": 10})
    tr = make_tracker(cfg)
    for t in range(8):
        step(tr, [world.det(t, 0, 0.2, 0.5), world.det(t, 1, 0.8, 0.5)], t)
    step(tr, [world.det(8, 1, 0.8, 0.5)], 8, shot=1)          # person 0 absent at the cut
    t1 = {t.track_id: t for t in tr.tracks}[1]
    assert t1.dormant
    for t in range(9, 13):
        step(tr, [world.det(t, 1, 0.8, 0.5)], t)
    assert t1.dormant and t1.time_since_update == 5           # dormant tracks keep ageing
    live = step(tr, [world.det(13, 1, 0.8, 0.5), world.det(13, 0, 0.4, 0.4)], 13)
    assert sorted(live) == [1, 2] and not t1.dormant          # direct stage-2 re-id
    assert tr._next_id == 3
    live = step(tr, [world.det(14, 1, 0.8, 0.5), world.det(14, 0, 0.41, 0.4)], 14)
    assert sorted(live) == [1, 2]

    tr = make_tracker(cfg)
    for t in range(8):
        step(tr, [world.det(t, 0, 0.2, 0.5), world.det(t, 1, 0.8, 0.5)], t)
    for t in range(8, 25):
        step(tr, [world.det(t, 1, 0.8, 0.5)], t, shot=int(t == 8))
    assert [t.track_id for t in tr.tracks] == [2]              # dormant id 1 expired ...
    assert [t.track_id for t in tr.retired_tracks] == [1]      # ... into the gallery


def test_dormancy_can_be_disabled(world):
    cfg = make_cfg("phalp_plus", **{"memory.dormant_after_shot": False})
    tr = make_tracker(cfg)
    for t in range(8):
        step(tr, [world.det(t, 0, 0.2, 0.5)], t)
    step(tr, [], 8, shot=1)
    assert not tr.tracks[0].dormant


def test_retired_track_is_revived_with_same_id(world):
    cfg = make_cfg("phalp_plus", **{"phalp.max_age_track": 5})
    tr = make_tracker(cfg)
    for t in range(6):
        step(tr, [world.det(t, 0, 0.2, 0.5)], t)
    for t in range(6, 20):
        step(tr, [], t)
    assert tr.tracks == []
    assert [t.track_id for t in tr.retired_tracks] == [1]
    assert len(tr.retired_tracks[0].track_data["history"]) == 0     # heavy state dropped
    live = step(tr, [world.det(20, 0, 0.9, 0.9)], 20)
    assert list(live) == [1]
    t1 = live[1]
    assert t1.is_confirmed() and not t1.retired and tr.retired_tracks == []
    assert t1.memory.n_faces() >= 1
    # keeps tracking afterwards
    live = step(tr, [world.det(21, 0, 0.91, 0.9)], 21)
    assert list(live) == [1]
    assert tr._next_id == 2


def test_retirement_requires_faces_and_can_be_disabled(world):
    cfg = make_cfg("phalp_plus", **{"phalp.max_age_track": 3})
    tr = make_tracker(cfg)
    for t in range(5):
        step(tr, [world.det(t, 0, 0.2, 0.5, face=False)], t)
    for t in range(5, 12):
        step(tr, [], t)
    assert tr.tracks == [] and tr.retired_tracks == []
    cfg2 = make_cfg("phalp_plus", **{"phalp.max_age_track": 3, "memory.retire_tracks": False})
    tr2 = make_tracker(cfg2)
    for t in range(5):
        step(tr2, [world.det(t, 0, 0.2, 0.5)], t)
    for t in range(5, 12):
        step(tr2, [], t)
    assert tr2.tracks == [] and tr2.retired_tracks == []


def test_retired_gallery_is_bounded(world):
    cfg = make_cfg("phalp_plus", **{"phalp.max_age_track": 2, "memory.retired_max": 2})
    tr = make_tracker(cfg)
    t = 0
    for person in range(4):
        for _ in range(4):
            step(tr, [world.det(t, person, 0.5, 0.5)], t); t += 1
        for _ in range(5):
            step(tr, [], t); t += 1
    assert [x.track_id for x in tr.retired_tracks] == [3, 4]


def test_young_track_merge_with_tentative_backfill(world):
    """Person returns without a face; a new track is born.  Once a face is
    seen the fragment is merged into the old identity and, because the
    fragment was still tentative, the caller is told to back-fill."""
    cfg = make_cfg("phalp_plus")
    tr = make_tracker(cfg)
    for t in range(6):
        step(tr, [world.det(t, 0, 0.2, 0.5)], t)
    for t in range(6, 16):
        step(tr, [], t)
    step(tr, [world.det(16, 0, 0.7, 0.5, face=False)], 16)        # new tentative id 2
    live = step(tr, [world.det(17, 0, 0.7, 0.5)], 17)              # face -> merge
    assert list(live) == [1]
    assert tr.pop_id_merges() == [(2, 1, 16)]
    t1 = live[1]
    assert t1.pending_backfill == 1
    assert t1.hits > 7
    assert {t.track_id for t in tr.tracks} == {1}
    assert 2 not in tr.metric.samples and 1 in tr.metric.samples


def test_merge_respects_co_visibility_and_age(world):
    """Two people visible at the same time are never merged, however
    similar their faces; and old fragments are left alone."""
    cfg = make_cfg("phalp_plus", **{"memory.merge_max_age": 5})
    tr = make_tracker(cfg)
    twin = world.face[0]
    for t in range(6):
        step(tr, [world.det(t, 0, 0.2, 0.5), world.det(t, 1, 0.8, 0.5, face_emb=twin)], t)
    assert _ids(tr) == [1, 2]
    for t in range(6, 10):
        step(tr, [world.det(t, 1, 0.8, 0.5, face_emb=twin)], t)        # person 0 lost, twin visible
    assert _ids(tr) == [1, 2] and tr.pop_id_merges() == []
    # a fragment older than merge_max_age is not merged any more
    for t in range(10, 30):
        step(tr, [], t)
    for t in range(30, 40):
        step(tr, [world.det(t, 0, 0.5, 0.5, face=False)], t)          # id 3, no face for 10 frames
    live = step(tr, [world.det(40, 0, 0.5, 0.5)], 40)
    assert list(live) == [3] and tr.pop_id_merges() == []


def test_merge_can_be_disabled(world):
    cfg = make_cfg("phalp_plus", **{"memory.merge_young_tracks": False})
    tr = make_tracker(cfg)
    for t in range(6):
        step(tr, [world.det(t, 0, 0.2, 0.5)], t)
    for t in range(6, 16):
        step(tr, [], t)
    step(tr, [world.det(16, 0, 0.7, 0.5, face=False)], 16)
    live = step(tr, [world.det(17, 0, 0.7, 0.5)], 17)
    assert list(live) == []                         # id 2 still tentative, no merge
    assert {t.track_id for t in tr.tracks} == {1, 2}


def test_byte_low_confidence_pass(world):
    cfg = make_cfg("phalp_plus", **{"phalp.byte_low_th": 0.3, "phalp.low_th_c": 0.8})
    tr = make_tracker(cfg)
    for t in range(6):
        step(tr, [world.det(t, 0, 0.2, 0.5)], t)
    # occlusion: detector confidence drops; the track must continue
    for t in range(6, 10):
        live = step(tr, [world.det(t, 0, 0.2 + 0.005 * t, 0.5, conf=0.5)], t)
        assert list(live) == [1]
    # a low-confidence stranger never starts a track
    for t in range(10, 14):
        step(tr, [world.det(t, 0, 0.25, 0.5), world.det(t, 2, 0.8, 0.5, conf=0.5)], t)
    assert tr._next_id == 2
    # high-confidence stranger does
    for t in range(14, 18):
        step(tr, [world.det(t, 0, 0.25, 0.5), world.det(t, 2, 0.8, 0.5, conf=0.95)], t)
    assert _ids(tr) == [1, 2]


def test_nan_detection_does_not_hijack_tracks(world):
    cfg = make_cfg("vanilla")
    tr = make_tracker(cfg)
    for t in range(6):
        step(tr, [world.det(t, 0, 0.2, 0.5), world.det(t, 1, 0.8, 0.5)], t)
    live = step(tr, [world.det(6, 0, 0.2, 0.5), world.det(6, 1, 0.8, 0.5), world.det(6, 2, 0.5, 0.5, loca_nan=True)], 6)
    assert live[1].track_data["history"][-1]["ground_truth"] == 0
    assert live[2].track_data["history"][-1]["ground_truth"] == 1


def test_diag_snapshot_when_enabled(world):
    cfg = make_cfg("phalp_plus", **{"memory.save_diag": True})
    tr = make_tracker(cfg)
    for t in range(4):
        step(tr, [world.det(t, 0, 0.2, 0.5)], t)
    step(tr, [world.det(4, 0, 0.2, 0.5)], 4, shot=1)
    d = tr.tracked_memory_diag[4]
    assert d["shot"] == 1 and d["matches"] == [(0, 0)]
    assert "face_embs" in d["tracks"][1] and "face_emb" in d["detections"][0]
    assert d["thresholds"]["reid_face"] == cfg.memory.reid_face_sim_threshold
    assert 3 in tr.tracked_memory_diag and "face_embs" not in tr.tracked_memory_diag[3]["tracks"][1]
    cfg2 = make_cfg("phalp_plus")
    tr2 = make_tracker(cfg2)
    step(tr2, [world.det(0, 0, 0.2, 0.5)], 0)
    assert tr2.tracked_memory_diag == {}


def test_use_gt_matching_still_works(world):
    cfg = make_cfg("vanilla", use_gt=True)
    tr = make_tracker(cfg)
    for t in range(5):
        live = step(tr, [world.det(t, 0, 0.2, 0.5), world.det(t, 1, 0.8, 0.5)], t)
    assert sorted(live) == [1, 2]
    assert set(tr.tracked_cost) == set(range(5))


def test_detection_overlap_and_occlusion_gate(world):
    from phalppp.phalp.external.deep_sort_.tracker import detection_overlap
    d0 = world.det(0, 0, 0.2, 0.5); d1 = world.det(0, 1, 0.21, 0.5); d2 = world.det(0, 2, 0.8, 0.5)
    ov = detection_overlap([d0, d1, d2])
    assert ov[0] == ov[1] > 0.6 and ov[2] == 0.0
    assert detection_overlap([]).shape == (0,) and detection_overlap([d0])[0] == 0.0

    cfg = make_cfg("phalp_plus")
    tr = make_tracker(cfg)
    for t in range(4):
        step(tr, [world.det(t, 0, 0.2, 0.5), world.det(t, 1, 0.8, 0.5)], t)
    for t in range(4, 8):      # person 1 walks right through person 0's box
        step(tr, [world.det(t, 0, 0.2, 0.5), world.det(t, 1, 0.21, 0.5)], t)
    tracks = {t.track_id: t for t in tr.tracks}
    assert max(e.time for e in tracks[1].memory.appe.entries()) == 3
    assert max(e.time for e in tracks[1].memory.face.entries()) >= 4      # faces unaffected
    assert len(tracks[1].track_data["history"]) == 7                       # tracking continued
    cfg2 = make_cfg("phalp_plus", **{"memory.appe_max_overlap": 1.0})
    tr2 = make_tracker(cfg2)
    for t in range(4):
        step(tr2, [world.det(t, 0, 0.2, 0.5), world.det(t, 1, 0.21, 0.5)], t)
    assert max(e.time for e in tr2.tracks[0].memory.appe.entries()) == 3
