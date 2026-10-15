from collections import deque

import numpy as np

from phalppp.phalp.utils.utils_tracks import backfill_track, relabel_track_id

HK = ["conf"]
PK = []


def _rec(t):
    return {"time": t, "tid": [], "bbox": [], "tracked_time": [], "tracked_ids": [], "tracked_bbox": [], "conf": []}


def _add(rec, tid, time_since, conf=1.0):
    rec["tid"].append(tid); rec["bbox"].append(np.array([tid, 0, 1, 1])); rec["tracked_time"].append(time_since)
    rec["conf"].append(conf)
    if time_since == 0:
        rec["tracked_ids"].append(tid); rec["tracked_bbox"].append(np.array([tid, 0, 1, 1]))


class _T:
    def __init__(self, tid, times):
        self.track_id = tid
        self.track_data = {"history": deque([{"bbox": np.array([tid, t, 1, 1]), "conf": 0.5, "time": t} for t in times], maxlen=7),
                           "prediction": {}}


def test_backfill_writes_previous_frames_and_replaces_ghosts():
    frames = [f"{t:06d}.jpg" for t in range(6)]
    recs = {f: _rec(t) for t, f in enumerate(frames)}
    _add(recs[frames[3]], 7, 4)          # ghost of id 7 at frame 3 (lost)
    track = _T(7, [0, 0, 0, 0, 3, 4, 5])  # real hits at 3, 4, 5 (seed copies before)
    backfill_track(recs, frames, 5, track, 2, HK, PK)
    assert recs[frames[4]]["tid"] == [7] and recs[frames[4]]["tracked_time"] == [0]
    assert recs[frames[3]]["tid"] == [7] and recs[frames[3]]["tracked_time"] == [0]
    assert recs[frames[3]]["bbox"][0][1] == 3 and recs[frames[4]]["bbox"][0][1] == 4
    assert recs[frames[2]]["tid"] == []
    # a real entry is never duplicated
    backfill_track(recs, frames, 5, track, 2, HK, PK)
    assert recs[frames[4]]["tid"] == [7]


def test_relabel_renames_and_drops_old_ghosts():
    frames = [f"{t:06d}.jpg" for t in range(5)]
    recs = {f: _rec(t) for t, f in enumerate(frames)}
    _add(recs[frames[0]], 1, 0)                 # old id live before the gap
    for t in (1, 2, 3):
        _add(recs[frames[t]], 1, t)              # old ghost
        _add(recs[frames[t]], 9, 0)              # young
    _add(recs[frames[4]], 9, 0); _add(recs[frames[4]], 1, 0)   # both live -> two people, leave alone
    n = relabel_track_id(recs, frames, 1, 4, 9, 1, HK)
    assert n == 3
    for t in (1, 2, 3):
        assert recs[frames[t]]["tid"] == [1] and recs[frames[t]]["tracked_time"] == [0]
        assert recs[frames[t]]["tracked_ids"] == [1]
        assert len(recs[frames[t]]["conf"]) == 1
    assert sorted(recs[frames[4]]["tid"]) == [1, 9]
    assert recs[frames[0]]["tid"] == [1]
