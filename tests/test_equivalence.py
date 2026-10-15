"""Equivalence test: the release's track.py must reproduce a reference PHALP++ results pkl.

    python tests/test_equivalence.py --reference ref.pkl --video clip.mp4 [--end-frame 300] [--gpu 0] [--out /tmp/eq]
    python tests/test_equivalence.py --reference ref.pkl --candidate out/results/demo_clip.pkl     # compare only

Compared per frame (matched by frame index): the set of confirmed tracks with their ids, boxes and time since update,
the observed ids / boxes, the shot flags, detection scores, and the per-detection face embedding / quality and memory
appearance stored in ``extra_data``.  Exit code 0 = identical ids and frames, boxes within --atol.
Under pytest the test runs when PHALPPP_REF_PKL and PHALPPP_REF_VIDEO are set (optionally PHALPPP_REF_END_FRAME).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import joblib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _by_time(pkl):
    return {int(r["time"]): r for r in joblib.load(pkl).values()}


def _ed(rec, i, key):
    ed = rec.get("extra_data") or []
    v = ed[i].get(key) if i < len(ed) and isinstance(ed[i], dict) else None
    return None if v is None else np.asarray(v, np.float64).reshape(-1)


def compare(ref_pkl, cand_pkl, atol=1e-3):
    ref, cand = _by_time(ref_pkl), _by_time(cand_pkl)
    rep = {"frames_ref": len(ref), "frames_cand": len(cand), "frame_sets_equal": sorted(ref) == sorted(cand),
           "id_mismatch_frames": 0, "max_box_dev": 0.0, "max_conf_dev": 0.0, "max_face_dev": 0.0, "max_appe_mem_dev": 0.0,
           "shot_mismatch_frames": 0, "entries_ref": 0, "entries_cand": 0, "ids_ref": set(), "ids_cand": set()}
    for t in sorted(set(ref) & set(cand)):
        a, b = ref[t], cand[t]
        rep["shot_mismatch_frames"] += int(int(a.get("shot", 0)) != int(b.get("shot", 0)))
        ka = sorted((int(tid), int(ts), i) for i, (tid, ts) in enumerate(zip(a["tid"], a["tracked_time"])))
        kb = sorted((int(tid), int(ts), i) for i, (tid, ts) in enumerate(zip(b["tid"], b["tracked_time"])))
        rep["entries_ref"] += len(ka); rep["entries_cand"] += len(kb)
        rep["ids_ref"] |= {k[0] for k in ka}; rep["ids_cand"] |= {k[0] for k in kb}
        if [k[:2] for k in ka] != [k[:2] for k in kb] or sorted(map(int, a["tracked_ids"])) != sorted(map(int, b["tracked_ids"])):
            rep["id_mismatch_frames"] += 1
            continue
        for (_, _, i), (_, _, j) in zip(ka, kb):
            rep["max_box_dev"] = max(rep["max_box_dev"], float(np.abs(np.asarray(a["bbox"][i], np.float64) - np.asarray(b["bbox"][j], np.float64)).max()))
            if a.get("conf") and b.get("conf"):
                rep["max_conf_dev"] = max(rep["max_conf_dev"], abs(float(a["conf"][i]) - float(b["conf"][j])))
            for key, slot in (("face_emb", "max_face_dev"), ("appe_mem", "max_appe_mem_dev")):
                x, y = _ed(a, i, key), _ed(b, j, key)
                if x is not None and y is not None and x.shape == y.shape:
                    rep[slot] = max(rep[slot], float(np.abs(x - y).max()))
    rep["n_ids_ref"], rep["n_ids_cand"] = len(rep.pop("ids_ref")), len(rep.pop("ids_cand"))
    rep["passed"] = bool(rep["frame_sets_equal"] and rep["id_mismatch_frames"] == 0 and rep["shot_mismatch_frames"] == 0
                         and rep["entries_ref"] == rep["entries_cand"] and rep["max_box_dev"] <= atol)
    return rep


def run_release(video, out, end_frame=None, gpu=None, extra=()):
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    cmd = [sys.executable, os.path.join(ROOT, "track.py"), "--video", video, "--output", out]
    if end_frame:
        cmd.append(f"video.end_frame={int(end_frame)}")
    subprocess.run(cmd + list(extra), check=True, env=env, cwd=ROOT)
    name = os.path.splitext(os.path.basename(os.path.normpath(video)))[0]
    return os.path.join(out, "results", f"demo_{name}.pkl")


def test_equivalence(tmp_path):
    import pytest
    ref, video = os.environ.get("PHALPPP_REF_PKL"), os.environ.get("PHALPPP_REF_VIDEO")
    if not (ref and video):
        pytest.skip("set PHALPPP_REF_PKL and PHALPPP_REF_VIDEO to run the equivalence test")
    cand = run_release(video, str(tmp_path / "out"), os.environ.get("PHALPPP_REF_END_FRAME"))
    rep = compare(ref, cand)
    assert rep["passed"], rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True, help="reference results pkl")
    ap.add_argument("--candidate", help="results pkl to compare (skip running the tracker)")
    ap.add_argument("--video", help="video to track with track.py")
    ap.add_argument("--end-frame", type=int, default=None, help="video.end_frame for the run (e.g. 300)")
    ap.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES for the run")
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "equivalence"))
    ap.add_argument("--atol", type=float, default=1e-3, help="box tolerance in pixels")
    args = ap.parse_args()
    cand = args.candidate or run_release(args.video, args.out, args.end_frame, args.gpu)
    rep = compare(args.reference, cand, args.atol)
    for k, v in rep.items():
        print(f"{k:22s} {v}")
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
