"""Regenerate tests/data/pdist_reference.npz (`cd tests && python -m data.make_pdist_reference`).

The reference pins the exact numeric output of nn_matching._pdist for a
few synthetic cases so refactors of the cost function stay behaviour-
preserving.  Only regenerate it on purpose, after an intended change."""
import os
import sys

import numpy as np

from conftest import FakePHALP, World, make_cfg  # noqa: E402
from phalppp.phalp.external.deep_sort_ import nn_matching as nm  # noqa: E402


def build_cases():
    world = World(seed=123)
    cases = {}
    for mode in ("vanilla", "face", "phalp_plus"):
        cfg = make_cfg(mode)
        backend = FakePHALP(cfg)
        samples = [world.det(t, 0, 0.5 + 0.01 * t, 0.5) for t in range(3)]
        dets = [world.det(5, 0, 0.53, 0.5), world.det(5, 1, 0.52, 0.5, face_q=0.9),
                world.det(5, 0, 0.9, 0.2, face=False), world.det(5, 2, 0.1, 0.1, loca_nan=True)]
        a = [[d.detection_data[k] for k in ("appe", "loca", "pose", "uv")] +
             [d.detection_data["extra_data"]["face_emb"], d.detection_data["extra_data"]["face_quality"]]
             for d in samples]
        b = [np.array([d.detection_data[k] for d in dets]) for k in ("appe", "loca", "pose", "uv")]
        b += [np.array([d.detection_data["extra_data"]["face_emb"] for d in dets]),
              np.array([d.detection_data["extra_data"]["face_quality"] for d in dets], dtype=np.float32)]
        comps = {}
        cost = nm._pdist(cfg, a, b, None, backend, track=None, out_components=comps)
        cases[f"{mode}/cost"] = np.asarray(cost, dtype=np.float64)
        cases[f"{mode}/base_min"] = np.asarray(comps["base_min"], dtype=np.float64)
        cases[f"{mode}/face_sim"] = np.asarray(comps["face_sim"], dtype=np.float64)
        for k in ("texture", "pose", "loc", "n_log"):
            cases[f"{mode}/raw/{k}"] = np.asarray(comps["raw"][k], dtype=np.float64)
    return cases


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pdist_reference.npz")
    np.savez(out, **build_cases())
    print("wrote", out)
