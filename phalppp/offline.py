"""Offline mode (``tracking_mode=offline``): identity clustering on top of a finished PHALP++ run.

PHALP++ is online.  A person who is not recognised when they come back keeps a second identity, and the tracker cannot go back.
Once the video has ended every track has all of its faces, so the split identities can be joined.  The offline mode does this
after tracking, from the results file alone (no model is run again, the boxes do not change):

1. **Faces.**  Every track with at least one face of quality >= ``q_min`` is described by one vector: the quality-weighted mean of
   its AdaFace embeddings.  The two most similar admissible clusters are merged (a cluster's vector is the weighted mean over all
   its faces) until no pair reaches cosine ``tau``.
2. **Co-occurrence.**  Two tracks that are output as two distinct boxes (IoU < ``co_iou``) in more than ``co_frames`` frames are two
   people, and a cluster inherits the counts of its tracks.  Such a pair can still be merged when the mean faces are nearly
   identical (cosine >= ``hi``) and the overlap is short (at most ``rho`` of the shorter cluster's length): a track sometimes sits on
   a neighbour for a while.
3. **Appearance.**  A track without a usable face (seen from behind, far away) joins a face cluster when one of the cluster's
   tracks within ``a_window`` frames looks like it: cosine of the CLIP-ReID memory features (one vector per track and shot, in the
   memory reader's PCA space) >= ``a_tau`` and at least ``a_margin`` above the best match in any other cluster, with the same
   co-occurrence limit.  One pass, most similar first.  Skipped when the run has no CLIP-ReID features or no PCA basis.

Tracks are never split.  A merged identity takes the smallest id of its tracks.  If two merged tracks are observed in the same
frame, the box of the longer track is kept.  The configuration below was selected on clips outside the benchmark; the paper's
supplement reports it.

    python track.py --video clip.mp4 tracking_mode=offline                 # track, then cluster
    python -m phalppp.offline out/results/demo_clip.pkl clustered.pkl      # cluster an existing online result
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger("phalppp.offline")

# The released configuration (the defaults of ``offline.*`` in phalppp/tracker/config.py).
DEFAULTS = dict(tau=0.30, q_min=0.1, gamma=1.0, co_iou=0.2, co_frames=20, hi=0.6, rho=0.25,
                appearance=True, a_tau=0.8, a_margin=0.1, a_window=1000)


@dataclass
class Tracks:
    ids: List[int]                                                    # track ids
    frames: Dict[int, np.ndarray]                                     # track id -> sorted frame indices in which the track is observed
    faces: Dict[int, Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)        # track id -> (embeddings (n, 512), unit norm; quality (n,))
    cooc: Dict[Tuple[int, int], np.ndarray] = field(default_factory=dict)                # (a < b) -> IoU of the two boxes in every frame where both are observed
    segs: Dict[int, List[Tuple[int, int, np.ndarray]]] = field(default_factory=dict)     # track id -> [(first frame, last frame, appearance vector)] per shot


# ---------------------------------------------------------------------------------------------------------------- clustering
def distinct_frames(tr: Tracks, ids: List[int], co_iou: float) -> np.ndarray:
    """(n, n) number of frames in which two tracks are observed as two distinct boxes (IoU < co_iou)."""
    ix = {t: i for i, t in enumerate(ids)}; D = np.zeros((len(ids), len(ids)))
    for (a, b), v in tr.cooc.items():
        if a in ix and b in ix:
            D[ix[a], ix[b]] = D[ix[b], ix[a]] = int((v < co_iou).sum())
    return D


def descriptors(tr: Tracks, q_min: float, gamma: float = 1.0):
    """-> ids of the tracks with a usable face, (n, 512) quality-weighted sums of their face embeddings."""
    ids, U = [], []
    for t in tr.ids:
        if t not in tr.faces:
            continue
        E, q = tr.faces[t]; keep = q >= q_min
        if keep.sum() < 1:
            continue
        E, q = E[keep].astype(np.float32), q[keep]
        ids.append(t); U.append(((q ** gamma)[:, None] * E).sum(0))
    return ids, (np.stack(U) if U else np.zeros((0, 512), np.float32))


def _cos_rows(v, V):
    return (V @ v) / np.maximum(1e-9, np.linalg.norm(V, axis=1) * np.linalg.norm(v))


def agglomerate(ids: List[int], U: np.ndarray, D: np.ndarray, length: np.ndarray, tau: float, co_frames: int = 20,
                hi: Optional[float] = 0.6, rho: Optional[float] = 0.25) -> List[Tuple[int, int, float]]:
    """Greedy centroid-linkage clustering under the co-occurrence constraint. -> [(kept id, absorbed id, cosine)] in merge order.

    U: one weighted face sum per track; D: frames in which two tracks are distinct boxes; length: observed frames per track.
    A pair with D > co_frames is blocked unless its cosine is at least ``hi`` and D <= rho * (length of the shorter cluster)."""
    n = len(ids)
    if n < 2:
        return []
    hi = 2.0 if hi is None else hi; alive = np.ones(n, bool)
    V = U.astype(np.float64).copy(); nv = np.maximum(1e-9, np.linalg.norm(V, axis=1)); R = (V @ V.T) / (nv[:, None] * nv[None, :])
    D = D.astype(np.float64).copy(); L = length.astype(np.float64).copy()

    def blocked(row, i=None):
        d = D if i is None else D[i]; shorter = np.minimum(L[:, None], L[None, :]) if i is None else np.minimum(L[i], L)
        ok = row >= hi
        if rho is not None:
            ok = ok & (d <= rho * shorter)
        return (d > co_frames) & ~ok

    M = np.where(blocked(R), -2.0, R); np.fill_diagonal(M, -2.0); merges = []
    while True:
        a, b = divmod(int(np.argmax(M)), n); s = M[a, b]
        if s < tau:
            break
        merges.append((ids[a], ids[b], float(s)))
        V[a] += V[b]; row = _cos_rows(V[a], V); alive[b] = False
        D[a] += D[b]; D[:, a] = D[a]; L[a] += L[b]
        m = np.where(blocked(row, a) | ~alive, -2.0, row); m[a] = -2.0
        M[a] = m; M[:, a] = m; M[b] = -2.0; M[:, b] = -2.0
    return merges


def _roots(merges) -> Dict[int, int]:
    parent: Dict[int, int] = {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x
    for a, b, _ in merges:
        parent[find(b)] = find(a)
    return {x: find(x) for x in list(parent)}


def attach_by_appearance(tr: Tracks, mp: Dict[int, int], faced, a_tau: float = 0.8, a_margin: float = 0.1, a_window: int = 1000,
                         co_iou: float = 0.2, co_frames: int = 20):
    """Stage 3 of the module docstring.  mp: {track: cluster} after the face stage; faced: tracks that had a usable face.
    -> (new mapping, number of attached tracks)"""
    mp = dict(mp); faced = set(faced)
    free = [t for t in tr.ids if t not in faced and t not in mp and tr.segs.get(t)]
    ref = [(a, b, v, mp.get(t, t)) for t in tr.ids if t in faced for a, b, v in tr.segs.get(t, [])]
    if not free or not ref:
        return mp, 0
    A0 = np.array([x[0] for x in ref]); A1 = np.array([x[1] for x in ref]); AV = np.stack([x[2] for x in ref]); AC = np.array([x[3] for x in ref])
    members: Dict[int, List[int]] = {}
    for t in tr.ids:
        if t in faced or t in mp:
            members.setdefault(mp.get(t, t), []).append(t)
    co = {k: int((v < co_iou).sum()) for k, v in tr.cooc.items()}
    cand = []
    for u in free:
        best: Dict[int, float] = {}
        for a, b, v in tr.segs[u]:
            near = np.maximum(A0 - b, a - A1) <= a_window
            if near.any():
                for c, x in zip(AC[near], AV[near] @ v):
                    if x > best.get(int(c), -1.0):
                        best[int(c)] = float(x)
        r = sorted(((x, c) for c, x in best.items()), reverse=True)
        if r and r[0][0] >= a_tau and (len(r) == 1 or r[0][0] - r[1][0] >= a_margin):
            cand.append((r[0][0], u, r[0][1]))
    n = 0
    for _, u, c in sorted(cand, reverse=True):
        if sum(co.get((min(u, b), max(u, b)), 0) for b in members[c]) > co_frames:
            continue
        members[c].append(u); mp[u] = c; n += 1
        for t in members[c]:
            mp.setdefault(t, c)
    return mp, n


def cluster_tracks(tr: Tracks, **over):
    """Offline clustering of one video (keyword arguments override DEFAULTS).
    -> ({track id: identity id} for every track of a merged identity, dict(tracks, identities, face_merges, attached))"""
    unknown = set(over) - set(DEFAULTS)
    if unknown:
        raise TypeError(f"unknown offline option(s): {sorted(unknown)}")
    cfg = dict(DEFAULTS, **over)
    ids, U = descriptors(tr, cfg["q_min"], cfg["gamma"]); merges = []
    if len(ids) >= 2:
        merges = agglomerate(ids, U, distinct_frames(tr, ids, cfg["co_iou"]), np.array([len(tr.frames[t]) for t in ids]),
                             cfg["tau"], cfg["co_frames"], cfg["hi"], cfg["rho"])
    mp = _roots(merges); attached = 0
    if cfg["appearance"] and tr.segs:
        mp, attached = attach_by_appearance(tr, mp, ids, cfg["a_tau"], cfg["a_margin"], cfg["a_window"], cfg["co_iou"], cfg["co_frames"])
    groups: Dict[int, set] = {}
    for t, c in mp.items():                       # a cluster is named after one of its own tracks, which need not be a key of mp
        groups.setdefault(c, {c}).add(t)
    out = {t: min(g) for g in groups.values() if len(g) > 1 for t in g}
    return out, dict(tracks=len(tr.ids), identities=len(tr.ids) - len(out) + len(set(out.values())), face_merges=len(merges), attached=attached)


# ------------------------------------------------------------------------------------------------------- results file <-> tracks
def pair_ious(frames) -> Dict[Tuple[int, int], np.ndarray]:
    """frames: (boxes (N, 4) xywh, ids) per frame -> {(a < b): IoU of the two boxes in every frame where both are observed}"""
    co: Dict[Tuple[int, int], list] = {}
    for bb, ids in frames:
        if len(ids) < 2:
            continue
        bb = np.asarray(bb, np.float64).reshape(-1, 4); x1, y1 = bb[:, 0], bb[:, 1]; x2, y2 = x1 + bb[:, 2], y1 + bb[:, 3]; ar = bb[:, 2] * bb[:, 3]
        I = np.clip(np.minimum(x2[:, None], x2[None]) - np.maximum(x1[:, None], x1[None]), 0, None) * \
            np.clip(np.minimum(y2[:, None], y2[None]) - np.maximum(y1[:, None], y1[None]), 0, None)
        iou = I / np.maximum(1e-9, ar[:, None] + ar[None] - I)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = (int(ids[i]), int(ids[j])) if ids[i] < ids[j] else (int(ids[j]), int(ids[i]))
                if a != b:
                    co.setdefault((a, b), []).append(iou[i, j])
    return {k: np.array(v, np.float32) for k, v in co.items()}


def _records(raw: dict) -> list:
    """the per-frame records in frame order"""
    recs = list(raw.values())
    return sorted(recs, key=lambda r: int(r["time"])) if all("time" in r for r in recs) else recs


def tracks_from_results(raw: dict, pca: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> Tracks:
    """Tracks of a PHALP++ results dict ({frame: record}, see phalppp/export.py).  pca = (mu, W): the appearance basis of the memory
    reader; without it (or when the stored appearance has another size) the appearance stage has nothing to work with."""
    frames: Dict[int, list] = {}; F: Dict[int, list] = {}; seg: Dict[Tuple[int, int], list] = {}; shot = 0; observed = []
    for t, rec in enumerate(_records(raw)):
        shot += int(rec.get("shot", 0) or 0)                      # `shot` is 1 on the first frame of a new shot
        ids = [int(i) for i in rec.get("tracked_ids", [])]; observed.append((rec.get("tracked_bbox", []), ids))
        for i in ids:
            frames.setdefault(i, []).append(t)
        ed = rec.get("extra_data", [])
        for i, (x, since) in enumerate(zip(rec.get("tid", []), rec.get("tracked_time", []))):
            e = ed[i] if i < len(ed) else None
            if int(since) != 0 or not isinstance(e, dict):
                continue
            x = int(x); q = float(e.get("face_quality", 0.0) or 0.0)
            if q > 0 and e.get("face_emb") is not None:
                v = np.asarray(e["face_emb"], np.float32).reshape(-1); n = float(np.linalg.norm(v))
                if np.isfinite(v).all() and n > 0.5:
                    F.setdefault(x, []).append(((v / n).astype(np.float16).astype(np.float32), q))      # half precision, as in the paper's study
            if pca is not None and e.get("appe_mem") is not None:
                a = np.asarray(e["appe_mem"], np.float32).reshape(-1); n = float(np.linalg.norm(a))
                if a.size == pca[0].size and np.isfinite(a).all() and n > 0.5:
                    g = seg.setdefault((x, shot), [np.zeros(a.size, np.float64), 0, t, t]); g[0] += a / n; g[1] += 1; g[3] = t
    faces = {x: (np.stack([f[0] for f in L]), np.array([f[1] for f in L], np.float32)) for x, L in F.items()}
    segs: Dict[int, list] = {}
    for (x, _), (sm, n, a, b) in sorted(seg.items()):
        v = (sm / n).astype(np.float16).astype(np.float32); v /= max(1e-9, np.linalg.norm(v)); v = (v - pca[0]) @ pca[1]; v /= max(1e-9, np.linalg.norm(v))
        segs.setdefault(x, []).append((a, b, v))
    return Tracks(ids=sorted(frames), frames={x: np.array(sorted(set(f)), np.int64) for x, f in frames.items()}, faces=faces,
                  cooc=pair_ious(observed), segs=segs)


def relabel(raw: dict, mp: Dict[int, int]) -> dict:
    """Copy of the results with the clustered ids.  ``online_tid`` (parallel to ``tid``) keeps the ids of the online run.  If two tracks
    of one identity are in the same frame, one entry is kept in every per-track list: an observed track before a lost one, then the
    track that is observed in more frames (lost tracks: the one seen most recently)."""
    n: Dict[int, int] = {}
    for rec in raw.values():
        for i in rec.get("tracked_ids", []):
            n[int(i)] = n.get(int(i), 0) + 1
    out = {}
    for k, rec in raw.items():
        r = dict(rec)
        ids = [int(i) for i in rec.get("tracked_ids", [])]; new = [mp.get(i, i) for i in ids]; keep = list(range(len(ids)))
        if len(set(new)) != len(new):
            best: Dict[int, int] = {}
            for j, (i, m) in enumerate(zip(ids, new)):
                if m not in best or n[i] > n[ids[best[m]]]:
                    best[m] = j
            keep = sorted(best.values())
        r["tracked_ids"] = [new[j] for j in keep]
        if "tracked_bbox" in rec:
            r["tracked_bbox"] = [rec["tracked_bbox"][j] for j in keep]
        if "tid" in rec:
            tid = [int(i) for i in rec["tid"]]; new = [mp.get(i, i) for i in tid]; keep = list(range(len(tid)))
            if len(set(new)) != len(new):
                since = [int(x) for x in rec["tracked_time"]]; best2: Dict[int, tuple] = {}
                for j, (i, m) in enumerate(zip(tid, new)):
                    key = (since[j] != 0, since[j] if since[j] else -n.get(i, 0))
                    if m not in best2 or key < best2[m][0]:
                        best2[m] = (key, j)
                keep = sorted(j for _, j in best2.values())
                for name, v in rec.items():                # every list with one entry per track
                    if name not in ("tracked_ids", "tracked_bbox") and isinstance(v, list) and len(v) == len(tid):
                        r[name] = [v[j] for j in keep]
            r["tid"] = [new[j] for j in keep]; r["online_tid"] = [tid[j] for j in keep]
        out[k] = r
    return out


def is_offline(raw: dict) -> bool:
    """True if the results were already clustered"""
    return any("online_tid" in rec for rec in raw.values())


def load_pca(path: Optional[str]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if not path or not os.path.isfile(path):
        return None
    with np.load(path) as d:
        return d["mu"].astype(np.float32), d["W"].astype(np.float32)


def cluster_results(raw: dict, pca: Optional[Tuple[np.ndarray, np.ndarray]] = None, **over):
    """results dict of an online run -> (results with the clustered ids, summary with the id mapping)"""
    tr = tracks_from_results(raw, pca)
    mp, info = cluster_tracks(tr, **over)
    info["appearance_stage"] = bool(dict(DEFAULTS, **over)["appearance"] and tr.segs)
    info["identity_of"] = {int(k): int(v) for k, v in sorted(mp.items())}
    return relabel(raw, mp), info


def apply_to_run(pkl_path: str, cfg, results: Optional[dict] = None) -> dict:
    """The offline step of ``run_tracker``: replaces the results file of a finished online run by the clustered one
    (``offline.keep_online`` keeps the online file as ``<name>_online.pkl``) and writes ``<name>_offline.json`` (summary, id mapping)."""
    import joblib
    from phalppp.paths import APPE_PCA, resolve_weight
    raw = results if results is not None else joblib.load(pkl_path)
    if is_offline(raw):
        log.info("offline: %s is already clustered, left as it is", pkl_path)
        return {}
    o = cfg.offline; pca = None
    if bool(o.appearance):
        path = next((p for p in (resolve_weight(o.appe_pca), resolve_weight(cfg.armem.appe_pca), APPE_PCA) if p and os.path.isfile(p)), None)
        pca = load_pca(path)
        if pca is None:
            log.warning("offline: no appearance PCA basis found (offline.appe_pca / armem.appe_pca); clustering on faces only")
    out, info = cluster_results(raw, pca, **{k: type(v)(o[k]) for k, v in DEFAULTS.items()})
    if pca is not None and not info["appearance_stage"]:
        log.warning("offline: the run has no CLIP-ReID memory features of the PCA's size (appearance.name=%s); clustered on faces only", cfg.appearance.name)
    for rec in out.values():
        rec.pop("frame", None)                        # image buffers of PHALP's renderer never go to disk
    base = pkl_path[:-4] if pkl_path.endswith(".pkl") else pkl_path
    tmp = base + ".offline.tmp"; joblib.dump(out, tmp, compress=3)
    if bool(o.keep_online):
        os.replace(pkl_path, base + "_online.pkl")
    os.replace(tmp, pkl_path)
    info["config"] = {k: type(v)(o[k]) for k, v in DEFAULTS.items()}
    with open(base + "_offline.json", "w") as f:
        json.dump(info, f, indent=1)
    log.info("offline: %d tracks -> %d identities (%d face merges, %d tracks attached by appearance) -> %s",
             info["tracks"], info["identities"], info["face_merges"], info["attached"], pkl_path)
    return info


def main(argv=None):
    import argparse
    import joblib
    from phalppp.paths import APPE_PCA, resolve_weight
    ap = argparse.ArgumentParser(description="Offline identity clustering of a finished PHALP++ run (the released configuration)")
    ap.add_argument("pred", help="results pkl of an online run (results/demo_<name>.pkl)")
    ap.add_argument("out", help="where to write the clustered results pkl")
    ap.add_argument("--appe-pca", default=APPE_PCA, help="appearance PCA basis of the memory reader (default: the one in $PHALPPP_CACHE)")
    ap.add_argument("--faces-only", action="store_true", help="skip the appearance stage")
    ap.add_argument("--tau", type=float, default=DEFAULTS["tau"], help="face similarity threshold (default %(default)s)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    raw = joblib.load(a.pred)
    if is_offline(raw):
        ap.error(f"{a.pred} is already clustered")
    pca = None if a.faces_only else load_pca(resolve_weight(a.appe_pca))
    if pca is None and not a.faces_only:
        log.warning("no appearance PCA basis at %s; clustering on faces only", a.appe_pca)
    out, info = cluster_results(raw, pca, tau=a.tau, appearance=not a.faces_only)
    joblib.dump(out, a.out, compress=3)
    with open((a.out[:-4] if a.out.endswith(".pkl") else a.out) + "_offline.json", "w") as f:
        json.dump(info, f, indent=1)
    print(f"{info['tracks']} tracks -> {info['identities']} identities ({info['face_merges']} face merges, {info['attached']} attached by appearance) -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
