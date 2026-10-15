"""
Modified code from https://github.com/nwojke/deep_sort
"""

from __future__ import absolute_import

import numpy as np
from scipy.optimize import linear_sum_assignment


def linear_assignment(cost_matrix):
    """Hungarian assignment -> (K, 2) array of (row, col) pairs.

    Always uses SciPy.  The previous chain (deprecated
    ``sklearn.utils.linear_assignment_`` -> optional ``lap`` -> SciPy) gave
    different tie-breaking depending on what happened to be installed.
    """
    cost_matrix = np.asarray(cost_matrix, dtype=np.float64)
    if cost_matrix.size == 0:
        return np.zeros((0, 2), dtype=int)
    x, y = linear_sum_assignment(cost_matrix)
    return np.stack([x, y], axis=1).astype(int)



def min_cost_matching(
        distance_metric, max_distance, tracks, detections, track_indices=None,
        detection_indices=None):

    if track_indices is None:
        track_indices = np.arange(len(tracks))
    if detection_indices is None:
        detection_indices = np.arange(len(detections))

    if len(detection_indices) == 0 or len(track_indices) == 0:
        return [], list(track_indices), list(detection_indices), 0

    cost_matrix_a = distance_metric(tracks, detections, track_indices, detection_indices)
    cost_matrix   = np.asarray(cost_matrix_a, dtype=np.float64)

    # NaN / inf must never reach the solver (NaN compares False against the
    # threshold and would be treated as a free match).
    cost_matrix[~np.isfinite(cost_matrix)] = max_distance + 1e-5
    cost_matrix[cost_matrix > max_distance] = max_distance + 1e-5

    indices = linear_assignment(cost_matrix)

    matches, unmatched_tracks, unmatched_detections = [], [], []
    for col, detection_idx in enumerate(detection_indices):
        if col not in indices[:, 1]:
            unmatched_detections.append(detection_idx)
    for row, track_idx in enumerate(track_indices):
        if row not in indices[:, 0]:
            unmatched_tracks.append(track_idx)
    for row, col in indices:
        track_idx = track_indices[row]
        detection_idx = detection_indices[col]
        if cost_matrix[row, col] > max_distance:
            unmatched_tracks.append(track_idx)
            unmatched_detections.append(detection_idx)
        else:
            matches.append((track_idx, detection_idx))

    return matches, unmatched_tracks, unmatched_detections, cost_matrix

def matching_simple(distance_metric, max_distance, cascade_depth, tracks, detections, track_indices=None, detection_indices=None):

    if track_indices is None:
        track_indices = list(range(len(tracks)))
    if detection_indices is None:
        detection_indices = list(range(len(detections)))

    unmatched_detections = detection_indices

    matches, _, unmatched_detections, cost = min_cost_matching(distance_metric, max_distance, tracks, detections, track_indices, unmatched_detections)

    unmatched_tracks = list(set(track_indices) - set(k for k, _ in matches))
    return matches, unmatched_tracks, unmatched_detections, cost


def greedy_match_from_cost(cost_matrix, max_distance):
    """Similarity-priority greedy assignment on a precomputed cost matrix.

    Enumerates every (row, col) pair whose cost is finite and ``<=
    max_distance``, sorts ascending by cost, and commits each pair whose row
    and column are both still free.  Returns a list of ``(row, col)`` pairs.
    """
    cost_matrix = np.asarray(cost_matrix, dtype=np.float64)
    if cost_matrix.size == 0:
        return []
    rows, cols = np.where(np.isfinite(cost_matrix) & (cost_matrix <= max_distance))
    if rows.size == 0:
        return []
    order = np.argsort(cost_matrix[rows, cols], kind="stable")
    used_rows, used_cols = set(), set()
    matches = []
    for k in order:
        r, c = int(rows[k]), int(cols[k])
        if r in used_rows or c in used_cols:
            continue
        used_rows.add(r)
        used_cols.add(c)
        matches.append((r, c))
    return matches


def cosine_match(distance_metric, max_distance, tracks, detections,
                 track_indices=None, detection_indices=None):
    """Memory-bank cosine matching at shot frames -- no Hungarian.

    Per-detection cosine matching with similarity-priority conflict
    resolution and **fallback to the next-best available track**.

    Behaviour
    ---------
    For each detection j:
        - Look at every track i.  Compute sim_face(i, j) -- the max cosine
          similarity over track i's face memory bank (or sim_appe if face
          is missing on either side).  The cost matrix already encodes
          this: cost(i, j) = 1 - sim or 1.5*(1-sim_appe), and INF if
          similarity is below the per-modality threshold.
        - The detection wants the track with the highest similarity (the
          lowest cost).  If that track is already taken by another
          detection (one with even higher similarity), the detection
          falls through to its **next-best available** track.  If no
          available track passes the threshold, the detection becomes a
          new identity.

    This is implemented by enumerating every (track, det) pair whose
    cost <= max_distance, sorting by ascending cost, and walking the
    sorted list: commit each pair if both sides are still free, skip
    otherwise.  Mathematically equivalent to the per-detection-with-
    fallback formulation above -- the best globally-available pair commits
    next at every step.

    Returns ``(matches, unmatched_tracks, unmatched_detections, cost_matrix)``
    -- same signature as ``matching_simple`` so the call site can swap
    the two interchangeably.
    """
    if track_indices is None:
        track_indices = list(range(len(tracks)))
    if detection_indices is None:
        detection_indices = list(range(len(detections)))

    if len(track_indices) == 0 or len(detection_indices) == 0:
        return [], list(track_indices), list(detection_indices), np.zeros((0, 0))

    cost_matrix = np.asarray(distance_metric(tracks, detections,
                                              track_indices, detection_indices))

    matches = [(track_indices[r], detection_indices[c])
               for r, c in greedy_match_from_cost(cost_matrix, max_distance)]

    matched_t = {t for t, _ in matches}
    matched_d = {d for _, d in matches}
    unmatched_tracks = [t for t in track_indices if t not in matched_t]
    unmatched_detections = [d for d in detection_indices if d not in matched_d]
    return matches, unmatched_tracks, unmatched_detections, cost_matrix


# Back-compat alias -- earlier code used this name.
greedy_cosine_matching = cosine_match
