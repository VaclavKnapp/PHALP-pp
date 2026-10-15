"""Quality-aware memory bank for PHALP++.

Implements Section 3.3 of the paper:

  Face bank F_i
  -------------
  Up to K_face L2-normalised face embeddings with per-entry quality q_k
  and timestamp t_k.  Admission is gated by a quality threshold (q_k >= tau_q)
  and, when the bank is full, the lowest-quality entry is evicted.  We call
  this a "best-in, worst-out" policy (Eq. 9 of the paper).

  Diversity (addition over the paper)
  -----------------------------------
  Pure best-in/worst-out fills the bank with near-identical consecutive
  frames of whichever shot had the sharpest face (a 200-frame close-up
  yields 30 copies of the same view).  Faces from a later, lower quality
  but *different* view then never get in, and cross-shot matching for that
  identity collapses to a single viewpoint.  ``dedup_sim`` fixes this: a
  candidate that is a near-duplicate (cosine >= dedup_sim) of a stored
  entry replaces that entry if it is better, and is dropped otherwise.
  The bank therefore keeps the best exemplar of each distinct view.

  Appearance bank A_i
  -------------------
  Up to K_appe L2-normalised appearance embeddings maintained as a FIFO
  queue (Eq. 10 of the paper).  No quality filtering.

  Cross-shot similarity
  ---------------------
  sim_face = max over top-K stored faces of <f_stored, f_query>     (Eq. 6)
  sim_appe = max over all stored appearance of <a_stored, a_query>  (Eq. 7)

All vectors are stored L2-normalised so that cosine similarity reduces to a
single dot product.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import List, Optional

import numpy as np


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Return x / ||x||_2 (row-wise for 2-D arrays).  Returns float32."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        n = float(np.linalg.norm(x))
        if n < eps:
            return x
        return x / n
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    n = np.where(n < eps, 1.0, n)
    return x / n


@dataclass(eq=False)
class FaceEntry:
    emb: np.ndarray          # (D,) float32, L2-normalised
    quality: float           # in [0, 1]
    time: int                # frame index when observed
    size_min: float = 0.0    # smaller side of the face crop in pixels (0 = unknown)

    # heapq needs `<` for ordering and `==` for tie-breaking inside heapify.
    # The auto-generated dataclass __eq__ compares the numpy embeddings, which
    # raises "truth value is ambiguous"; we override both to use only the
    # scalar fields.  Identity-equality is fine here -- the heap doesn't need
    # to dedupe on embedding bytes.
    def __lt__(self, other: "FaceEntry") -> bool:
        if self.quality != other.quality:
            return self.quality < other.quality
        return self.time < other.time

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FaceEntry):
            return NotImplemented
        return self.quality == other.quality and self.time == other.time

    def __hash__(self) -> int:
        return hash((float(self.quality), int(self.time)))


@dataclass(eq=False)
class AppeEntry:
    emb: np.ndarray          # (D,) float32, L2-normalised
    quality: float           # detector confidence (not used for eviction, kept for diagnostics)
    time: int

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AppeEntry):
            return NotImplemented
        return self.quality == other.quality and self.time == other.time

    def __hash__(self) -> int:
        return hash((float(self.quality), int(self.time)))


class FaceBank:
    """Best-in, worst-out priority queue keyed on quality (min-heap).

    The heap stores the *lowest-quality* element at the root, so eviction is
    O(log K) once the bank is full: peek root, and if the new quality beats
    it, heappushpop.

    Parameters
    ----------
    capacity : int
        K_face.
    quality_threshold : float
        tau_q -- entries below this quality are never admitted.
    dedup_sim : float
        Near-duplicate threshold (cosine).  ``>= 1.0`` disables de-duplication
        and restores the paper's plain best-in/worst-out policy.
    """

    def __init__(self, capacity: int, quality_threshold: float, dedup_sim: float = 1.0):
        self.capacity = int(capacity)
        self.tau_q = float(quality_threshold)
        self.dedup_sim = float(dedup_sim)
        self._heap: List[FaceEntry] = []

    # --- mutation ----------------------------------------------------------
    def admit(self, emb: np.ndarray, quality: float, time: int,
              size_min: float = 0.0) -> bool:
        """Try to insert a new entry.  Returns True if stored.

        ``size_min`` is the smaller side of the face crop in pixels.  Stored so
        that cross-shot matching can prefer bank entries whose size is close
        to the query face -- ArcFace embeddings of the same person at very
        different input resolutions don't agree, so size-matched comparisons
        are far more reliable.
        """
        if self.capacity <= 0:
            return False
        if quality < self.tau_q:
            return False
        if emb is None:
            return False
        emb = _l2_normalize(emb)
        if not np.isfinite(emb).all() or float(np.linalg.norm(emb)) < 0.5:
            # all-zero / NaN embeddings never enter the bank
            return False
        entry = FaceEntry(emb=emb.astype(np.float32, copy=False),
                          quality=float(quality),
                          time=int(time),
                          size_min=float(size_min))

        # Diversity: replace a near-duplicate view instead of hoarding copies.
        if self.dedup_sim < 1.0 and self._heap:
            sims = self.embeddings() @ entry.emb
            k = int(np.argmax(sims))
            if float(sims[k]) >= self.dedup_sim:
                if entry > self._heap[k]:
                    self._heap[k] = entry
                    heapq.heapify(self._heap)
                    return True
                return False

        if len(self._heap) < self.capacity:
            heapq.heappush(self._heap, entry)
            return True
        # Full: replace the worst (min-heap root) only if strictly better.
        worst = self._heap[0]
        if entry > worst:
            heapq.heapreplace(self._heap, entry)
            return True
        return False

    def merge_from(self, other: "FaceBank") -> int:
        """Admit every entry of ``other`` (same admission rules).  Returns the
        number of entries stored."""
        n = 0
        for e in sorted(other._heap, reverse=True):
            if self.admit(e.emb, e.quality, e.time, size_min=e.size_min):
                n += 1
        return n

    def clear(self) -> None:
        self._heap = []

    # --- inspection --------------------------------------------------------
    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return len(self._heap) == 0

    def entries(self) -> List[FaceEntry]:
        """All stored entries (unordered)."""
        return list(self._heap)

    def top_k(self, k: int) -> List[FaceEntry]:
        """Return up to k highest-quality entries (unsorted, newest-ties win)."""
        if not self._heap:
            return []
        k = max(1, int(k))
        return heapq.nlargest(k, self._heap)

    def embeddings(self) -> np.ndarray:
        """All stored embeddings stacked (|F_i|, D)."""
        if not self._heap:
            return np.zeros((0, 0), dtype=np.float32)
        return np.stack([e.emb for e in self._heap], axis=0)

    def max_similarity(self, q_emb: np.ndarray, top_k: Optional[int] = None) -> float:
        """Max cosine similarity of q_emb to *all* (or top-K) stored faces.

        Eq. 6 of the paper with K_top set to the bank's size by default,
        i.e. ``sim_face = max over every stored face``.  Pass an explicit
        positive ``top_k`` to restrict to the K highest-quality faces;
        ``top_k <= 0`` or ``top_k >= |F_i|`` both mean "use every face".
        q_emb must be L2-normalised (or we normalise it).
        Returns -1.0 when the bank is empty (sentinel: will fail any threshold).
        """
        if self.is_empty():
            return -1.0
        q = _l2_normalize(q_emb)
        if top_k is None or top_k <= 0 or top_k >= len(self._heap):
            bank = self.embeddings()
        else:
            bank = np.stack([e.emb for e in self.top_k(top_k)], axis=0)
        sims = bank @ q
        return float(np.max(sims))

    def all_similarities(self, q_emb: np.ndarray) -> np.ndarray:
        """Return cosine similarity between q_emb and every stored face.

        Used for Eq. 4 of the paper (min cosine distance over track history):
            d_face(i, j) = min_k 1 - sim(f_{i,k}, f_j)  ==  1 - max_k sim(.)
        """
        if self.is_empty():
            return np.zeros(0, dtype=np.float32)
        q = _l2_normalize(q_emb)
        return (self.embeddings() @ q).astype(np.float32, copy=False)

    def bank_similarity(self, other: "FaceBank", top_n: int = 3) -> float:
        """Robust bank-to-bank identity score.

        For every face stored here take its best match in ``other``; return
        the mean of the ``top_n`` best of those.  Using the mean of several
        exemplars (rather than the single global max over |F_i| x |F_j|
        pairs) keeps one noisy high-similarity pair from merging two people.
        Returns -1.0 if either bank is empty.
        """
        if self.is_empty() or other.is_empty():
            return -1.0
        sims = self.embeddings() @ other.embeddings().T       # (n_self, n_other)
        best_per_face = np.sort(sims.max(axis=1))[::-1]
        n = max(1, min(int(top_n), best_per_face.size))
        return float(np.mean(best_per_face[:n]))

    # ------------------------------------------------------------------ size-aware
    def size_aware_max_similarity(
        self,
        q_emb: np.ndarray,
        q_size_min: float,
        top_k: int = -1,
        size_weight: float = 1.0,
    ) -> float:
        """Cosine sim against bank entries, optionally ranked by quality and
        size proximity to the query face before taking the top-K.

        With the default ``top_k <= 0`` this method is equivalent to
        ``max cosine sim over every stored face`` (paper-faithful with
        K_top = |F_i|).  Passing a positive ``top_k`` keeps only the K
        highest-scoring entries before the max -- where "score" is

            score = quality * size_proximity^size_weight

        and size_proximity = min(q_size, e_size) / max(q_size, e_size).
        size_weight=0 ⇒ score is just quality (paper Eq. 6 with top-K).

        Falls back to plain ``max_similarity`` when sizes aren't available.
        """
        if self.is_empty():
            return -1.0
        if q_size_min is None or q_size_min <= 0:
            return self.max_similarity(q_emb, top_k=top_k)

        if int(top_k) <= 0 or int(top_k) >= len(self._heap):
            return self.max_similarity(q_emb, top_k=None)

        scored = []
        for e in self._heap:
            if e.size_min and e.size_min > 0:
                ratio = min(q_size_min, e.size_min) / max(q_size_min, e.size_min)
                size_prox = float(ratio)
            else:
                size_prox = 0.5  # unknown size -- neutral
            score = float(e.quality) * (size_prox ** float(size_weight))
            scored.append((score, e.emb))

        scored.sort(key=lambda x: -x[0])
        k = max(1, int(top_k))
        embs = np.stack([row[1] for row in scored[:k]], axis=0)
        q = _l2_normalize(q_emb)
        return float(np.max(embs @ q))


class AppearanceBank:
    """FIFO queue of L2-normalised appearance embeddings (Eq. 10)."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self._buf: List[AppeEntry] = []

    def admit(self, emb: np.ndarray, quality: float, time: int) -> bool:
        if self.capacity <= 0:
            return False
        if emb is None:
            return False
        emb = _l2_normalize(emb)
        if not np.isfinite(emb).all() or float(np.linalg.norm(emb)) < 0.5:
            return False
        self._buf.append(AppeEntry(emb=emb.astype(np.float32, copy=False),
                                   quality=float(quality),
                                   time=int(time)))
        if len(self._buf) > self.capacity:
            self._buf.pop(0)
        return True

    def merge_from(self, other: "AppearanceBank") -> int:
        """Merge two FIFO buffers keeping the ``capacity`` most recent entries."""
        merged = sorted(self._buf + other._buf, key=lambda e: e.time)
        self._buf = merged[-self.capacity:] if self.capacity > 0 else []
        return len(self._buf)

    def clear(self) -> None:
        self._buf = []

    def __len__(self) -> int:
        return len(self._buf)

    def is_empty(self) -> bool:
        return len(self._buf) == 0

    def entries(self) -> List[AppeEntry]:
        return list(self._buf)

    def embeddings(self) -> np.ndarray:
        if not self._buf:
            return np.zeros((0, 0), dtype=np.float32)
        return np.stack([e.emb for e in self._buf], axis=0)

    def max_similarity(self, q_emb: np.ndarray) -> float:
        """Max cosine similarity over the full FIFO buffer (Eq. 7)."""
        if self.is_empty():
            return -1.0
        q = _l2_normalize(q_emb)
        return float(np.max(self.embeddings() @ q))


class TrackMemoryBank:
    """Bundle of (FaceBank, AppearanceBank) for a single track."""

    def __init__(self, cfg_mem):
        self.cfg = cfg_mem
        # NB: the face *admission* threshold is tau_q (the detector quality
        # score), not tau_face (the post-hoc similarity gate).  We seed with
        # 0.0 here and expect the owner to call `bind_face_threshold(tau_q)`
        # before the first update.
        dedup = float(getattr(cfg_mem, "face_dedup_sim", 1.0))
        self.face = FaceBank(cfg_mem.face_bank_size, quality_threshold=0.0, dedup_sim=dedup)
        self.appe = AppearanceBank(cfg_mem.appe_bank_size)
        self._face_tau_q_bound = False

    def bind_face_threshold(self, tau_q: float) -> None:
        self.face.tau_q = float(tau_q)
        self._face_tau_q_bound = True

    # --- update ------------------------------------------------------------
    def update(
        self,
        face_emb: Optional[np.ndarray],
        face_quality: float,
        appe_emb: Optional[np.ndarray],
        appe_quality: float,
        time: int,
        face_size_min: float = 0.0,
    ) -> None:
        """Called once per successful track-detection association (Eqs. 9, 10).

        ``face_size_min`` is the smaller side of the face crop in pixels; used
        by ``face_size_aware_sim`` to prefer same-size matches at query time.
        """
        if face_emb is not None and face_quality is not None and face_quality > 0.0:
            self.face.admit(face_emb, float(face_quality), int(time),
                            size_min=float(face_size_min))
        if appe_emb is not None:
            self.appe.admit(appe_emb, float(appe_quality), int(time))

    def merge_from(self, other: "TrackMemoryBank") -> None:
        """Absorb another track's memory (used when two tracks are found to be
        the same identity)."""
        self.face.merge_from(other.face)
        self.appe.merge_from(other.appe)

    def clear_appearance(self) -> None:
        self.appe.clear()

    # --- query -------------------------------------------------------------
    def face_max_sim(self, q_emb: np.ndarray, top_k: int) -> float:
        return self.face.max_similarity(q_emb, top_k=top_k)

    def face_size_aware_sim(self, q_emb: np.ndarray, q_size_min: float,
                             top_k: int = 5, size_weight: float = 1.0) -> float:
        """Max cosine sim, ranking bank entries by quality * size-proximity."""
        return self.face.size_aware_max_similarity(
            q_emb, q_size_min, top_k=top_k, size_weight=size_weight
        )

    def face_all_sims(self, q_emb: np.ndarray) -> np.ndarray:
        return self.face.all_similarities(q_emb)

    def face_bank_sim(self, other: "TrackMemoryBank", top_n: int = 3) -> float:
        return self.face.bank_similarity(other.face, top_n=top_n)

    def appe_max_sim(self, q_emb: np.ndarray) -> float:
        return self.appe.max_similarity(q_emb)

    def has_face(self) -> bool:
        return not self.face.is_empty()

    def has_appe(self) -> bool:
        return not self.appe.is_empty()

    def n_faces(self) -> int:
        return len(self.face)


__all__ = [
    "FaceBank",
    "AppearanceBank",
    "TrackMemoryBank",
    "FaceEntry",
    "AppeEntry",
]
