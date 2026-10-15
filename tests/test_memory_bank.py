import numpy as np
import pytest

from phalppp.phalp.trackers.memory_bank import AppearanceBank, FaceBank, TrackMemoryBank


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def rand_unit(rng, d=64):
    return unit(rng.randn(d))


def test_face_bank_admission_and_eviction():
    bank = FaceBank(capacity=3, quality_threshold=0.2)
    rng = np.random.RandomState(0)
    assert not bank.admit(rand_unit(rng), 0.1, 0)          # below tau_q
    assert not bank.admit(np.zeros(64), 0.9, 0)            # zero vector
    assert not bank.admit(np.full(64, np.nan), 0.9, 0)     # nan
    for q in (0.3, 0.5, 0.7):
        assert bank.admit(rand_unit(rng), q, int(q * 10))
    assert len(bank) == 3
    assert not bank.admit(rand_unit(rng), 0.25, 9)         # worse than worst
    assert bank.admit(rand_unit(rng), 0.9, 10)             # evicts 0.3
    qs = sorted(e.quality for e in bank.entries())
    assert qs == [0.5, 0.7, 0.9]


def test_face_bank_dedup_keeps_best_exemplar_per_view():
    bank = FaceBank(capacity=5, quality_threshold=0.0, dedup_sim=0.9)
    rng = np.random.RandomState(1)
    base = rand_unit(rng)
    assert bank.admit(base, 0.5, 0)
    near = unit(base + 0.05 * rng.randn(64))        # cos ~ 0.99
    assert float(near @ base) > 0.9
    assert not bank.admit(near, 0.4, 1)              # duplicate, worse -> dropped
    assert len(bank) == 1
    assert bank.admit(near, 0.8, 2)                  # duplicate, better -> replaces
    assert len(bank) == 1
    assert bank.entries()[0].quality == 0.8
    other = rand_unit(rng)                           # different view -> new slot
    assert bank.admit(other, 0.1, 3)
    assert len(bank) == 2


def test_face_bank_dedup_disabled_restores_plain_policy():
    bank = FaceBank(capacity=5, quality_threshold=0.0, dedup_sim=1.0)
    rng = np.random.RandomState(2)
    base = rand_unit(rng)
    for i in range(5):
        assert bank.admit(unit(base + 0.01 * rng.randn(64)), 0.5, i)
    assert len(bank) == 5


def test_similarity_queries():
    bank = FaceBank(capacity=10, quality_threshold=0.0)
    rng = np.random.RandomState(3)
    a, b = rand_unit(rng), rand_unit(rng)
    bank.admit(a, 0.9, 0)
    bank.admit(b, 0.5, 1)
    assert bank.max_similarity(a) == pytest.approx(1.0, abs=1e-5)
    assert bank.max_similarity(a, top_k=1) == pytest.approx(1.0, abs=1e-5)   # top-1 by quality is a
    assert bank.max_similarity(b, top_k=1) == pytest.approx(float(a @ b), abs=1e-5)
    sims = bank.all_similarities(a)
    assert sims.shape == (2,)
    assert FaceBank(1, 0.0).max_similarity(a) == -1.0
    # size-aware ranking falls back gracefully
    assert bank.size_aware_max_similarity(a, 0.0) == pytest.approx(1.0, abs=1e-5)
    assert bank.size_aware_max_similarity(a, 40.0, top_k=1, size_weight=1.0) == pytest.approx(1.0, abs=1e-5)


def test_bank_similarity_is_robust_to_single_outlier():
    rng = np.random.RandomState(4)
    ident = rand_unit(rng)

    def view():
        # distinct views of one identity: cos(view, ident) ~ 0.86, cos(view_i, view_j) ~ 0.74
        return unit(ident + 0.6 * rand_unit(rng))

    me, other, stranger = FaceBank(10, 0.0), FaceBank(10, 0.0), FaceBank(10, 0.0)
    for i in range(4):
        me.admit(view(), 0.5, i)
        other.admit(view(), 0.5, i)
        stranger.admit(rand_unit(rng), 0.5, i)
    assert me.bank_similarity(other) > 0.65
    assert me.bank_similarity(stranger) < 0.3
    # plant one coincidental mid-similarity face in the stranger bank
    v0 = me.entries()[0].emb
    stranger.admit(unit(0.6 * v0 + 0.8 * rand_unit(rng)), 0.5, 99)
    max_pair = float(np.max(me.embeddings() @ stranger.embeddings().T))
    assert max_pair > 0.55
    assert me.bank_similarity(stranger) < max_pair - 0.08   # top-3 mean dilutes the single outlier
    assert me.bank_similarity(FaceBank(1, 0.0)) == -1.0


def test_merge_and_clear():
    rng = np.random.RandomState(5)
    a = FaceBank(3, 0.0)
    b = FaceBank(3, 0.0)
    for i in range(3):
        a.admit(rand_unit(rng), 0.3 + 0.1 * i, i)
        b.admit(rand_unit(rng), 0.6 + 0.1 * i, 10 + i)
    a.merge_from(b)
    assert len(a) == 3
    assert sorted(e.quality for e in a.entries()) == pytest.approx([0.6, 0.7, 0.8])
    a.clear()
    assert a.is_empty()


def test_appearance_bank_fifo_and_merge():
    bank = AppearanceBank(capacity=3)
    rng = np.random.RandomState(6)
    vs = [rand_unit(rng) for _ in range(5)]
    for i, v in enumerate(vs):
        assert bank.admit(v, 1.0, i)
    assert len(bank) == 3
    assert [e.time for e in bank.entries()] == [2, 3, 4]
    assert bank.max_similarity(vs[4]) == pytest.approx(1.0, abs=1e-5)
    assert bank.max_similarity(vs[0]) < 0.9
    other = AppearanceBank(capacity=3)
    other.admit(rand_unit(rng), 1.0, 10)
    bank.merge_from(other)
    assert [e.time for e in bank.entries()] == [3, 4, 10]
    assert AppearanceBank(0).admit(vs[0], 1.0, 0) is False


class _MemCfg:
    face_bank_size = 4
    appe_bank_size = 2
    face_dedup_sim = 0.9


def test_track_memory_bank_update_and_merge():
    rng = np.random.RandomState(7)
    m = TrackMemoryBank(_MemCfg())
    m.bind_face_threshold(0.3)
    f = rand_unit(rng, 512)
    m.update(face_emb=f, face_quality=0.2, appe_emb=rand_unit(rng, 4096), appe_quality=1.0, time=0)
    assert not m.has_face() and m.has_appe()
    m.update(face_emb=f, face_quality=0.9, appe_emb=rand_unit(rng, 4096), appe_quality=1.0, time=1, face_size_min=40)
    assert m.has_face() and m.n_faces() == 1
    assert m.face_max_sim(f, top_k=-1) == pytest.approx(1.0, abs=1e-5)
    m2 = TrackMemoryBank(_MemCfg())
    m2.bind_face_threshold(0.3)
    m2.update(face_emb=rand_unit(rng, 512), face_quality=0.9, appe_emb=rand_unit(rng, 4096), appe_quality=1.0, time=5)
    m.merge_from(m2)
    assert m.n_faces() == 2
    assert len(m.appe) == 2
    m.clear_appearance()
    assert not m.has_appe()
