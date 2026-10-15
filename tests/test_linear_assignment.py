import numpy as np

from phalppp.phalp.external.deep_sort_ import linear_assignment as la


def test_linear_assignment_rectangular_and_empty():
    cost = np.array([[1.0, 5.0, 2.0], [4.0, 1.0, 9.0]])
    pairs = la.linear_assignment(cost)
    assert sorted(map(tuple, pairs.tolist())) == [(0, 0), (1, 1)]
    assert la.linear_assignment(np.zeros((0, 3))).shape == (0, 2)


def test_min_cost_matching_threshold_and_nan():
    def metric(tracks, dets, ti, di):
        return np.array([[0.5, np.nan], [np.inf, 0.2], [50.0, 60.0]])

    matches, ut, ud, cost = la.min_cost_matching(metric, 10.0, [0, 1, 2], [0, 1], [0, 1, 2], [0, 1])
    assert sorted(matches) == [(0, 0), (1, 1)]
    assert ut == [2]
    assert ud == []
    assert np.isfinite(cost).all()

    # nothing to match when either side is empty
    m, ut, ud, c = la.min_cost_matching(metric, 10.0, [], [0], [], [0])
    assert m == [] and ud == [0]


def test_greedy_match_from_cost_prefers_lowest_cost_and_falls_through():
    cost = np.array([[0.1, 0.3],
                     [0.2, np.inf],
                     [0.9, 0.05]])
    pairs = la.greedy_match_from_cost(cost, 2.0)
    assert set(pairs) == {(2, 1), (0, 0)}       # row 1 loses column 0 to row 0, has no fallback
    assert la.greedy_match_from_cost(cost, 0.01) == []
    assert la.greedy_match_from_cost(np.zeros((0, 0)), 1.0) == []


def test_cosine_match_maps_indices():
    def metric(tracks, dets, ti, di):
        return np.array([[0.4, 1e8], [1e8, 0.6]])

    matches, ut, ud, _ = la.cosine_match(metric, 2.0, ["a", "b", "c"], ["x", "y", "z"], [0, 2], [1, 2])
    assert sorted(matches) == [(0, 1), (2, 2)]
    assert ut == [] and ud == []
    m, ut, ud, c = la.cosine_match(metric, 2.0, [], ["x"], [], [0])
    assert m == [] and ud == [0]
