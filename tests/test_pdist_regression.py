"""Pins the numeric output of nn_matching._pdist to the saved reference so
refactors of the cost function stay behaviour-preserving.

Regenerate the reference only after an intended change:
    python tests/data/make_pdist_reference.py
"""
import os

import numpy as np
import pytest

from data.make_pdist_reference import build_cases

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "pdist_reference.npz")


@pytest.mark.skipif(not os.path.isfile(REF), reason="reference file missing")
def test_pdist_matches_reference():
    ref = np.load(REF)
    cases = build_cases()
    assert set(cases) == set(ref.files)
    for key in ref.files:
        got, want = cases[key], ref[key]
        assert got.shape == want.shape, key
        # The reference was generated in an older torch / BLAS build; the float32 pose distance differs by up to 1.2e-4
        # relative (cost 7e-6) in the release environment.  5e-4 still catches any change of the cost recipe.
        np.testing.assert_allclose(got, want, rtol=5e-4, atol=1e-6, equal_nan=True, err_msg=key)
