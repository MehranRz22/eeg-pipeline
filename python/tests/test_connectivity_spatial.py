"""wPLI^2 and CSD against known answers and against MNE-Connectivity."""
import itertools

import mne
import numpy as np
import pytest

from eegpipe.connectivity import band_matrix, imag_cross_spectra, summarize, wpli2_debiased
from eegpipe.validation import check_csd_reference_independence, check_wpli_known_lag


def test_wpli_known_lag_and_mne_agreement(cfg):
    res = check_wpli_known_lag(cfg)
    for r in res:
        assert r["passed"], r


def test_wpli_zero_lag_is_ignored(cfg):
    """Volume conduction (zero-lag copy) gives no wPLI: the imaginary cross-spectrum is zero."""
    rng = np.random.default_rng(1)
    n, sf = 1000, 250.0
    X = np.zeros((40, 2, n))
    for e in range(40):
        s = rng.normal(size=n)
        X[e, 0], X[e, 1] = s + 0.1 * rng.normal(size=n), 2 * s + 0.1 * rng.normal(size=n)
    fr, im = imag_cross_spectra(X, sf, [(0, 1)], 1, 35)
    assert abs(wpli2_debiased(im).mean()) < 0.05


def test_band_matrix_symmetric(cfg):
    ch = ["A", "B", "C"]
    pairs = list(itertools.combinations(range(3), 2))
    fr = np.arange(1, 35.01, 0.25)
    c = np.ones((3, fr.size)) * np.array([[0.1], [0.2], [0.3]])
    M = band_matrix(c, fr, ch, pairs, 8, 13)
    assert np.allclose(M.values, M.values.T) and np.allclose(np.diag(M.values), 0)
    assert summarize(M, {"ab": ["A", "B"]})["ab"] == pytest.approx(0.1)


def test_csd_reference_independent(cfg):
    assert check_csd_reference_independence(cfg)["passed"]
