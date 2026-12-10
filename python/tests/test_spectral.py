"""Spectral features against known answers."""
import mne
import numpy as np

from eegpipe.spectral import alpha_cog, band_power, conv_peak, estimate_iaf, fit_specparam, individual_bands
from eegpipe.validation import check_psd_sinusoids, check_specparam_recovery, check_white_noise_level


def test_band_power_is_half_open():
    fr = np.arange(0, 45.01, 0.5)
    P = np.zeros_like(fr)
    P[fr == 8.0] = 1.0                       # one bin exactly on the theta/alpha boundary
    assert band_power(P, fr, 4, 8) == 0.0    # not counted in [4, 8)
    assert band_power(P, fr, 8, 13) == 0.5   # counted once in [8, 13), times bin width


def test_sinusoid_band_power(cfg):
    assert all(r["passed"] for r in check_psd_sinusoids(cfg))


def test_white_noise_level(cfg):
    assert check_white_noise_level(cfg)["passed"]


def test_specparam_recovery(cfg):
    assert all(r["passed"] for r in check_specparam_recovery(cfg))


def test_specparam_rejects_weak_peak(cfg):
    fr = np.arange(0.5, 45.01, 0.5)
    log = 1.0 - 1.2 * np.log10(fr) + 0.08 * np.exp(-((fr - 10) ** 2) / 2)   # peak below 0.15
    r = fit_specparam(fr, 10 ** log, cfg)
    assert not r.get("alpha_peak_valid", False) and np.isnan(r.get("alpha_cf", np.nan))


def test_peak_and_cog():
    fr = np.arange(0.5, 45.01, 0.5)
    S = fr ** -1.0 + 2.0 * np.exp(-((fr - 10.2) ** 2) / 2)
    assert abs(conv_peak(fr, S) - 10.2) < 0.3
    assert 9.0 < alpha_cog(fr, S) < 11.0


def test_iaf_reliable_and_missing(cfg):
    fr = np.arange(0.5, 45.01, 0.5)
    rng = np.random.default_rng(0)
    ch = cfg["rois"]["posterior"]
    base = fr ** -1.0
    with_alpha = np.stack([np.stack([base * (1 + 0.02 * rng.normal(size=fr.size)) + 2.0 * np.exp(-((fr - 9.5) ** 2) / 2)
                                     for _ in ch]) for _ in range(40)])
    r = estimate_iaf(with_alpha, fr, ch, np.arange(40) * 4.0, cfg)
    assert r["specparam_cf_reliable"] and abs(r["iaf_primary_hz"] - 9.5) < 0.3
    no_alpha = np.stack([np.stack([base * (1 + 0.02 * rng.normal(size=fr.size)) for _ in ch]) for _ in range(40)])
    r2 = estimate_iaf(no_alpha, fr, ch, np.arange(40) * 4.0, cfg)
    assert np.isnan(r2["iaf_primary_hz"]) and r2["iaf_primary_method"] == "none (missing)"


def test_individual_bands(cfg):
    b = individual_bands(9.0, cfg)
    assert b["ind_theta"] == (3.0, 7.0) and b["ind_alpha"] == (7.0, 11.0)
    assert individual_bands(np.nan, cfg) == {}
