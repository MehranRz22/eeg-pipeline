"""Checks with known answers. Each check returns a dict with the expected value, the result, the tolerance and pass.

Run them before using the pipeline on real data, and after any change to the code or the config:
    eegpipe validate --config project.yaml --out validation/
"""
from __future__ import annotations

import itertools

import mne
import numpy as np
import pandas as pd

from .connectivity import imag_cross_spectra, wpli2_debiased
from .spectral import band_power, fit_specparam


def _result(name, expected, observed, tol, ok, note=""):
    return dict(check=name, expected=expected, observed=observed, tolerance=tol, passed=bool(ok), note=note)


def synthetic_eeg(ch_names: list[str], sfreq: float = 250.0, duration_s: float = 120.0, seed: int = 0,
                  n_sources: int = 6, montage: str = "standard_1005") -> mne.io.RawArray:
    """Spatially smooth EEG-like data: Gaussian-profile sources with 1/f activity and alpha, plus sensor noise (volts)."""
    rng = np.random.default_rng(seed)
    n = int(sfreq * duration_s)
    t = np.arange(n) / sfreq
    info = mne.create_info(ch_names, sfreq, "eeg")
    info.set_montage(montage, on_missing="ignore")
    pos = np.array([c["loc"][:3] for c in info["chs"]])
    X = np.zeros((len(ch_names), n))
    for k in range(n_sources):
        c = pos[rng.integers(len(ch_names))]
        w = np.exp(-np.sum((pos - c) ** 2, 1) / (2 * 0.04 ** 2))
        F = np.fft.rfft(rng.normal(size=n))
        f = np.fft.rfftfreq(n, 1 / sfreq)
        f[0] = 1
        s = np.fft.irfft(F / f, n)
        s = s / s.std() * 10e-6 + 6e-6 * np.sin(2 * np.pi * (9 + 0.4 * k) * t + rng.uniform(0, 6))
        X += w[:, None] * s
    X += rng.normal(0, 1.5e-6, X.shape)
    return mne.io.RawArray(X, info, verbose="ERROR")


def check_psd_sinusoids(cfg: dict, sfreq: float = 250.0, duration_s: float = 4.0, n_epochs: int = 30) -> list[dict]:
    """On-grid sinusoids: band power of a sine of amplitude A is A^2/2, found entirely in the band that holds it."""
    out = []
    n = int(sfreq * duration_s)
    t = np.arange(n) / sfreq
    info = mne.create_info(["A", "B"], sfreq, "eeg")
    rng = np.random.default_rng(1)
    for f0, A in [(6.0, 6.0), (10.0, 4.0), (20.0, 3.0)]:
        X = np.stack([np.stack([A * 1e-6 * np.sin(2 * np.pi * f0 * t + rng.uniform(0, 6)),
                                1e-9 * rng.normal(size=n)]) for _ in range(n_epochs)])
        ep = mne.EpochsArray(X, info, verbose="ERROR")
        nps = int(cfg["psd"]["n_per_seg_s"] * sfreq)
        sp = ep.compute_psd(method="welch", fmin=0.5, fmax=45, n_fft=nps, n_per_seg=nps,
                            n_overlap=int(nps * cfg["psd"]["overlap_frac"]), window="hann", verbose="ERROR")
        P, fr = sp.get_data().mean(0)[0] * 1e12, sp.freqs
        band = [b for b, (lo, hi) in cfg["psd"]["bands"].items() if lo <= f0 < hi]
        lo, hi = cfg["psd"]["bands"][band[0]] if band else (f0 - 1, f0 + 1)
        got = float(band_power(P, fr, lo, hi))
        exp = A ** 2 / 2
        out.append(_result(f"band power of {f0} Hz sine (A={A} uV)", exp, got, 0.02 * exp, abs(got - exp) <= 0.02 * exp))
    return out


def check_white_noise_level(cfg: dict, sfreq: float = 250.0, sigma_uV: float = 5.0, seed: int = 2) -> dict:
    """White noise of variance s^2 has a one-sided PSD of 2 s^2 / fs."""
    rng = np.random.default_rng(seed)
    n = int(sfreq * 4)
    X = rng.normal(0, sigma_uV * 1e-6, (200, 1, n))
    ep = mne.EpochsArray(X, mne.create_info(["N"], sfreq, "eeg"), verbose="ERROR")
    nps = int(cfg["psd"]["n_per_seg_s"] * sfreq)
    sp = ep.compute_psd(method="welch", fmin=2, fmax=40, n_fft=nps, n_per_seg=nps, n_overlap=nps // 2, window="hann", verbose="ERROR")
    got = float(sp.get_data().mean() * 1e12)
    exp = 2 * sigma_uV ** 2 / sfreq
    return _result("white-noise PSD level (uV^2/Hz)", exp, got, 0.03 * exp, abs(got - exp) <= 0.03 * exp)


def check_wpli_known_lag(cfg: dict, sfreq: float = 250.0, n_epochs: int = 60, seed: int = 3) -> list[dict]:
    """A 10-Hz oscillation shared with a 90-degree lag gives wPLI^2 near 1 at 10 Hz; independent noise gives near 0.
    Also compares with mne_connectivity when it is installed."""
    rng = np.random.default_rng(seed)
    n = int(sfreq * cfg["epochs"]["duration_s"])
    t = np.arange(n) / sfreq
    X = np.zeros((n_epochs, 4, n))
    for e in range(n_epochs):
        ph = rng.uniform(0, 2 * np.pi)
        X[e, 0] = np.sin(2 * np.pi * 10 * t + ph) + 0.5 * rng.normal(size=n)
        X[e, 1] = np.sin(2 * np.pi * 10 * t + ph - np.pi / 2) + 0.5 * rng.normal(size=n)
        X[e, 2:] = rng.normal(size=(2, n))
    pairs = list(itertools.combinations(range(4), 2))
    fr, im = imag_cross_spectra(X, sfreq, pairs, 1, 35, cfg["connectivity"]["mt_bandwidth"])
    c = wpli2_debiased(im)
    a10 = (fr >= 9) & (fr < 11)
    lag = float(c[0, a10].mean())
    noise = float(c[pairs.index((2, 3)), a10].mean())
    out = [_result("wPLI2 of a 90-degree lagged 10-Hz pair", 1.0, lag, 0.1, lag >= 0.9),
           _result("wPLI2 of independent noise", 0.0, noise, 0.1, abs(noise) <= 0.1)]
    try:
        from mne_connectivity import spectral_connectivity_epochs
        con = spectral_connectivity_epochs(X, method="wpli2_debiased", mode="multitaper", sfreq=sfreq, fmin=1, fmax=35,
                                           mt_bandwidth=cfg["connectivity"]["mt_bandwidth"], mt_low_bias=True,
                                           mt_adaptive=False, verbose="ERROR")
        D = con.get_data(output="dense")
        ref = np.array([D[j, i] for i, j in pairs])
        k = np.isin(con.freqs, fr)
        mine = c[:, np.isin(fr, np.asarray(con.freqs))]
        diff = float(np.nanmax(np.abs(mine - ref[:, k])))
        out.append(_result("max |own - mne_connectivity| wPLI2", 0.0, diff, 1e-10, diff <= 1e-10))
    except ImportError:
        out.append(_result("max |own - mne_connectivity| wPLI2", 0.0, np.nan, 1e-10, True, "mne_connectivity not installed: skipped"))
    return out


def check_specparam_recovery(cfg: dict, seed: int = 4) -> list[dict]:
    """Synthetic spectra with known exponent and alpha peak; recovered within tolerance."""
    rng = np.random.default_rng(seed)
    fr = np.arange(0.5, 45.01, 0.5)
    out = []
    for expo, cf in [(1.0, 10.0), (1.5, 8.5), (2.0, 11.0)]:
        log = 1.0 - expo * np.log10(fr) + 0.6 * np.exp(-((fr - cf) ** 2) / (2 * 1.0 ** 2)) + rng.normal(0, 0.02, fr.size)
        r = fit_specparam(fr, 10 ** log, cfg)
        out.append(_result(f"specparam exponent (true {expo})", expo, r.get("exponent", np.nan), 0.1,
                           abs(r.get("exponent", np.nan) - expo) <= 0.1))
        out.append(_result(f"specparam alpha CF (true {cf} Hz)", cf, r.get("alpha_cf", np.nan), 0.3,
                           abs(r.get("alpha_cf", np.nan) - cf) <= 0.3))
    return out


def check_csd_reference_independence(cfg: dict, ch_names: list[str] | None = None) -> dict:
    """The surface Laplacian does not depend on the reference: CSD(avg ref) equals CSD(another reference)."""
    ch = ch_names or ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz",
                      "P4", "P8", "O1", "Oz", "O2", "FC1", "FC2", "CP1", "CP2", "TP9", "TP10"]
    raw = synthetic_eeg(ch, duration_s=20, seed=5)
    a = raw.copy().set_eeg_reference("average", projection=False, verbose="ERROR")
    b = raw.copy().set_eeg_reference(["TP9", "TP10"], projection=False, verbose="ERROR")
    ca = mne.preprocessing.compute_current_source_density(a, **cfg["spatial"]["csd"], verbose="ERROR").get_data()
    cb = mne.preprocessing.compute_current_source_density(b, **cfg["spatial"]["csd"], verbose="ERROR").get_data()
    rel = float(np.abs(ca - cb).max() / np.abs(ca).max())
    return _result("CSD reference independence (max relative difference)", 0.0, rel, 1e-6, rel <= 1e-6)


def run_all(cfg: dict) -> pd.DataFrame:
    rows = []
    rows += check_psd_sinusoids(cfg)
    rows.append(check_white_noise_level(cfg))
    rows += check_wpli_known_lag(cfg)
    rows += check_specparam_recovery(cfg)
    rows.append(check_csd_reference_independence(cfg))
    return pd.DataFrame(rows)
