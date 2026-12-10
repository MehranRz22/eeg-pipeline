"""Debiased squared weighted phase-lag index (wPLI^2, Vinck et al., 2011) with multitapers.

The implementation matches mne_connectivity.spectral_connectivity_epochs(method='wpli2_debiased', mode='multitaper',
non-adaptive, low-bias tapers); tests/test_connectivity.py checks the agreement. It is used because it is faster and
lets the cross-spectrum be restricted to a frequency range.
"""
from __future__ import annotations

import itertools

import mne
import numpy as np
import pandas as pd
from mne.time_frequency.multitaper import dpss_windows


def imag_cross_spectra(data: np.ndarray, sfreq: float, pairs: list[tuple[int, int]], fmin: float, fmax: float,
                       mt_bandwidth: float = 2.0, low_bias: bool = True, chunk: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """data (n_epochs, n_channels, n_times) -> freqs, imaginary cross-spectra (n_epochs, n_pairs, n_freqs) in [fmin, fmax]."""
    n_ep, n_ch, n_t = data.shape
    half_nbw = mt_bandwidth * n_t / (2 * sfreq)
    tapers, eig = dpss_windows(n_t, half_nbw, int(2 * half_nbw), sym=False, low_bias=low_bias)
    w = np.sqrt(eig)[:, None]
    freqs = np.fft.rfftfreq(n_t, 1 / sfreq)
    fm = (freqs >= fmin) & (freqs <= fmax)
    data = data - data.mean(-1, keepdims=True)
    Xw = (np.fft.rfft(data[:, :, None, :] * tapers[None, None], axis=-1) * w[None, None])[..., fm]
    P = np.asarray(pairs)
    out = np.empty((n_ep, len(P), int(fm.sum())))
    for k in range(0, len(P), chunk):
        i, j = P[k:k + chunk].T
        out[:, k:k + chunk] = ((Xw[:, i] * np.conj(Xw[:, j])).sum(2) * 2 / (w ** 2).sum()).imag
    return freqs[fm], out


def wpli2_debiased(im: np.ndarray) -> np.ndarray:
    """im (n_epochs, n_pairs, n_freqs) -> debiased wPLI^2 (n_pairs, n_freqs); 0 where the denominator is 0."""
    s, a, q = im.sum(0), np.abs(im).sum(0), (im ** 2).sum(0)
    den = a ** 2 - q
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (s ** 2 - q) / den
    c[den == 0] = 0.0
    return c


def wpli2_spectrum(epochs: mne.Epochs, cfg: dict, picks: list[str] | None = None) -> tuple[np.ndarray, np.ndarray, list[str], list]:
    """wPLI^2 for all channel pairs and every frequency in [fmin, fmax]. Returns (c[pair, f], freqs, channels, pairs)."""
    c = cfg["connectivity"]
    ch = picks or list(epochs.ch_names)
    X = epochs.get_data(picks=ch)
    pairs = list(itertools.combinations(range(len(ch)), 2))
    fr, im = imag_cross_spectra(X, epochs.info["sfreq"], pairs, c["fmin"], c["fmax"], c["mt_bandwidth"], c["mt_low_bias"])
    return wpli2_debiased(im), fr, ch, pairs


def band_matrix(c: np.ndarray, freqs: np.ndarray, ch: list[str], pairs: list, lo: float, hi: float) -> pd.DataFrame:
    """Mean over the bins of the half-open band [lo, hi), as a symmetric channel x channel matrix (diagonal 0)."""
    m = (freqs >= lo) & (freqs < hi)
    v = c[:, m].mean(1)
    M = np.zeros((len(ch), len(ch)))
    for (i, j), x in zip(pairs, v):
        M[i, j] = M[j, i] = x
    return pd.DataFrame(M, index=ch, columns=ch)


def summarize(M: pd.DataFrame, rois: dict[str, list[str]]) -> dict:
    """Mean over all pairs (global) and over pairs within each ROI."""
    ch = list(M.index)
    iu = np.triu_indices(len(ch), 1)
    out = {"global": float(M.values[iu].mean())}
    for name, roi in rois.items():
        r = [c for c in roi if c in ch]
        if len(r) >= 2:
            sub = M.loc[r, r].values
            out[name] = float(sub[np.triu_indices(len(r), 1)].mean())
    return out


def connectivity_features(epochs: mne.Epochs, cfg: dict, extra_bands: dict | None = None) -> tuple[dict, dict]:
    """Band matrices for the configured (and any individual) bands, with global and ROI summaries."""
    c, fr, ch, pairs = wpli2_spectrum(epochs, cfg)
    bands = dict(cfg["connectivity"]["bands"])
    bands.update(extra_bands or {})
    mats, feats = {}, {}
    for b, (lo, hi) in bands.items():
        M = band_matrix(c, fr, ch, pairs, lo, hi)
        mats[b] = M
        for k, v in summarize(M, cfg["rois"]).items():
            feats[f"{b}_wpli2_{k}"] = v
    feats["conn_nonfinite"] = int((~np.isfinite(c)).sum())
    return feats, mats
