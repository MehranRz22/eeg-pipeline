"""Spectral features: Welch PSD, band power (half-open bands), relative power, specparam, IAF and individual bands."""
from __future__ import annotations

import numpy as np
import pandas as pd
import mne


# ---------------------------------------------------------------- PSD and band power
def epoch_psd(epochs: mne.Epochs, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-epoch Welch PSD in uV^2/Hz, shape (n_epochs, n_channels, n_freqs), and the frequencies."""
    p = cfg["psd"]
    sf = epochs.info["sfreq"]
    nps = int(p["n_per_seg_s"] * sf)
    sp = epochs.compute_psd(method="welch", fmin=p["fmin"], fmax=p["fmax"], n_fft=nps, n_per_seg=nps,
                            n_overlap=int(nps * p["overlap_frac"]), window=p["window"], verbose="ERROR")
    return sp.get_data() * 1e12, sp.freqs


def band_power(P: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Power in the half-open band [lo, hi): sum of bins times bin width, so no boundary bin is counted twice."""
    m = (freqs >= lo) & (freqs < hi)
    return P[..., m].sum(-1) * (freqs[1] - freqs[0])


def channel_band_table(P: np.ndarray, freqs: np.ndarray, ch_names: list[str], cfg: dict) -> pd.DataFrame:
    """Absolute (uV^2) and relative (% of total band) power per channel from a mean spectrum P (ch, f)."""
    p = cfg["psd"]
    tot = band_power(P, freqs, *p["total"])
    out = pd.DataFrame(dict(channel=ch_names, total_uV2=tot))
    for b, (lo, hi) in p["bands"].items():
        out[f"{b}_abs_uV2"] = band_power(P, freqs, lo, hi)
        out[f"{b}_rel_pct"] = 100 * out[f"{b}_abs_uV2"] / tot
    if {"theta", "alpha"} <= set(p["bands"]):
        out["theta_alpha_ratio"] = out["theta_abs_uV2"] / out["alpha_abs_uV2"]
    return out


def roi_spectrum(P: np.ndarray, ch_names: list[str], roi: list[str]) -> np.ndarray:
    idx = [ch_names.index(c) for c in roi if c in ch_names]
    if not idx:
        raise ValueError(f"none of the ROI channels {roi} is present")
    return P[idx].mean(0)


def roi_band_features(P: np.ndarray, freqs: np.ndarray, ch_names: list[str], cfg: dict) -> dict:
    """Relative band power and theta/alpha ratio of each ROI's mean spectrum, plus posterior alpha centre of gravity."""
    out = {}
    for name, roi in cfg["rois"].items():
        S = roi_spectrum(P, ch_names, roi)
        tot = band_power(S, freqs, *cfg["psd"]["total"])
        for b, (lo, hi) in cfg["psd"]["bands"].items():
            out[f"{name}_{b}_rel_pct"] = float(100 * band_power(S, freqs, lo, hi) / tot)
        if {"theta", "alpha"} <= set(cfg["psd"]["bands"]):
            out[f"{name}_theta_alpha_ratio"] = float(band_power(S, freqs, *cfg["psd"]["bands"]["theta"]) /
                                                      band_power(S, freqs, *cfg["psd"]["bands"]["alpha"]))
    roi = cfg["rois"][cfg["iaf"]["roi"]]
    out["alpha_cog_hz"] = alpha_cog(freqs, roi_spectrum(P, ch_names, roi), *cfg["iaf"]["cog_hz"])
    return out


# ---------------------------------------------------------------- peaks
def alpha_cog(freqs: np.ndarray, S: np.ndarray, lo: float = 7.0, hi: float = 13.0) -> float:
    m = (freqs >= lo) & (freqs <= hi)
    return float((freqs[m] * S[m]).sum() / S[m].sum())


def conv_peak(freqs: np.ndarray, S: np.ndarray, lo: float = 7.0, hi: float = 13.0) -> float:
    """Highest strict local maximum of log10 power in [lo, hi], refined by 3-point parabolic interpolation; NaN if none."""
    y = np.log10(S)
    idx = [i for i in np.where((freqs >= lo) & (freqs <= hi))[0]
           if 0 < i < len(freqs) - 1 and y[i] > y[i - 1] and y[i] > y[i + 1]]
    if not idx:
        return np.nan
    i = max(idx, key=lambda k: y[k])
    a, b, c = y[i - 1], y[i], y[i + 1]
    den = a - 2 * b + c
    d = 0.5 * (a - c) / den if den != 0 else 0.0
    return float(freqs[i] + np.clip(d, -0.5, 0.5) * (freqs[1] - freqs[0]))


# ---------------------------------------------------------------- specparam
def _model(cfg: dict):
    s = cfg["specparam"]
    kw = dict(peak_width_limits=s["peak_width_limits"], max_n_peaks=s["max_n_peaks"],
              min_peak_height=s["min_peak_height"], peak_threshold=s["peak_threshold"],
              aperiodic_mode=s["aperiodic_mode"], verbose=False)
    try:  # the validated pipeline used fooof 1.1; specparam is its successor
        from fooof import FOOOF
        return FOOOF(**kw), "fooof"
    except ImportError:
        from specparam import SpectralModel
        return SpectralModel(**kw), "specparam"


def fit_specparam(freqs: np.ndarray, spectrum: np.ndarray, cfg: dict) -> dict:
    """Fit periodic + aperiodic model; apply the validity rules; never force a peak.

    A band peak is valid only if the model R^2 >= min_r2 and the peak power >= min_peak_pw. Invalid peaks are
    reported as NaN with the reason, and the unvalidated values are kept in *_unvalidated columns.
    """
    s = cfg["specparam"]
    fm, lib = _model(cfg)
    try:
        fm.fit(freqs, spectrum, list(s["freq_range"]))
    except Exception as e:
        return dict(fit_ok=False, fit_fail_reason=str(e)[:120], library=lib)
    if lib == "fooof":
        ap, pk, r2, err = fm.aperiodic_params_, fm.peak_params_, fm.r_squared_, fm.error_
    else:
        ap = fm.results.params.aperiodic.params if hasattr(fm, "results") else fm.aperiodic_params_
        pk = fm.results.params.periodic.params if hasattr(fm, "results") else fm.peak_params_
        r2 = fm.results.metrics.results["gof_rsquared"] if hasattr(fm, "results") else fm.r_squared_
        err = np.nan
    pk = np.asarray(pk) if len(pk) else np.zeros((0, 3))
    o = dict(fit_ok=True, library=lib, r2=float(r2), fit_error=float(err), offset=float(ap[0]), exponent=float(ap[-1]),
             n_peaks=int(len(pk)), fit_valid=bool(r2 >= s["min_r2"]))
    for b, (lo, hi) in s["peak_bands"].items():
        inband = (pk[:, 0] >= lo) & ((pk[:, 0] <= hi) if b == "alpha" else (pk[:, 0] < hi))
        sel = pk[inband]
        if len(sel) == 0:
            o.update({f"{b}_cf": np.nan, f"{b}_pw": np.nan, f"{b}_bw": np.nan, f"{b}_peak_valid": False,
                      f"{b}_missing_reason": "no peak detected in band"})
            continue
        p = sel[np.argmax(sel[:, 1])]
        reason = "" if p[1] >= s["min_peak_pw"] else f"peak power {p[1]:.3f} < {s['min_peak_pw']}"
        if r2 < s["min_r2"]:
            reason = (reason + "; " if reason else "") + f"model R2 {r2:.3f} < {s['min_r2']}"
        ok = reason == ""
        o.update({f"{b}_cf": float(p[0]) if ok else np.nan, f"{b}_pw": float(p[1]) if ok else np.nan,
                  f"{b}_bw": float(p[2]) if ok else np.nan, f"{b}_peak_valid": ok, f"{b}_missing_reason": reason,
                  f"{b}_cf_unvalidated": float(p[0]), f"{b}_pw_unvalidated": float(p[1])})
    return o


# ---------------------------------------------------------------- IAF
def _iaf_estimates(freqs, S, cfg):
    f = fit_specparam(freqs, S, cfg)
    lo, hi = cfg["iaf"]["search_hz"]
    return dict(conv_peak=conv_peak(freqs, S, lo, hi), cog=alpha_cog(freqs, S, *cfg["iaf"]["cog_hz"]),
                specparam_cf=f.get("alpha_cf", np.nan), _alpha_present=bool(f.get("alpha_peak_valid", False)),
                _reason=f.get("alpha_missing_reason", f.get("fit_fail_reason", "")))


def estimate_iaf(psd_epochs: np.ndarray, freqs: np.ndarray, ch_names: list[str], onsets_s: np.ndarray, cfg: dict) -> dict:
    """Three IAF estimates (local peak, CoG, specparam alpha CF) with a split-half reliability rule fixed in advance.

    An estimate is reliable if it exists on the whole recording (CoG and specparam also need a valid alpha peak,
    otherwise the CoG is a 1/f centroid) and the two chronological halves agree within max_half_diff_hz.
    The primary IAF is the configured method if reliable, otherwise missing: nothing is imputed.
    """
    roi = cfg["rois"][cfg["iaf"]["roi"]]
    idx = [ch_names.index(c) for c in roi if c in ch_names]
    order = np.argsort(onsets_s)
    h = len(order) // 2
    full = _iaf_estimates(freqs, psd_epochs[:, idx].mean((0, 1)), cfg)
    nan = dict(conv_peak=np.nan, cog=np.nan, specparam_cf=np.nan, _alpha_present=False, _reason="")
    h1 = _iaf_estimates(freqs, psd_epochs[order[:h]][:, idx].mean((0, 1)), cfg) if h >= 1 else nan
    h2 = _iaf_estimates(freqs, psd_epochs[order[h:]][:, idx].mean((0, 1)), cfg) if h >= 1 else nan
    out = dict(n_epochs=len(order), alpha_periodic_component_present=full["_alpha_present"],
               specparam_missing_reason=full["_reason"])
    tol = cfg["iaf"]["max_half_diff_hz"]
    for m in ["conv_peak", "cog", "specparam_cf"]:
        exists = np.isfinite(full[m]) and (full["_alpha_present"] if m in ("cog", "specparam_cf") else True)
        dd = abs(h1[m] - h2[m]) if np.isfinite(h1[m]) and np.isfinite(h2[m]) else np.nan
        rel = bool(exists and np.isfinite(dd) and dd <= tol)
        why = ("" if rel else "not defined on full recording" if not np.isfinite(full[m]) else
               "no alpha periodic component" if not exists else "undefined in a chronological half"
               if not np.isfinite(dd) else f"half-split difference {dd:.2f} Hz > {tol} Hz")
        out.update({f"{m}_hz": full[m], f"{m}_half1_hz": h1[m], f"{m}_half2_hz": h2[m], f"{m}_half_abs_diff_hz": dd,
                    f"{m}_reliable": rel, f"{m}_unreliable_reason": why})
    pm = cfg["iaf"]["primary_method"]
    out["iaf_primary_hz"] = out[f"{pm}_hz"] if out[f"{pm}_reliable"] else np.nan
    out["iaf_primary_method"] = pm if out[f"{pm}_reliable"] else "none (missing)"
    return out


def individual_bands(iaf: float, cfg: dict) -> dict:
    """Bands anchored on IAF (half-open); empty if IAF is missing."""
    if not np.isfinite(iaf):
        return {}
    return {b: (iaf + lo, iaf + hi) for b, (lo, hi) in cfg["iaf"]["bands"].items()}


def individual_band_features(P: np.ndarray, freqs: np.ndarray, ch_names: list[str], iaf: float, cfg: dict) -> dict:
    out = {}
    bands = individual_bands(iaf, cfg)
    for name, roi in cfg["rois"].items():
        S = roi_spectrum(P, ch_names, roi)
        tot = band_power(S, freqs, *cfg["psd"]["total"])
        for b, (lo, hi) in bands.items():
            out[f"{name}_{b}_rel_pct"] = float(100 * band_power(S, freqs, lo, hi) / tot)
            if lo < cfg["filters"]["l_freq"] + 1.0:
                out[f"{name}_{b}_near_highpass"] = True   # label: band reaches the high-pass transition
    return out


def spectral_features(epochs: mne.Epochs, cfg: dict) -> tuple[dict, pd.DataFrame, np.ndarray, np.ndarray]:
    """All spectral features of one recording: ROI features, specparam, IAF, individual bands; per-channel table."""
    psd, freqs = epoch_psd(epochs, cfg)
    P = psd.mean(0)
    ch = list(epochs.ch_names)
    feats = roi_band_features(P, freqs, ch, cfg)
    roi = cfg["rois"][cfg["specparam"]["roi"]]
    sp = fit_specparam(freqs, roi_spectrum(P, ch, roi), cfg)
    feats.update({f"specparam_{k}": v for k, v in sp.items() if not k.startswith("_")})
    onsets = epochs.events[:, 0] / epochs.info["sfreq"]
    iaf = estimate_iaf(psd, freqs, ch, onsets, cfg)
    feats.update({f"iaf_{k}" if not k.startswith("iaf_") else k: v for k, v in iaf.items()})
    feats.update(individual_band_features(P, freqs, ch, iaf["iaf_primary_hz"], cfg))
    table = channel_band_table(P, freqs, ch, cfg)
    ap = [fit_specparam(freqs, P[i], cfg) for i in range(len(ch))]
    table["aperiodic_exponent"] = [a.get("exponent", np.nan) for a in ap]
    table["specparam_r2"] = [a.get("r2", np.nan) for a in ap]
    table["specparam_fit_valid"] = [a.get("fit_valid", False) for a in ap]
    return feats, table, P, freqs
