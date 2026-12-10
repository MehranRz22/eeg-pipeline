"""Reading raw EEG without ever writing to it."""
from __future__ import annotations

from pathlib import Path

import mne
import numpy as np


def load_raw(path: str | Path, cfg: dict, preload: bool = True) -> tuple[mne.io.BaseRaw, dict]:
    """Read any file MNE can open (EEGLAB .set, EDF/BDF, BrainVision, FIF ...), type the channels and set the montage.

    The file itself is opened read-only; all changes happen in memory. Returns the Raw object and a record of what
    was found in the file (sampling rate, channel count, duration, annotation types, reference channel state).
    """
    io = cfg["io"]
    raw = mne.io.read_raw(str(path), preload=preload, verbose="ERROR")
    rec = dict(
        source_file=str(path),
        sfreq=float(raw.info["sfreq"]),
        n_channels_file=len(raw.ch_names),
        duration_s=float(raw.times[-1] + 1.0 / raw.info["sfreq"]),
        annotation_types=";".join(sorted(set(raw.annotations.description))),
    )
    if io.get("rename"):
        present = {k: v for k, v in io["rename"].items() if k in raw.ch_names}
        raw.rename_channels(present)
    types = {c: "eog" for c in io.get("eog_channels", []) if c in raw.ch_names}
    types.update({c: "misc" for c in io.get("misc_channels", []) if c in raw.ch_names})
    if types:
        raw.set_channel_types(types)
    ref = io.get("reference_channel")
    if ref and ref in raw.ch_names and preload:
        rec["reference_channel_is_zero"] = bool(np.allclose(raw.get_data(picks=[ref]), 0))
    if io.get("montage"):
        raw.set_montage(io["montage"], on_missing="ignore")
    rec["n_eeg"] = len(mne.pick_types(raw.info, eeg=True))
    return raw, rec


def file_qc(path: str | Path, cfg: dict) -> dict:
    """Header-level check of one file: readable, sampling rate, channels, duration, finite values, line-noise ratio."""
    out = dict(file=str(path), readable=False)
    try:
        raw, rec = load_raw(path, cfg)
    except Exception as e:  # report, never stop the scan
        out["error"] = f"{type(e).__name__}: {e}"
        return out
    out.update(rec, readable=True)
    X = raw.get_data(picks="eeg")
    out["all_finite"] = bool(np.isfinite(X).all())
    line = cfg["filters"]["notch_hz"][0] if cfg["filters"]["notch_hz"] else None
    if line and raw.info["sfreq"] > 2 * (line + 5):
        sf = raw.info["sfreq"]
        psd, f = mne.time_frequency.psd_array_welch(X, sf, fmin=line - 5, fmax=line + 5, n_fft=int(2 * sf), verbose="ERROR")
        on = np.abs(f - line) <= 0.5
        off = (np.abs(f - line) >= 2) & (np.abs(f - line) <= 5)
        ratio_db = 10 * np.log10(psd[:, on].mean(1) / psd[:, off].mean(1))
        out["line_noise_db_worst_channel"] = float(np.nanmax(ratio_db))
        out["line_noise_db_median"] = float(np.nanmedian(ratio_db))
    return out
