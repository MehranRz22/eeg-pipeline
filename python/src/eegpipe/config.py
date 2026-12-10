"""Pipeline configuration.

Every parameter of the pipeline lives here, so that a run is fully described by one config file and its hash.
The defaults are the parameters of the validated v3.1 pipeline (MNE-Python, resting and walking EEG, ds007526).
Change them in a project config file before any data are processed, never after looking at results.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    "version": "eegpipe-1.0 (v3.1 defaults)",
    "io": {
        "eog_channels": [],            # e.g. ["EOG1", "EOG2", "EOG3", "EOG4"]
        "rename": {},                  # e.g. {"VREF": "Cz"}: recording reference channel kept as an EEG channel
        "reference_channel": None,     # name of the zero-valued recording reference (left out of bad-channel detection)
        "montage": "standard_1005",
        "misc_channels": [],
    },
    "edges": {"edge_s": 2.0},          # first and last seconds annotated BAD_edge
    "filters": {
        "notch_hz": [50.0, 100.0],     # line frequency and harmonic (60/120 Hz in the Americas)
        "l_freq": 1.0,                 # high-pass before bad channels and ICA (zero-phase FIR)
        "h_freq": 40.0,                # low-pass after bad-channel detection
    },
    "bad_channels": {                  # v3.1 detector (flatness tested before average reference)
        "n_neighbours": 4,
        "flat_uV": 0.5,                # robust amplitude below this = flat / dead
        "z_amp": 3.5,                  # |robust z| of log robust amplitude
        "min_neighbour_corr": 0.4,     # and robust z of neighbour correlation below -z_corr
        "z_corr": 3.0,
        "z_hf": 5.0,                   # robust z of (power > 45 Hz) / (power < 40 Hz)
        "max_bad_fraction": 0.15,      # recording fails QC above this
        "window_s": 2.0,
    },
    "reference": {"type": "average"},
    "ica": {
        "n_components": 30,            # FIXED for every recording (never a variance rule)
        "method": "picard",
        "fit_params": {"ortho": False, "extended": True},
        "random_state": 97,
        "max_iter": 1000,
        "fit_reject_uV": 500.0,
        "fit_tstep_s": 2.0,
    },
    "iclabel": {
        "exclude_labels": ["eye blink", "heart beat", "muscle artifact", "channel noise", "line noise"],
        "exclude_prob": 0.80,          # removed only if artifact class AND probability >= this
        "review_prob": 0.50,           # artifact class in [review_prob, exclude_prob) and pvaf >= min -> flagged, kept
        "review_min_pvaf_pct": 5.0,
        "max_excluded_var_pct": 50.0,  # flag if ICA removes more variance than this
        "eog_corr_flag": 0.7,          # flag a kept component correlating with EOG above this
    },
    "epochs": {
        "duration_s": 4.0,
        "overlap_s": 0.0,
        "reject_ptp_uV": 150.0,
        "flat_ptp_uV": 0.3,
        "min_clean_epochs": 20,
    },
    "psd": {
        "method": "welch",
        "window": "hann",
        "n_per_seg_s": 2.0,
        "overlap_frac": 0.5,
        "fmin": 0.5,
        "fmax": 45.0,
        "bands": {"theta": [4.0, 8.0], "alpha": [8.0, 13.0], "beta": [13.0, 30.0]},
        "total": [1.0, 40.0],          # denominator of relative power
    },
    "rois": {
        "roi8": ["F3", "F4", "C3", "C4", "CP1", "CP2", "P3", "P4"],
        "posterior": ["O1", "Oz", "O2", "PO3", "POz", "PO4", "Pz", "P3", "P4"],
    },
    "specparam": {
        "freq_range": [2.0, 35.0],
        "aperiodic_mode": "fixed",
        "peak_width_limits": [1.0, 8.0],
        "max_n_peaks": 6,
        "min_peak_height": 0.1,
        "peak_threshold": 2.0,
        "peak_bands": {"theta": [3.0, 7.0], "alpha": [7.0, 14.0], "beta": [14.0, 30.0]},
        "min_peak_pw": 0.15,           # a peak counts as valid only above this
        "min_r2": 0.90,                # fits below are flagged for review
        "roi": "posterior",
    },
    "iaf": {
        "roi": "posterior",
        "search_hz": [7.0, 13.0],
        "cog_hz": [7.0, 13.0],
        "primary_method": "specparam_cf",   # specparam_cf | conv_peak | cog
        "max_half_diff_hz": 1.0,             # reliable only if both chronological halves agree within this
        "bands": {                           # offsets from IAF, half-open
            "ind_theta": [-6.0, -2.0],
            "lower_alpha": [-2.0, 0.0],
            "upper_alpha": [0.0, 2.0],
            "ind_alpha": [-2.0, 2.0],
        },
    },
    "connectivity": {
        "method": "wpli2_debiased",
        "mt_bandwidth": 2.0,
        "mt_low_bias": True,
        "fmin": 1.0,                   # start at 1 Hz so individual theta is never truncated
        "fmax": 35.0,
        "bands": {"alpha": [8.0, 13.0], "beta": [13.0, 30.0]},
    },
    "spatial": {
        "representations": ["avg_ref", "csd", "linked"],
        "csd": {"lambda2": 1e-5, "stiffness": 4, "n_legendre_terms": 50},
        "linked_reference": ["TP9", "TP10"],
        "exclude_from_maps": [],       # e.g. ["TP9", "TP10", "Cz"] so all representations share one channel set
    },
    "qc": {
        "min_median_neighbour_corr": 0.6,
    },
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None = None, **overrides: Any) -> dict:
    """Defaults, then a YAML or JSON project file, then keyword overrides (nested dicts merge)."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path is not None:
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yaml", ".yml"):
            import yaml
            user = yaml.safe_load(text) or {}
        else:
            user = json.loads(text)
        cfg = _merge(cfg, user)
    if overrides:
        cfg = _merge(cfg, overrides)
    return cfg


def config_hash(cfg: dict) -> str:
    """SHA-256 of the canonical JSON form: two runs with the same hash used the same parameters."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def save_config(cfg: dict, path: str | Path) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml
        p.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    else:
        p.write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
    return config_hash(cfg)
