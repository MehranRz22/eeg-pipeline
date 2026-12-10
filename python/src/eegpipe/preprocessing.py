"""Preprocessing: edges, filters, bad channels, average reference, ICA + ICLabel, interpolation, epochs.

Each step returns what it decided, so that every recording gets a full QC record. Nothing is deleted silently:
recordings or components that look doubtful are flagged for review and kept.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import mne
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


# ---------------------------------------------------------------- edges and filters
def mark_edges(raw: mne.io.BaseRaw, edge_s: float) -> mne.io.BaseRaw:
    """Annotate the first and last `edge_s` seconds as BAD_edge (filter transients, cap settling)."""
    T = raw.times[-1]
    raw.annotations.append([0.0, T - edge_s], [edge_s, edge_s], ["BAD_edge", "BAD_edge"])
    return raw


def notch_and_highpass(raw: mne.io.BaseRaw, cfg: dict) -> mne.io.BaseRaw:
    f = cfg["filters"]
    picks = ["eeg", "eog"] if "eog" in raw.get_channel_types() else ["eeg"]
    if f.get("notch_hz"):
        nyq = raw.info["sfreq"] / 2
        notch = [h for h in f["notch_hz"] if h < nyq]
        if notch:
            raw.notch_filter(notch, picks=picks, verbose="ERROR")
    raw.filter(f["l_freq"], None, picks=picks, verbose="ERROR")  # zero-phase FIR (firwin, hamming)
    return raw


def lowpass(raw: mne.io.BaseRaw, cfg: dict) -> mne.io.BaseRaw:
    picks = ["eeg", "eog"] if "eog" in raw.get_channel_types() else ["eeg"]
    raw.filter(None, cfg["filters"]["h_freq"], picks=picks, verbose="ERROR")
    return raw


# ---------------------------------------------------------------- bad channels (v3.1)
def robust_z(v: np.ndarray) -> np.ndarray:
    """(v - median) / (1.4826 * MAD), NaN-aware so one 0/0 channel cannot disable a criterion."""
    med = np.nanmedian(v)
    mad = 1.4826 * np.nanmedian(np.abs(v - med))
    return (v - med) / (mad if mad > 0 else 1e-12)


def detect_bad_channels(raw_hp: mne.io.BaseRaw, candidates: list[str], cfg: dict) -> tuple[list[str], dict, dict]:
    """Four robust criteria on high-passed, notch-filtered data in the recording reference (edges already cropped).

    flat               robust amplitude of the signal BEFORE average referencing below flat_uV (catches dead channels,
                       which stop looking flat once the average of the others is subtracted)
    deviation          |robust z| of log robust amplitude above z_amp (average-referenced signal)
    low_neighbour_corr median over 2-s windows of the best correlation with the n nearest neighbours below
                       min_neighbour_corr AND its robust z below -z_corr
    hf_noise           robust z of RMS(> 45 Hz) / RMS(< 40 Hz) above z_hf
    Returns (bad channel names, {criterion: names}, metrics).
    Identical to the validated v3.1 detector, except that the neighbour maximum ignores NaN correlations, which only
    arise next to a channel that is exactly zero (v3.1 then gave its neighbours a NaN score).
    """
    b = cfg["bad_channels"] if "bad_channels" in cfg else cfg
    r = raw_hp.copy().pick(candidates)
    lo = r.copy().filter(None, 40.0, verbose="ERROR").get_data() * 1e6
    hi = r.copy().filter(45.0, None, verbose="ERROR").get_data() * 1e6 if r.info["sfreq"] > 100 else np.zeros_like(lo)
    lo_ar = lo - lo.mean(0, keepdims=True)
    amp = 1.4826 * np.median(np.abs(lo_ar - np.median(lo_ar, 1, keepdims=True)), 1)
    with np.errstate(divide="ignore"):
        z_amp = robust_z(np.log(amp))
    pos = np.array([r.info["chs"][i]["loc"][:3] for i in range(len(r.ch_names))])
    D = cdist(pos, pos)
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, 1)[:, : b["n_neighbours"]]
    sf = r.info["sfreq"]
    w = int(b.get("window_s", 2.0) * sf)
    nw = max(lo_ar.shape[1] // w, 1)
    corr = np.zeros((len(amp), nw))
    for k in range(nw):
        seg = lo_ar[:, k * w:(k + 1) * w]
        with np.errstate(invalid="ignore", divide="ignore"):
            C = np.corrcoef(seg)
        corr[:, k] = np.array([np.nanmax(C[i, nn[i]]) if np.isfinite(C[i, nn[i]]).any() else 0.0 for i in range(len(amp))])
    ncorr = np.median(corr, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        hf = np.sqrt((hi ** 2).mean(1)) / np.sqrt((lo ** 2).mean(1))
    z_hf = robust_z(hf)
    names = np.array(r.ch_names)
    amp_pre_ref = 1.4826 * np.median(np.abs(lo - np.median(lo, 1, keepdims=True)), 1)
    crit = {
        "flat": list(names[amp_pre_ref < b["flat_uV"]]),
        "deviation": list(names[np.abs(z_amp) > b["z_amp"]]),
        "low_neighbour_corr": list(names[(ncorr < b["min_neighbour_corr"]) & (robust_z(ncorr) < -b["z_corr"])]),
        "hf_noise": list(names[z_hf > b["z_hf"]]),
    }
    bads = sorted({str(c) for v in crit.values() for c in v})
    metrics = pd.DataFrame(dict(channel=r.ch_names, robust_amp_uV=amp, robust_amp_pre_ref_uV=amp_pre_ref,
                                z_amp=z_amp, neighbour_corr=ncorr, z_hf=z_hf))
    return bads, {k: [str(x) for x in v] for k, v in crit.items()}, {"table": metrics, "median_neighbour_corr": float(np.median(ncorr))}


# ---------------------------------------------------------------- ICA
def fit_ica(raw: mne.io.BaseRaw, cfg: dict) -> mne.preprocessing.ICA:
    """Picard (extended Infomax objective), fixed number of components (capped by the data rank)."""
    ic = cfg["ica"]
    n_good = len(mne.pick_types(raw.info, eeg=True, exclude="bads"))
    n_comp = int(min(ic["n_components"], n_good - 1))
    ica = mne.preprocessing.ICA(n_components=n_comp, method=ic["method"], fit_params=dict(ic["fit_params"]),
                                random_state=ic["random_state"], max_iter=ic["max_iter"])
    ica.fit(raw, picks="eeg", reject=dict(eeg=ic["fit_reject_uV"] * 1e-6), tstep=ic["fit_tstep_s"],
            reject_by_annotation=True, verbose="ERROR")
    return ica


def component_table(raw: mne.io.BaseRaw, ica: mne.preprocessing.ICA, cfg: dict) -> pd.DataFrame:
    """ICLabel class and probability, variance removed by each component (pvaf, EEGLAB style) and |r| with EOG."""
    from mne_icalabel import label_components
    lab = label_components(raw, ica, method="iclabel")
    labels, probs = list(lab["labels"]), np.asarray(lab["y_pred_proba"], float)
    edge = cfg["edges"]["edge_s"]
    Xc = raw.copy().crop(edge, raw.times[-1] - edge)
    V0 = Xc.get_data(picks="eeg").var(1).sum()
    keep_excl = list(ica.exclude)
    ica.exclude = []
    pvaf = np.array([100 * (1 - ica.apply(Xc.copy(), exclude=[k], verbose="ERROR").get_data(picks="eeg").var(1).sum() / V0)
                     for k in range(ica.n_components_)])
    ica.exclude = keep_excl
    src = ica.get_sources(raw).get_data()
    eog_names = [c for c, t in zip(raw.ch_names, raw.get_channel_types()) if t == "eog"]
    if eog_names:
        eogd = raw.get_data(picks=eog_names)
        eog_r = np.array([[abs(np.corrcoef(src[k], eogd[j])[0, 1]) for j in range(len(eog_names))]
                          for k in range(ica.n_components_)]).max(1)
    else:
        eog_r = np.full(ica.n_components_, np.nan)
    return pd.DataFrame(dict(component=range(ica.n_components_), iclabel=labels, prob=probs,
                             pvaf_removed_pct=pvaf, max_abs_eog_corr=eog_r))


def select_components(table: pd.DataFrame, cfg: dict) -> tuple[list[int], list[int]]:
    """Removal rule: artifact class AND probability >= exclude_prob. Brain and 'other' are always kept.
    Review: artifact class with probability in [review_prob, exclude_prob) and pvaf >= review_min_pvaf_pct (kept)."""
    c = cfg["iclabel"]
    art = table.iclabel.isin(c["exclude_labels"])
    excl = table.component[art & (table.prob >= c["exclude_prob"])].astype(int).tolist()
    review = table.component[(~table.iclabel.isin(["brain", "other"])) & (table.prob >= c["review_prob"]) &
                             (table.prob < c["exclude_prob"]) & (table.pvaf_removed_pct >= c["review_min_pvaf_pct"])
                             ].astype(int).tolist()
    return excl, review


# ---------------------------------------------------------------- epochs
def make_epochs(clean: mne.io.BaseRaw, cfg: dict) -> tuple[mne.Epochs, dict]:
    ep, edge = cfg["epochs"], cfg["edges"]["edge_s"]
    evs = mne.make_fixed_length_events(clean, id=1, start=edge, duration=ep["duration_s"], overlap=ep["overlap_s"])
    epochs = mne.Epochs(clean, evs, event_id=1, tmin=0.0, tmax=ep["duration_s"] - 1.0 / clean.info["sfreq"],
                        baseline=None, reject_by_annotation=True, preload=True, verbose="ERROR")
    epochs.pick("eeg")
    n_after_annot = len(epochs)
    epochs.drop_bad(reject=dict(eeg=ep["reject_ptp_uV"] * 1e-6), flat=dict(eeg=ep["flat_ptp_uV"] * 1e-6), verbose="ERROR")
    drop_ch = pd.Series([c for log in epochs.drop_log for c in log if c not in ("BAD_edge", "boundary", "IGNORED")]).value_counts()
    info = dict(n_after_annotations=n_after_annot, n_amplitude_rejected=n_after_annot - len(epochs),
                n_clean_epochs=len(epochs), clean_duration_s=len(epochs) * ep["duration_s"],
                top_rejecting_channels=";".join(f"{k}:{v}" for k, v in drop_ch.head(5).items()))
    return epochs, info


# ---------------------------------------------------------------- the whole stage
@dataclass
class PreprocResult:
    epochs: mne.Epochs | None
    ica: mne.preprocessing.ICA | None
    ic_table: pd.DataFrame | None
    badchan_metrics: pd.DataFrame | None
    record: dict = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    raw_ica_input: mne.io.BaseRaw | None = None   # the signal ICA was fitted on (for figures and checks)


def preprocess(raw: mne.io.BaseRaw, cfg: dict, keep_ica_input: bool = False) -> PreprocResult:
    """Run the full preprocessing on an in-memory Raw (the file on disk is never touched)."""
    rec, flags = {}, []
    edge = cfg["edges"]["edge_s"]
    mark_edges(raw, edge)
    notch_and_highpass(raw, cfg)
    ref = cfg["io"].get("reference_channel")
    eog = [c for c, t in zip(raw.ch_names, raw.get_channel_types()) if t == "eog"]
    cand = [c for c in mne.pick_info(raw.info, mne.pick_types(raw.info, eeg=True)).ch_names if c != ref]
    hp = raw.copy().crop(edge, raw.times[-1] - edge)
    bads, crit, met = detect_bad_channels(hp, cand, cfg)
    rois = {k: set(v) for k, v in cfg["rois"].items()}
    rec.update(n_bad_channels=len(bads), bad_channels=";".join(bads),
               bad_criteria=json.dumps({k: v for k, v in crit.items() if v}),
               median_neighbour_corr=met["median_neighbour_corr"],
               roi_channels_interpolated=";".join(sorted(set(bads) & set().union(*rois.values()))) if rois else "")
    if len(bads) > cfg["bad_channels"]["max_bad_fraction"] * len(cand):
        flags.append("EXCESS_BAD_CHANNELS")
    if met["median_neighbour_corr"] < cfg["qc"]["min_median_neighbour_corr"]:
        flags.append("LOW_GLOBAL_NEIGHBOUR_CORR")
    if rois and set(bads) & set().union(*rois.values()):
        flags.append("ROI_CHANNEL_INTERPOLATED")
    raw.info["bads"] = bads
    lowpass(raw, cfg)
    raw.set_eeg_reference("average", projection=False, verbose="ERROR")
    # ICA
    ica = fit_ica(raw, cfg)
    rec.update(n_ica_components=int(ica.n_components_), ica_n_iter=int(ica.n_iter_),
               ica_converged=bool(ica.n_iter_ < cfg["ica"]["max_iter"]))
    if not rec["ica_converged"]:
        flags.append("ICA_NOT_CONVERGED")
    table = component_table(raw, ica, cfg)
    excl, review = select_components(table, cfg)
    table["excluded"] = table.component.isin(excl)
    table["review"] = table.component.isin(review)
    Xc = raw.copy().crop(edge, raw.times[-1] - edge)
    V0 = Xc.get_data(picks="eeg").var(1).sum()
    excl_var = float(100 * (1 - ica.apply(Xc.copy(), exclude=excl, verbose="ERROR").get_data(picks="eeg").var(1).sum() / V0)) if excl else 0.0
    ica.exclude = excl
    kept_eog = table.component[(table.max_abs_eog_corr > cfg["iclabel"]["eog_corr_flag"]) & ~table.excluded].tolist()
    rec.update(ica_excluded=";".join(map(str, excl)), n_ica_excluded=len(excl),
               ica_excluded_labels=";".join(table.iclabel[table.excluded]), ica_excluded_var_pct=excl_var,
               ica_review_components=";".join(map(str, review)),
               n_brain_ics_p80=int(((table.iclabel == "brain") & (table.prob >= 0.8)).sum()),
               eog_correlated_ics_kept=";".join(map(str, kept_eog)))
    if review:
        flags.append("ICA_UNCERTAIN_COMPONENTS")
    if excl_var > cfg["iclabel"]["max_excluded_var_pct"]:
        flags.append("ICA_LARGE_REMOVAL")
    if kept_eog:
        flags.append("EOG_CORRELATED_IC_KEPT")
    ica_input = raw.copy() if keep_ica_input else None
    # clean, interpolate, re-reference, epoch
    clean = ica.apply(raw.copy(), verbose="ERROR")
    if clean.info["bads"]:
        clean.interpolate_bads(reset_bads=True, mode="accurate", verbose="ERROR")
    clean.set_eeg_reference("average", projection=False, verbose="ERROR")
    epochs, einfo = make_epochs(clean, cfg)
    rec.update(einfo)
    if einfo["n_clean_epochs"] < cfg["epochs"]["min_clean_epochs"]:
        flags.append("LOW_EPOCHS")
    return PreprocResult(epochs=epochs if len(epochs) else None, ica=ica, ic_table=table, badchan_metrics=met["table"],
                         record=rec, flags=flags, raw_ica_input=ica_input)


def primary_qc(record: dict, flags: list[str], cfg: dict) -> bool:
    """Primary QC: enough clean epochs, not too many bad channels, ICA converged. Failures are labelled, not deleted."""
    return (record.get("n_clean_epochs", 0) >= cfg["epochs"]["min_clean_epochs"]
            and "EXCESS_BAD_CHANNELS" not in flags and record.get("ica_converged", False))
