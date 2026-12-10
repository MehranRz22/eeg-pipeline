"""Spatial representations of the same clean epochs: average reference, surface Laplacian (CSD), linked reference."""
from __future__ import annotations

import mne
import numpy as np
import pandas as pd

from .spectral import band_power, epoch_psd


def represent(epochs: mne.Epochs, rep: str, cfg: dict, montage: mne.channels.DigMontage | None = None) -> mne.Epochs:
    """Return a copy of the epochs in one representation.

    avg_ref   the pipeline output itself
    csd       spherical-spline surface Laplacian (lambda2, stiffness, Legendre terms from the config); pass `montage`
              to use measured or template positions instead of the default montage
    linked    re-referenced to the mean of cfg['spatial']['linked_reference'] (e.g. TP9/TP10)
    """
    s = cfg["spatial"]
    e = epochs.copy()
    if rep == "avg_ref":
        return e
    if rep == "csd":
        if montage is not None:
            e = e.pick([c for c in e.ch_names if c in montage.ch_names])
            e.set_montage(montage)
        return mne.preprocessing.compute_current_source_density(e, **s["csd"], verbose="ERROR")
    if rep == "linked":
        return e.set_eeg_reference(list(s["linked_reference"]), projection=False, verbose="ERROR")
    raise ValueError(f"unknown representation {rep!r}")


def channel_maps(epochs: mne.Epochs, cfg: dict, reps: list[str] | None = None, montage=None) -> pd.DataFrame:
    """Relative band power per channel under each representation, on one shared channel set (for topographies)."""
    reps = reps or cfg["spatial"]["representations"]
    excl = set(cfg["spatial"].get("exclude_from_maps", []))
    rows = []
    for rep in reps:
        e = represent(epochs, rep, cfg, montage if rep == "csd" else None)
        keep = [c for c in e.ch_names if c not in excl]
        e = e.pick(keep)
        psd, fr = epoch_psd(e, cfg)
        P = psd.mean(0)
        tot = band_power(P, fr, *cfg["psd"]["total"])
        for b, (lo, hi) in cfg["psd"]["bands"].items():
            v = 100 * band_power(P, fr, lo, hi) / tot
            rows += [dict(representation=rep, band=b, channel=c, rel_pct=float(x)) for c, x in zip(keep, v)]
    return pd.DataFrame(rows)


def montage_from_tsv(path: str, nasion_y: float = 0.0984202306) -> mne.channels.DigMontage:
    """Montage from a BIDS electrodes.tsv (name, x, y, z in metres, head frame). Fiducials from the coordsystem file."""
    t = pd.read_csv(path, sep="\t", encoding="utf-8-sig").set_index("name")
    pos = {c: t.loc[c, ["x", "y", "z"]].astype(float).values for c in t.index if np.isfinite(t.loc[c, ["x", "y", "z"]].astype(float)).all()}
    return mne.channels.make_dig_montage(ch_pos=pos, nasion=[0, nasion_y, 0], lpa=[-nasion_y, 0, 0], rpa=[nasion_y, 0, 0],
                                         coord_frame="head")
