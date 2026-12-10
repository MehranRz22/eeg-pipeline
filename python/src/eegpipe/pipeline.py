"""Run the whole workflow on one recording or a list of recordings, writing every output and a QC record.

Output folder layout (one folder per run):
    config.yaml              the exact parameters, with config_sha256 in records
    records.jsonl            one JSON record per recording (QC, flags, status, errors)
    qc_table.csv             the records as a table
    features.csv             one row per recording: ROI band power, specparam, IAF, individual bands, wPLI2
    ica/                     <id>-ica.fif and <id>_components.csv (class, probability, pvaf, EOG r, removed, review)
    epochs/                  <id>-epo.fif (clean epochs)
    spectra/                 <id>_psd_uV2perHz.csv (mean spectrum per channel)
    channels/                <id>_channel_features.csv (band power, exponent per channel)
    connectivity/            <id>_<band>_wpli2.csv (matrices)
    figures/                 <id>_ica.png (optional)
    manifest.json            SHA-256 of every output, versions, code hashes
Raw files are only read.
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from .config import config_hash, save_config
from .connectivity import connectivity_features
from .io import load_raw
from .preprocessing import preprocess, primary_qc
from .provenance import write_manifest
from .spectral import individual_bands, spectral_features


def run_recording(path: str | Path, outdir: str | Path, cfg: dict, rec_id: str, meta: dict | None = None,
                  figures: bool = False, connectivity: bool = True) -> tuple[dict, dict]:
    """Process one file. Returns (QC record, feature row). Errors are caught and recorded, never raised."""
    out = Path(outdir)
    for d in ["ica", "epochs", "spectra", "channels", "connectivity", "figures"]:
        (out / d).mkdir(parents=True, exist_ok=True)
    rec = dict(id=rec_id, status="OK", flags="", config_sha256=config_hash(cfg))
    rec.update(meta or {})
    feats = dict(id=rec_id, **(meta or {}))
    t0 = time.time()
    try:
        raw, r = load_raw(path, cfg)
        rec.update(r)
        res = preprocess(raw, cfg, keep_ica_input=figures)
        rec.update(res.record)
        flags = list(res.flags)
        res.ica.save(out / "ica" / f"{rec_id}-ica.fif", overwrite=True, verbose="ERROR")
        res.ic_table.to_csv(out / "ica" / f"{rec_id}_components.csv", index=False)
        res.badchan_metrics.to_csv(out / "ica" / f"{rec_id}_badchan_metrics.csv", index=False)
        if figures and res.raw_ica_input is not None:
            from .figures import plot_ica_components
            plot_ica_components(res.raw_ica_input, res.ica, res.ic_table, f"{rec_id}: ICA components",
                                str(out / "figures" / f"{rec_id}_ica.png"), cfg["edges"]["edge_s"])
        if res.epochs is None:
            raise RuntimeError("zero clean epochs")
        res.epochs.save(out / "epochs" / f"{rec_id}-epo.fif", overwrite=True, verbose="ERROR")
        f, chan, P, fr = spectral_features(res.epochs, cfg)
        feats.update(f)
        pd.DataFrame(P, index=res.epochs.ch_names, columns=np.round(fr, 3)).to_csv(out / "spectra" / f"{rec_id}_psd_uV2perHz.csv")
        chan.to_csv(out / "channels" / f"{rec_id}_channel_features.csv", index=False)
        if f.get("specparam_fit_ok") and not f.get("specparam_fit_valid", True):
            flags.append("SPECPARAM_REVIEW")
        if not np.isfinite(f.get("iaf_primary_hz", np.nan)):
            flags.append("IAF_MISSING")
        if connectivity:
            extra = {f"ind_{k}" if not k.startswith("ind_") else k: v
                     for k, v in individual_bands(f.get("iaf_primary_hz", np.nan), cfg).items()}
            cf, mats = connectivity_features(res.epochs, cfg, extra)
            feats.update(cf)
            for b, M in mats.items():
                M.to_csv(out / "connectivity" / f"{rec_id}_{b}_wpli2.csv")
            if cf["conn_nonfinite"]:
                flags.append("CONN_NONFINITE")
        rec["primary_qc"] = primary_qc(rec, flags, cfg)
        rec["flags"] = ";".join(flags)
        rec["status"] = "REVIEW" if flags else "OK"
    except Exception as e:
        rec.update(status="ERROR", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-1500:],
                   primary_qc=False)
    rec["runtime_s"] = round(time.time() - t0, 1)
    feats["primary_qc"] = rec.get("primary_qc", False)
    feats["status"] = rec["status"]
    return rec, feats


def run_dataset(files: pd.DataFrame, outdir: str | Path, cfg: dict, figures: bool = False,
                connectivity: bool = True) -> pd.DataFrame:
    """files: a table with columns id, path and any metadata (group, condition ...). Returns the QC table."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    h = save_config(cfg, out / "config.yaml")
    meta_cols = [c for c in files.columns if c not in ("id", "path")]
    recs, rows = [], []
    with open(out / "records.jsonl", "a", encoding="utf-8") as log:
        for _, r in files.iterrows():
            rec, feats = run_recording(r["path"], out, cfg, str(r["id"]), {c: r[c] for c in meta_cols},
                                       figures=figures, connectivity=connectivity)
            log.write(json.dumps(rec, default=str) + "\n")
            log.flush()
            recs.append(rec)
            rows.append(feats)
            print(f"{rec['id']}: {rec['status']} {rec.get('flags', '')} ({rec['runtime_s']} s)", flush=True)
    qc = pd.DataFrame(recs)
    qc.drop(columns=[c for c in ("traceback",) if c in qc.columns]).to_csv(out / "qc_table.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "features.csv", index=False)
    write_manifest(out, extra=dict(config_sha256=h, n_recordings=len(files)))
    return qc
