"""End to end on a short synthetic recording with EOG blinks and a dead channel: runs, writes outputs, labels problems."""
import json

import mne
import numpy as np
import pandas as pd

from eegpipe.config import load_config
from eegpipe.pipeline import run_dataset
from eegpipe.provenance import verify_manifest
from conftest import make_raw


def test_end_to_end(tmp_path, ch61):
    fs = 250.0
    raw = make_raw(ch61, fs=fs, T=150.0, dead=["P1"], seed=7)
    X = raw.get_data()
    t = np.arange(X.shape[1]) / fs
    blinks = np.zeros_like(t)
    for t0 in np.arange(3, 145, 4.1):                       # blink-like bumps, strongest at the front
        blinks += 120e-6 * np.exp(-((t - t0) ** 2) / (2 * 0.08 ** 2))
    pos = np.array([c["loc"][:3] for c in raw.info["chs"]])
    front = np.clip((pos[:, 1] - pos[:, 1].min()) / np.ptp(pos[:, 1]), 0, 1) ** 2
    X += front[:, None] * blinks[None]
    X[ch61.index("Cz")] = 0.0
    eog = np.stack([blinks + 2e-6 * np.random.default_rng(1).normal(size=t.size)])
    info = mne.create_info(ch61 + ["EOG1"], fs, ["eeg"] * len(ch61) + ["eog"])
    info.set_montage("standard_1005", on_missing="ignore")
    full = mne.io.RawArray(np.vstack([X, eog]), info, verbose="ERROR")
    f = tmp_path / "sub-01_raw.fif"
    full.save(f, verbose="ERROR")
    before = f.read_bytes()
    cfg = load_config(io={"reference_channel": "Cz", "eog_channels": ["EOG1"]}, ica={"n_components": 15})
    files = pd.DataFrame(dict(id=["sub-01"], path=[str(f)], group=["test"]))
    out = tmp_path / "results"
    qc = run_dataset(files, out, cfg, figures=True)
    r = qc.iloc[0]
    assert r.status in ("OK", "REVIEW"), r.get("error")
    assert "P1" in r.bad_channels.split(";")
    assert r.n_clean_epochs >= 20
    feats = pd.read_csv(out / "features.csv")
    assert np.isfinite(feats.loc[0, "roi8_alpha_rel_pct"]) and np.isfinite(feats.loc[0, "alpha_wpli2_global"])
    comp = pd.read_csv(out / "ica" / "sub-01_components.csv")
    assert len(comp) == 15 and {"iclabel", "prob", "excluded", "review"} <= set(comp.columns)
    assert (out / "figures" / "sub-01_ica.png").exists()
    assert f.read_bytes() == before                          # raw file untouched
    assert verify_manifest(out) == []                       # every output listed and unchanged
    rec = json.loads((out / "records.jsonl").read_text().splitlines()[0])
    assert rec["config_sha256"]
