import warnings

import mne
import numpy as np
import pytest

from eegpipe.config import load_config

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

# 61 channels of the ds007526 montage (10-10 positions); Cz is the recording reference
CH61 = ["F10", "AF4", "F2", "FCz", "Fp2", "Fz", "FC1", "AFz", "F1", "Fp1", "AF3", "F3", "F5", "FC5", "FC3", "C1", "F9",
        "F7", "FT7", "C3", "CP1", "C5", "T9", "T7", "TP7", "CP5", "P5", "P3", "TP9", "P7", "P1", "P9", "PO3", "Pz",
        "O1", "POz", "Oz", "PO4", "O2", "P2", "CP2", "P4", "P10", "P8", "P6", "CP6", "TP10", "TP8", "C6", "C4", "C2",
        "T8", "FC4", "FC2", "T10", "FT8", "FC6", "F8", "F6", "F4", "Cz"]


@pytest.fixture(scope="session")
def cfg():
    return load_config(io={"reference_channel": "Cz"})


@pytest.fixture(scope="session")
def ch61():
    return list(CH61)


def make_raw(ch, fs=250.0, T=120.0, dead=(), zero=(), flat=(), dc=(), hf=(), loud=(), seed=0):
    """Spatially smooth synthetic EEG in a Cz recording reference, with optional bad channels."""
    from eegpipe.validation import synthetic_eeg
    raw = synthetic_eeg(ch, fs, T, seed)
    X = raw.get_data()
    X -= X[ch.index("Cz")]
    rng = np.random.default_rng(seed + 100)
    n = X.shape[1]
    for c in dead:
        X[ch.index(c)] = 0.31893415625          # constant value of the dead channels in ds007526
    for c in zero:
        X[ch.index(c)] = 0.0
    for c in flat:
        X[ch.index(c)] = rng.normal(0, 0.1e-6, n)
    for c in dc:
        X[ch.index(c)] = 50e-6
    for c in hf:
        e = mne.filter.filter_data(rng.normal(0, 1, n)[None], fs, 55.0, 120.0, verbose=False)[0]
        X[ch.index(c)] += e / e.std() * 10e-6
    for c in loud:
        X[ch.index(c)] *= 8
    out = mne.io.RawArray(X, raw.info, verbose="ERROR")
    return out
