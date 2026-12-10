# eegpipe

A validated, documented EEG processing workflow in MNE-Python: preprocessing (filters, robust bad-channel detection, ICA + ICLabel, interpolation, epochs), spectral features (band power, specparam/FOOOF, individual alpha frequency and bands), wPLI² connectivity, spatial representations (average reference, CSD, linked reference), known-answer validation, QC flags and provenance.

The defaults are the parameters of a pipeline that was audited and independently validated on OpenNeuro ds007526 (resting and treadmill-walking EEG, Parkinson's disease). On real recordings this package reproduces the original pipeline exactly: same bad channels, same removed ICA components, ICLabel probabilities within 3e-8, same epoch counts, wPLI² matrices within 3e-16.

## Install

```bash
pip install -e ".[validation]"
python -m pytest tests          # 21 tests, about 15 s
```

## Use

```bash
eegpipe config   --out project.yaml                     # default parameters to edit (or start from configs/ds007526.yaml)
eegpipe validate --config project.yaml --out validation.csv
eegpipe scan     --files files.csv --config project.yaml --out file_qc.csv
eegpipe run      --files files.csv --config project.yaml --out results/ --figures
```

`files.csv` has the columns `id`, `path` and any metadata (group, condition ...). Each run writes `config.yaml`, `records.jsonl`, `qc_table.csv`, `features.csv`, ICA models and component tables, clean epochs, spectra, per-channel features, connectivity matrices, optional ICA review figures and a SHA-256 `manifest.json`. Raw files are only read.

```python
from eegpipe.config import load_config
from eegpipe.io import load_raw
from eegpipe.preprocessing import preprocess
from eegpipe.spectral import spectral_features

cfg = load_config("configs/ds007526.yaml")
raw, info = load_raw("sub-001_task-rest_eeg.set", cfg)
res = preprocess(raw, cfg)                 # epochs, ICA, component table, QC record, flags
feats, per_channel, P, freqs = spectral_features(res.epochs, cfg)
```

## Rules built in

Fixed number of ICA components (never a variance rule); components removed only if an artifact class has probability ≥ 0.80; flatness tested before re-referencing; half-open frequency bands; no specparam peak without R² ≥ 0.90 and peak power ≥ 0.15; IAF only when reliable across the two halves of the recording, never imputed; doubtful items labelled, never deleted; no inferential statistics.

## Modules

`config` · `io` · `preprocessing` · `spectral` · `connectivity` · `spatial` · `validation` · `figures` · `provenance` · `pipeline` · `cli`

Author: Mehran Rezvanpour.
