# eeg-pipeline (plugin)

A framework for EEG processing projects: how to set them up, run them and check them, with a tested Python package that does the work.

## Install

In Claude Code:

```
/plugin install eeg-pipeline --marketplace MehranRz22/eeg-pipeline
```

On older Claude Code versions, add the marketplace first, then install:

```
/plugin marketplace add MehranRz22/eeg-pipeline
/plugin install eeg-pipeline@mehran-eeg
```

## Skills

| Skill | What it covers |
|---|---|
| eeg-workflow | The framework: project scoping, config and hashes, file inventory, validation first, pilot, full run, features, validation of results, hand-over. Rules: raw data read-only, parameters fixed before results, label instead of delete, no inferential statistics in processing. |
| eeg-preprocessing | Filters, bad-channel detection (4 robust criteria), average reference, ICA (fixed 30 components) + ICLabel removal rule, interpolation, epochs, review of ICA figures, special cases (walking, few channels, 60 Hz). |
| eeg-spectral-features | Welch spectra, half-open bands, relative power, specparam validity rules, IAF with split-half reliability, individual bands. |
| eeg-connectivity-spatial | Debiased wPLI² (multitaper), average reference vs CSD vs linked reference, topographies and connectivity figures. |
| eeg-validation-qc | Known-answer checks, regression tests for corrections, reproduction checks, QC review, manifest and hand-over. |

## Python package

`python/` holds `eegpipe` (install with `pip install -e "python[validation]"`, test with `python -m pytest python/tests`). See `python/README.md`.

Its defaults reproduce the audited and independently validated pipeline used for OpenNeuro ds007526 exactly on real recordings.

Author: Mehran Rezvanpour. License: MIT (see `LICENSE`).
