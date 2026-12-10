---
name: eeg-validation-qc
description: Validates an EEG processing pipeline and its outputs before results are used — known-answer tests on synthetic signals, regression tests for corrected functions, reproduction of stored values, quality-control tables and flags, visual review of flagged recordings, hashes and manifests, and a documented hand-over. Use when the user asks to validate or audit an EEG pipeline, check preprocessing quality, write a QC report, test a correction, or confirm that results are reproducible.
---

# Validation and quality control

Implemented in `eegpipe.validation`, `eegpipe.provenance` and the package tests (`python/tests`). Validate as if someone else had written the code.

## 1. Known-answer checks (before real data, and after any change)

Run `eegpipe validate --config project.yaml --out validation.csv` and the tests (`python -m pytest python/tests`). Each check has an expected value and a tolerance set before it runs:

| Check | Expected |
|---|---|
| band power of on-grid sinusoids | A²/2 in the band that contains the frequency (±2 %) |
| white-noise PSD level | 2σ²/fs (±3 %) |
| specparam on synthetic spectra | exponent ±0.1, alpha CF ±0.3 Hz |
| wPLI² of a 90° lagged pair / independent noise | ≥ 0.9 / within ±0.1 of 0 |
| own wPLI² vs MNE-Connectivity | identical (≤ 1e−10) |
| CSD under two references | identical (≤ 1e−6 relative) |
| bad-channel detector | dead, exact-zero, flat, DC, noisy and loud channels caught; no false flats |
| end-to-end synthetic recording | runs, labels the dead channel, writes every output, raw file unchanged, manifest verifies |

Add a check for every parameter the project changes. A failing check stops the project.

## 2. Reproduction checks

Before a new stage computes anything, it must reproduce what the previous stage stored (e.g. recompute spectra from saved epochs and compare with saved spectra; recompute one wPLI² matrix). Record the maximum difference. Small float differences (≈ 1e−7 from float32 storage) are expected; anything larger is a defect.

## 3. QC review

- QC table: counts by group/condition at each stage (files, processed, primary QC, with features); flags and their frequencies; epochs, bad channels, components removed, variance removed (medians and ranges, no tests).
- Visual review of every flagged recording: ICA figure, spectra, bad channels. Classify each (EMG, model misfit, non-neural peak, low SNR, artefact) and store the decision as a label with a reason.
- Line noise: measure in raw files and after filtering (attenuation in dB).
- Acquisition differences (formats, durations, marker counts) stored per recording.

## 4. Fixing a defect

1. Write the finding: what, where, how found, which recordings.
2. Write the corrected function as a new version beside the frozen one (never edit frozen code).
3. Write regression tests that fail on the old version and pass on the new one, plus tests showing nothing else changed.
4. Reprocess only affected recordings; list every changed value (cell-level correction log).
5. Verify that unaffected outputs are byte-identical.

## 5. Provenance and hand-over

`provenance.write_manifest(out)` stores SHA-256 and size of every output, versions and code hashes; `verify_manifest(out)` lists anything changed. Hand over: master table, data dictionary, label sets with definitions and counts, missing-data report, QC table, correction log, manifest, and a methods-and-results report with example figures (ICA decomposition of one control and one patient, a topography, a connectivity matrix). Inferential statistics are not part of this stage.
