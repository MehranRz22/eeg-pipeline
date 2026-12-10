---
name: eeg-workflow
description: Plans and runs a complete, reproducible EEG processing project from raw files to a quality-controlled, documented feature table, using the bundled eegpipe Python package. Use when the user wants to build or run an EEG pipeline, process an EEG dataset end to end, set up a new EEG project, freeze a processing config, or prepare EEG features for a statistician.
---

# EEG processing workflow

This skill is the framework. It sets the order of work, the gates between stages and the rules that keep results trustworthy. The stage skills hold the details: `eeg-preprocessing`, `eeg-spectral-features`, `eeg-connectivity-spatial`, `eeg-validation-qc`.

## The package

The plugin ships a tested Python package, `eegpipe`, in the `python/` folder two levels above this skill's base directory (`<base>/../../python`). Its defaults are the parameters of a pipeline that was audited and independently validated on OpenNeuro ds007526 (rest and walking EEG, Parkinson's disease). Install it once into the environment where analysis code runs:

```bash
pip install -e "<base>/../../python[validation]"
```

Its tests and validation checks are the first thing to run in a new environment (`python -m pytest <base>/../../python/tests`, then `eegpipe validate`). If they fail, stop and report; do not process data with a pipeline that fails its own checks.

Command line: `eegpipe config | scan | validate | run` (see `python/src/eegpipe/cli.py`). Python API: `eegpipe.config.load_config`, `eegpipe.pipeline.run_dataset`, and the stage modules (`preprocessing`, `spectral`, `connectivity`, `spatial`, `validation`, `figures`, `provenance`).

## Non-negotiable rules

1. **Raw data are read-only.** Never write to, move or "fix" a raw file. Re-downloads replace only files proven corrupt (size or hash mismatch), and that is logged.
2. **Never overwrite earlier results.** Each run writes to a new folder. A correction is a new version (v3 → v3.1) with a change log, regression tests and a cell-level list of changed values.
3. **Parameters are fixed before results are seen.** Write the project config, save its hash, then process. Never change a threshold because of how a result looks. A change made after seeing data must be justified on processing grounds, dated and documented as an amendment.
4. **Label, do not delete.** A doubtful recording, channel, component or fit gets a flag and a reason. Nobody is removed from the table; exclusion is decided later, transparently.
5. **No inferential statistics in the processing stage.** Descriptive QC only (counts, medians, ranges). Group tests belong to the statistician, on the frozen feature table.
6. **Everything is traceable.** Config hash, code hashes, package versions and a SHA-256 manifest of every output (`eegpipe.provenance`).

## Stages and gates

Track the stages in a task list. Do not start a stage until the previous gate is passed.

**0. Scope.** Find out: dataset and format (BIDS?), conditions (rest eyes open/closed, task, walking), sampling rate, montage and recording reference, EOG/ECG/EMG channels, line frequency (50 or 60 Hz), groups, and what features the user needs. Read the dataset documentation. Gate: a written list of these facts.

**1. Project config.** Start from `eegpipe config --out project.yaml` or a profile in `python/configs/` (e.g. `ds007526.yaml`). Set channel names, reference channel, EOG, montage, notch frequencies, ROIs and bands. Leave validated defaults unless there is a processing reason; record any change with its reason in the config file's comments. Gate: config saved, hash recorded.

**2. File inventory and file QC.** Build `files.csv` (columns `id`, `path`, plus metadata such as group and condition). Run `eegpipe scan`: readability, sampling rate, channel count, duration, finite values, line-noise level. Compare durations and markers across files to detect acquisition formats or protocol changes; record any format split as metadata. Gate: every expected file accounted for; missing or corrupt files listed.

**3. Validation before real data.** Run the package tests and `eegpipe validate` (known-answer checks). If the project changed defaults, add a check that covers the change. Gate: all checks pass. See `eeg-validation-qc`.

**4. Preprocessing.** Run `eegpipe run` on a small pilot (3–5 recordings from each group/condition) with `--figures`. Review ICA figures, bad channels and epoch counts by eye before running everything. Then run the full set. Gate: QC table reviewed; flags understood. See `eeg-preprocessing`.

**5. Features.** Spectral features, IAF and individual bands, connectivity, and (if wanted) spatial variants. Gate: specparam R² distribution, IAF missingness and reasons, connectivity finiteness checked. See `eeg-spectral-features` and `eeg-connectivity-spatial`.

**6. Validation of results.** Reproduce stored values from saved intermediates, review flagged recordings visually, check line-noise removal and edge cases. Fix defects as new versions with regression tests. See `eeg-validation-qc`.

**7. Hand-over package.** One master table (one row per participant × condition), a data dictionary (every column: definition, unit, source), label sets with definitions and counts, a missing-data report, the QC table, a correction log, the manifest, and a methods-and-results report with example figures from single recordings. No p-values.

## Reporting

Write methods so someone else could rerun them: software versions, every parameter, the order of steps, the removal rule for ICA components, the QC rule, and what was labelled. Report counts at each stage (recordings in, passing QC, with features), by group. Example figures (an ICA decomposition, topographies, a connectivity matrix) illustrate steps; say they are examples, not summaries.

## References

- `references/lessons-learned.md`: the problems found when auditing an earlier pipeline, and how the framework prevents each one. Read before designing a new project.
- `references/outputs.md`: the output folder layout and table columns.
