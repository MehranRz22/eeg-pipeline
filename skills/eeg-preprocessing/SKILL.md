---
name: eeg-preprocessing
description: Cleans EEG with line-noise and high-pass filtering, robust bad-channel detection, average reference, ICA with ICLabel classification, interpolation and epoch rejection, and decides what to remove with fixed, documented rules. Use when the user asks to preprocess or clean EEG, remove eye-blink or muscle artifacts, run or tune ICA, review ICA components, choose filter settings, detect bad channels or reject epochs.
---

# EEG preprocessing

Implemented in `eegpipe.preprocessing` (package in `<base>/../../python`; install as described in `eeg-workflow`). Defaults are in `eegpipe.config.DEFAULT_CONFIG`; the full parameter table with reasons is in `references/parameters.md`.

## Order of steps

Keep this order; each step depends on the previous one.

1. **Load and type channels** (`io.load_raw`). Mark EOG channels as `eog`; rename the recording reference (e.g. EGI `VREF` → `Cz`) and keep it as an EEG channel at zero; set the montage. Record sampling rate, duration, markers, and whether the reference channel is zero.
2. **Edges.** Annotate the first and last 2 s as `BAD_edge`.
3. **Notch and high-pass.** Notch at the line frequency and its first harmonic (50/100 Hz or 60/120 Hz); 1 Hz zero-phase FIR high-pass. 1 Hz is needed for a stable ICA; do not lower it for ICA input.
4. **Bad channels** on the high-passed data, edges cropped, recording reference, reference channel left out (`detect_bad_channels`):
   - flat: robust amplitude < 0.5 µV measured **before** average referencing (dead channels stop looking flat after it);
   - deviation: |robust z| of log robust amplitude > 3.5;
   - low neighbour correlation: median (over 2-s windows) of the best correlation with the 4 nearest neighbours < 0.4 and robust z < −3;
   - high-frequency noise: robust z of RMS(>45 Hz)/RMS(<40 Hz) > 5.
   More than 15 % bad → fails primary QC (labelled, still processed).
5. **Low-pass 40 Hz, average reference** over good channels including the reference channel.
6. **ICA** (`fit_ica`): Picard, extended Infomax objective, `random_state=97`, **always 30 components** (capped at rank − 1), fitted on 2-s segments, segments > 500 µV and `BAD_*` annotations left out, bad channels excluded.
7. **Classify and decide** (`component_table`, `select_components`): ICLabel gives one of seven classes and its probability. Remove a component only if its class is eye, heart, muscle, line noise or channel noise **and** probability ≥ 0.80. Brain and "other" are always kept. Artifact class with probability 0.50–0.80 and ≥ 5 % variance → flagged for review, kept. Store per component: class, probability, variance removed (pvaf), max |r| with EOG, removed, review.
8. **Clean**: apply ICA (signal outside the 30 ICA dimensions is kept), interpolate bad channels (spherical splines), re-reference to average.
9. **Epochs**: non-overlapping 4-s epochs from the edge onward; reject peak-to-peak > 150 µV or < 0.3 µV; at least 20 clean epochs to pass.

`preprocess(raw, cfg)` runs steps 2–9 and returns epochs, ICA, the component table, bad-channel metrics, a QC record and flags.

## Reviewing a recording

Use `figures.plot_ica_components` (or `eegpipe run --figures`) for: all component maps with class and probability, the removed component with the highest EOG correlation, the brain component with the largest alpha share, their time courses beside the EOG channel, and their spectra. Check:

- each removed eye component: frontal map, slow deflections synchronous with EOG, power concentrated below 4 Hz;
- brain components: dipolar maps, a spectral peak (alpha/beta), no step-like time course;
- kept components with EOG |r| > 0.7 (flag `EOG_CORRELATED_IC_KEPT`) and review components: look, then record a decision; do not change the rule for one recording;
- a small alpha bump in a removed eye component is expected; a large one means the decomposition mixes alpha with ocular activity (the classic symptom of too few components).

To override the automatic decision for a recording, pass a documented list (never silently): record who decided, why, and keep the automatic decision in the table beside it.

## Conditions and special cases

- **Eyes-closed rest**: alpha is large; the same rules apply.
- **Walking / movement**: expect more bad channels (often electrodes moved by the cable or by head motion), more muscle components and EMG above 20 Hz. Store the muscle index (share of 1–40 Hz power at 30–40 Hz) and the low-frequency index (share at 1–3 Hz). A repair pass that interpolates channels rejected in > 50 % of epochs is allowed only as a dated, pre-declared amendment.
- **Different sampling rates**: keep filters in Hz; the HF criterion needs a sampling rate above 100 Hz.
- **Few channels (< 32)**: ICLabel is less reliable and 30 components may exceed the rank; the cap handles the rank, but report the limitation.
- **60 Hz countries**: notch [60, 120].

## Pitfalls

Never choose the number of ICA components by explained variance; never run ICA on data without a ≥ 1 Hz high-pass; never test flatness after average referencing; never interpolate before ICA (it lowers the rank); never delete a recording because it failed QC; never tune thresholds on results. See `../eeg-workflow/references/lessons-learned.md`.

## References

- `references/parameters.md`: every parameter, default and reason.
