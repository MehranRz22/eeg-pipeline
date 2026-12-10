---
name: eeg-spectral-features
description: Computes spectral EEG features from clean epochs with fixed validity rules — Welch power spectra, absolute and relative band power, theta/alpha ratio, specparam (FOOOF) aperiodic exponent and periodic peaks, individual alpha frequency (IAF) with split-half reliability, and IAF-anchored bands. Use when the user asks for band power, relative power, alpha peak or IAF, FOOOF or specparam, 1/f exponent, theta/alpha ratio, EEG slowing, or individual frequency bands.
---

# Spectral features

Implemented in `eegpipe.spectral`; `spectral_features(epochs, cfg)` returns ROI features, the posterior specparam fit, IAF and individual-band features, a per-channel table, and the mean spectrum.

## Power spectrum and bands

- Welch per epoch: 2-s Hann windows, 50 % overlap, 0.5 Hz bins, 0.5–45 Hz, in µV²/Hz; the recording spectrum is the mean over clean epochs.
- Bands are **half-open** `[lo, hi)`: theta [4, 8), alpha [8, 13), beta [13, 30). Band power = sum of bins × bin width, so no bin is counted twice.
- Relative power = band power / power in [1, 40) Hz, in %. Theta/alpha ratio from absolute powers.
- ROI features average the spectra of the ROI channels first, then compute bands (central ROI-8: F3 F4 C3 C4 CP1 CP2 P3 P4; posterior: O1 Oz O2 PO3 POz PO4 Pz P3 P4). Per-channel features are also stored for topographies.
- Alpha centre of gravity (CoG): posterior spectrum, 7–13 Hz.

## specparam (FOOOF)

Fit range 2–35 Hz, fixed (no knee) mode; peak width 1–8 Hz, at most 6 peaks, min peak height 0.1, peak threshold 2. Choose the range before looking at group results, on fit quality alone.

Validity rules (never force a peak):
- a band peak (theta [3, 7), alpha [7, 14], beta [14, 30)) is valid only if model R² ≥ 0.90 **and** peak power ≥ 0.15 above the aperiodic fit;
- an invalid peak is NaN with its reason; unvalidated values stay in `*_unvalidated` columns;
- fits with R² < 0.90 are flagged for review; their aperiodic parameters are kept but labelled;
- do not report an "aperiodic-adjusted alpha centroid" when there is no valid alpha peak: it is a 1/f centroid, not an alpha frequency.

The weak-peak problem: at real noise levels a true peak of power 0.10 passes 0.15 in a sizeable share of fits. Keep the threshold; provide the borderline list rather than re-tuning.

## Individual alpha frequency

Three estimates on the posterior spectrum: highest local maximum in 7–13 Hz (parabolic refinement), CoG 7–13 Hz, and the specparam alpha centre frequency. Reliability rule, fixed in advance: an estimate is reliable if it exists on the whole recording (CoG and specparam also need a valid alpha peak) **and** the two chronological halves both give it and agree within 1 Hz. Primary IAF = specparam CF if reliable, else missing. Never impute. Record the reason for every missing value (no alpha peak, bimodal alpha, half-split disagreement, vigilance change, artefact, slow dominant rhythm at the 7 Hz edge).

Individual bands (half-open, from IAF): ind_theta [IAF−6, IAF−2), lower_alpha [IAF−2, IAF), upper_alpha [IAF, IAF+2), ind_alpha [IAF−2, IAF+2). When IAF < 8 Hz the theta band reaches 1–2 Hz, close to the 1 Hz high-pass: such bands are labelled `*_near_highpass`; report the fixed 4–8 Hz theta in parallel and do not redefine bands post hoc.

## Checks before using the features

- distribution of specparam R² and the list of fits < 0.90, reviewed by eye (EMG, model misfit, non-neural peaks, low SNR);
- number and reasons of missing IAF;
- relative power sums are plausible (theta + alpha + beta < 100 %);
- for walking or movement data, read relative power together with the muscle index: EMG inflates the 1–40 Hz denominator.

Known-answer checks: `validation.check_psd_sinusoids`, `check_white_noise_level`, `check_specparam_recovery` (see `eeg-validation-qc`).
