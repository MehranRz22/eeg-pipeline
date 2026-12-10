---
name: eeg-connectivity-spatial
description: Computes EEG functional connectivity with the debiased squared weighted phase-lag index (wPLI², multitaper) and compares spatial representations of the same data — average reference, surface Laplacian (CSD), linked reference — with scalp topographies and connectivity figures. Use when the user asks for EEG connectivity, phase-lag or wPLI, coherence alternatives robust to volume conduction, CSD or surface Laplacian, reference choice, or topographic maps.
---

# Connectivity and spatial representations

Implemented in `eegpipe.connectivity`, `eegpipe.spatial` and `eegpipe.figures`.

## wPLI² (debiased, Vinck et al. 2011)

- Multitaper cross-spectra per epoch (2 Hz bandwidth, low-bias DPSS tapers, non-adaptive), imaginary part only, so zero-lag coupling from volume conduction contributes nothing.
- Computed for all channel pairs from **1 Hz** to 35 Hz (from 1 Hz so IAF-anchored theta is never cut), then averaged over the bins of each half-open band (fixed alpha [8, 13), beta [13, 30); individual bands when IAF exists).
- Summaries: global mean over all pairs, mean within each ROI. Matrices saved per band.
- The debiased estimator can be slightly negative for pairs with no consistent lag: keep the sign; do not clip.
- It depends on the number of epochs: check that results hold with an equal number of epochs per recording (e.g. the mean of 200 random draws of 20 epochs), and require a minimum number of clean epochs.
- The package implementation equals `mne_connectivity.spectral_connectivity_epochs(method='wpli2_debiased', mode='multitaper')` (checked to 1e-10 in the tests) and is faster.

## Spatial representations

`spatial.represent(epochs, rep, cfg)` for `avg_ref` (pipeline output), `csd` (spherical-spline surface Laplacian, λ = 1e−5, stiffness 4, 50 Legendre terms) and `linked` (mean of e.g. TP9/TP10). Recompute every feature under each representation on the same channel set (exclude the linked-reference sites and the recording reference from all of them) and report how much features move.

- CSD sharpens maps and exaggerates values at the montage edge; it needs electrode positions. With template positions (not digitised), treat CSD as a robustness check, not the main result, and compare template vs standard positions (`montage_from_tsv`).
- A linked reference is distorted if a reference site was interpolated: label those recordings.
- Absolute power is not comparable across representations (different units); compare relative measures.

## Figures (examples from single recordings)

- `figures.plot_topographies(spatial.channel_maps(...), info, band, ...)`: one band under each representation on one colour scale.
- `figures.plot_connectivity(M, info, ...)`: matrix with a diverging scale centred on 0, and a head map of each channel's mean wPLI² with the strongest 2 % of pairs.
Describe what the figure shows (where strongest pairs are) without interpreting single-recording patterns as findings. Strong pairs involving frontopolar sites (Fp1/Fp2) deserve a check for residual ocular activity.

## Checks

`validation.check_wpli_known_lag` (90° lagged pair ≈ 1, independent noise ≈ 0, agreement with MNE-Connectivity) and `check_csd_reference_independence` (CSD identical under different references). Also: no non-finite values, no zero denominators in real data, and reproduction of stored matrices before computing new variants.
