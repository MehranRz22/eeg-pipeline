# Preprocessing parameters (defaults = validated v3.1 pipeline)

| Config key | Default | Reason |
|---|---|---|
| edges.edge_s | 2.0 s | filter transients and cap settling at both ends |
| filters.notch_hz | [50, 100] | mains and first harmonic; [60, 120] in the Americas |
| filters.l_freq | 1.0 Hz | stable ICA; removes drifts; zero-phase FIR (firwin, Hamming) |
| filters.h_freq | 40.0 Hz | features are computed in 1–40 Hz; applied after bad-channel detection, which needs > 45 Hz |
| bad_channels.n_neighbours | 4 | nearest neighbours by 3-D position |
| bad_channels.flat_uV | 0.5 µV | robust amplitude (1.4826 × MAD) before average reference |
| bad_channels.z_amp | 3.5 | |robust z| of log robust amplitude |
| bad_channels.min_neighbour_corr / z_corr | 0.4 / 3.0 | both must hold (absolute and relative) |
| bad_channels.z_hf | 5.0 | robust z of RMS > 45 Hz / RMS < 40 Hz |
| bad_channels.max_bad_fraction | 0.15 | above → fails primary QC |
| ica.n_components | 30 | fixed for every recording, capped at rank − 1 |
| ica.method / fit_params | picard / ortho False, extended True | extended Infomax objective, fast convergence |
| ica.random_state | 97 | reproducible decomposition |
| ica.max_iter | 1000 | not converged → flag, fails primary QC |
| ica.fit_reject_uV / fit_tstep_s | 500 µV / 2 s | gross artifacts left out of the fit only |
| iclabel.exclude_labels | eye blink, heart beat, muscle artifact, channel noise, line noise | "brain" and "other" never removed |
| iclabel.exclude_prob | 0.80 | removal threshold |
| iclabel.review_prob / review_min_pvaf_pct | 0.50 / 5 % | uncertain and large → review flag, kept |
| iclabel.max_excluded_var_pct | 50 % | flag a very large removal |
| iclabel.eog_corr_flag | 0.7 | flag a kept component that tracks EOG |
| epochs.duration_s / overlap_s | 4 s / 0 | 0.25 Hz resolution for connectivity; independent epochs |
| epochs.reject_ptp_uV / flat_ptp_uV | 150 / 0.3 µV | gross artifacts and dead segments |
| epochs.min_clean_epochs | 20 | 80 s of clean data minimum |
| qc.min_median_neighbour_corr | 0.6 | flag a globally noisy recording |

Software of the validated run: MNE-Python 1.13.2, mne-icalabel 0.10.0, python-picard 0.8, fooof 1.1, mne-connectivity 0.9.

The package was checked against the original pipeline on real recordings: identical bad-channel lists, ICLabel probabilities to 3e-8, identical removed components and epoch counts, identical wPLI² matrices to 3e-16.
