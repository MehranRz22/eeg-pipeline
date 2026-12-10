# Output layout of `eegpipe run`

```
<out>/
  config.yaml            exact parameters (hash in every record: config_sha256)
  records.jsonl          one JSON record per recording, appended as the run goes
  qc_table.csv           records as a table
  features.csv           one row per recording
  ica/<id>-ica.fif               fitted ICA (reload with mne.preprocessing.read_ica)
  ica/<id>_components.csv        component, iclabel, prob, pvaf_removed_pct, max_abs_eog_corr, excluded, review
  ica/<id>_badchan_metrics.csv   robust amplitude (pre/post reference), z_amp, neighbour_corr, z_hf per channel
  epochs/<id>-epo.fif            clean epochs
  spectra/<id>_psd_uV2perHz.csv  mean Welch spectrum per channel
  channels/<id>_channel_features.csv  band power, theta/alpha ratio, aperiodic exponent, specparam R² per channel
  connectivity/<id>_<band>_wpli2.csv  wPLI² matrices (fixed and individual bands)
  figures/<id>_ica.png           ICA review figure (with --figures)
  manifest.json          SHA-256 and size of every file, versions, code hashes
```

## QC record (main fields)

status (OK, REVIEW, ERROR), flags, primary_qc, error, sfreq, duration_s, n_bad_channels, bad_channels, bad_criteria (JSON),
median_neighbour_corr, roi_channels_interpolated, n_ica_components, ica_converged, ica_excluded, ica_excluded_labels,
ica_excluded_var_pct, ica_review_components, n_brain_ics_p80, eog_correlated_ics_kept, n_after_annotations,
n_amplitude_rejected, n_clean_epochs, clean_duration_s, top_rejecting_channels, runtime_s, config_sha256.

## Flags

| Flag | Meaning |
|------|---------|
| EXCESS_BAD_CHANNELS | more than max_bad_fraction of candidate channels bad (fails primary QC) |
| LOW_GLOBAL_NEIGHBOUR_CORR | median neighbour correlation < 0.6 (whole recording noisy) |
| ROI_CHANNEL_INTERPOLATED | a channel of a feature ROI was interpolated |
| ICA_NOT_CONVERGED | Picard hit max_iter (fails primary QC) |
| ICA_UNCERTAIN_COMPONENTS | artifact-class component with probability 0.50–0.80 and ≥ 5 % variance (kept, review) |
| ICA_LARGE_REMOVAL | removed components explain > 50 % of variance |
| EOG_CORRELATED_IC_KEPT | a kept component correlates with an EOG channel above 0.7 |
| LOW_EPOCHS | fewer than min_clean_epochs (fails primary QC) |
| SPECPARAM_REVIEW | posterior specparam R² < 0.90 |
| IAF_MISSING | no reliable primary IAF |
| CONN_NONFINITE | non-finite connectivity values |

Primary QC = at least 20 clean epochs, bad channels within limit, ICA converged.
