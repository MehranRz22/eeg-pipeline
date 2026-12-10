# Lessons learned (pipeline audit)

These rules come from auditing an earlier EEG pipeline. Each item: what can go wrong, why it matters, and what the framework does instead.

| # | Problem | Consequence | Rule now |
|---|---------|-------------|----------|
| 1 | ICA size set by an explained-variance rule | Recordings with large artifacts get very few components; neural alpha merges with ocular components and is removed with them | Fixed number of components (30) for every recording; never a variance rule |
| 2 | Bad channels not detected | Recordings can end with no clean epochs; noise enters the average reference | Four robust criteria; reported per channel with metrics |
| 3 | Dead channels (constant value) not caught as flat | After average referencing a constant channel carries the negative mean of the others and no longer looks flat | Flatness tested before re-referencing; regression tests with dead, exact-zero, flat and DC channels |
| 4 | A NaN in one channel (0/0 ratio) disables a criterion for all channels | Silent loss of a criterion | NaN-aware robust z-scores |
| 5 | Recordings dropped after a processing error rather than for poor data | Selection not explained by data quality | Errors recorded per recording with traceback; QC rules decide, not crashes |
| 6 | Incomplete download; code and ICA settings not saved | Not reproducible; incomplete sample | File inventory before processing; config + code hashes + manifest |
| 7 | Recordings with very few epochs kept in the analysis set | Estimates of unequal precision; connectivity biased by epoch count | Minimum clean epochs (20); equal-epoch check for wPLI² |
| 8 | Boundary bins counted in two bands | Bands not disjoint | Half-open bands [lo, hi) everywhere |
| 9 | Connectivity computed from 2 Hz | Individual theta (IAF − 6 Hz) truncated when IAF < 8 Hz | Cross-spectra from 1 Hz |
| 10 | An alpha "centroid" reported without an alpha peak | A 1/f centroid presented as an alpha frequency | No value without a valid periodic component; reason recorded |
| 11 | Acquisition format or recording period can coincide with group | Group differences may reflect the recording set-up | Format stored per recording; reported as a limitation; processing cannot remove it |
| 12 | Template electrode positions treated as measured | CSD is sensitive to positions | CSD treated as a check; template vs standard positions compared |
| 13 | Walking EEG dominated by neck/scalp EMG and cable movement | Relative power during walking carries artifact in its denominator | Muscle index and low-frequency index stored; a dated repair variant; walking limitations stated |

General rules that came out of the audit: version every correction instead of editing frozen code; write regression tests before using a corrected function on real data; reproduce stored values before computing new ones; list every changed value when results are corrected.
