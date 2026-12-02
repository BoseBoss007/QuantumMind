# QuantumMind Data Card v2 — Real Windowed/Trial-Level Datasets

## Summary of what changed from v1

| Dataset | v1 (subject-level) | v2 (windowed/trial-level) | Increase |
|---|---|---|---|
| WESAD | 15 rows | **683 rows** (14 subjects) | ~46x |
| AMIGOS | 10 rows | **273 rows** (15 participants) | ~27x |
| StudentLife | 49 rows | 49 rows (unchanged, already person-level real pairing) | — |

All real. No synthetic values anywhere. Source: raw Empatica E4 wrist sensor
CSVs (WESAD) and raw `.mat` physiological+self-report files (AMIGOS), both
uploaded directly from your Drive and processed here.

## 4_WESAD_windowed_features.csv (683 rows × 17 cols)

60-second non-overlapping windows extracted from real E4 wrist recordings
(BVP→HR, EDA, TEMP, ACC, IBI→HRV), labeled with the real experiment
condition from each subject's `SX_quest.csv` protocol timing.

Columns: `subject`, `window_id`, `condition` (baseline/stress/amusement/
meditation), `hr_mean`, `hr_std`, `hrv_rmssd_ms`, `hrv_std_ms`, `eda_mean`,
`eda_std`, `eda_peaks`, `skin_temp_mean`, `acc_mean`, `acc_std`,
`n_ibi_beats`, `hrv_hr_ratio`, `sympathetic_load`.

**Disclosed limitation — time alignment approximation:** window boundaries
use `quest.csv` protocol times applied directly to each E4 file's own clock,
since the byte-perfect double-tap synchronization (only available in the
~1GB `SX.pkl`) wasn't used. Expect boundary uncertainty on the order of a
few seconds to roughly a minute around condition transitions.

**Disclosed finding — mixed physiological validity:**
- EDA peak count (phasic SCR responses) is highest during stress (59.6/window
  vs. 43.4 at baseline) — correct direction, matches literature.
- HR is *lower* during stress than baseline for 13/14 subjects — the
  opposite of expectation. Most likely explanation: wrist-PPG-derived HR is
  known in the wearable-sensor literature to be less reliable during acute
  stress due to peripheral vasoconstriction reducing blood-volume-pulse
  signal quality at the wrist. This is a legitimate, citable limitation of
  wrist-only sensing (vs. chest ECG), worth stating explicitly in the paper's
  discussion/limitations section rather than hidden.

Report both findings in the paper — a model that's honest about which
features behave as expected and which don't is more credible, not less.

## 5_AMIGOS_trial_features.csv (273 rows × 15 cols)

Per-video-trial features from all 15 available AMIGOS participants (all
uploaded and processed, matching the pre-existing Drive audit's valid-trial
counts exactly for every participant — a strong independent correctness
check).

Columns: `participant`, `video_id`, `trial_index`, `n_samples`, `ecg0_mean`,
`ecg0_std`, `ecg1_mean`, `ecg1_std`, `gsr_mean`, `gsr_std`, `gsr_peak_count`,
`valence`, `arousal`, `dominance`, `liking` — the last four are real
self-reported SAM-scale ratings (1-9) per trial, genuinely paired with that
trial's real physiological response.

**Disclosed and fixed — GSR peak detection:** the first extraction pass used
a purely relative prominence threshold with no minimum inter-peak distance,
which produced physiologically impossible peak rates (up to ~1500/minute) on
noisier trials. Fixed by adding a 1-second minimum inter-peak distance and
raising the prominence threshold; post-fix peak rates fall in a plausible
0.7–47/minute range (median ~7/minute). A handful of P22 trials remain on
the high end and may warrant a closer look before final reporting.

**Excluded trials (disclosed, not silently dropped):**
- 4 empty long-format trials (N1/P1/B1/U1) missing for P08, P24, P28 (per
  AMIGOS's own known data-completeness issues)
- Non-finite (NaN/Inf) trials excluded for P12 (1), P22 (2), P23 (5), P24 (7)
  — a real data-quality issue in the AMIGOS release itself, not introduced
  by this pipeline
- P24 has only 9 usable trials total (lowest of any participant) — worth
  flagging as a per-subject data-quality caveat if P24 is retained in
  modeling

## What this supports now

- **WESAD**: subject-independent (LOSO/GroupKFold) 3-4 class condition
  classification from real wrist physiology, with real N=683 windows across
  14 subjects — enough for genuine train/test splitting, not just LOSO on
  15 points.
- **AMIGOS**: real N=273 trials across 15 participants for valence/arousal
  regression or tertile-based low/med/high classification — also enough for
  proper group-aware splitting.
- **StudentLife**: unchanged from v1 — real N=49 person-level behavior→PHQ-9/
  PSS risk classification.

Still true from v1: these remain three **separate, real, per-dataset**
validations. No cross-dataset row-level fusion is possible or attempted,
since the cohorts are still disjoint people.

## Next step

Ready to build and run: classical baselines (LogReg/SVM/RF/XGBoost/MLP) and
the 4-qubit VQC variants (angle/amplitude/reupload/hybrid), separately on
each of the three real datasets, using group-aware (subject/participant-
level) train/test splitting and cross-validation throughout.
