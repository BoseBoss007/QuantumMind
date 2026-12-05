# QuantumMind — pre-submission audit (IEEE Access)

All reported results (every number in Tables II–VI, the abstract and the figures) are **unchanged**. A line-by-line diff against the original `paper.tex` shows all 44 numeric table rows are identical. Edits are limited to (a) the requested additions, (b) descriptive/provenance text verified against the repo's processed data, (c) layout-only fixes.

## A. Items that need YOUR decision before submission (I did not change these — they are results/provenance only the authors can resolve)

| # | Issue | Evidence | Why it matters |
|---|-------|----------|----------------|
| 1 | **GAD-7 QM-Reupload headline macro-F1 (0.381) is the test-selected value.** Table VI says the validation-selected ("proper") value is **0.363** and 0.381 is what you get by picking on test. Section VIII-D says properly-selected results are used "throughout the paper". | Table VI row `GAD-7 Reupload: Proper 0.363 / test-selected 0.381`; Table II, abstract ("0.410 vs. 0.381"), Sec. VII-A, Figs. 20 & 44 and `GAD7_master_comparison_table_FINAL.csv` (0.3805) all use 0.381. | This is exactly the test-set-leakage pattern the paper says it corrected; a reviewer can spot it from Table II vs Table VI. If 0.363 is correct, the best GAD-7 quantum model is QM-Amplitude (0.379) and the abstract becomes "0.410 vs. 0.379"; the conclusion (classical wins on GAD-7) is unaffected. |
| 2 | **GAD-7 quantum R² / RMSE in Table II do not match the repo results CSV or the paper's own Figs. 21–22.** Text also says "QM-Amplitude attains the only positive quantum R² (0.008)". | Table II: Angle −0.156/3.326, Amplitude **+0.008**/3.081, Reupload −0.251/3.459, Hybrid −0.181/3.361. CSV and Figs. 21–22: Angle −0.134/3.294, Amplitude −0.133/3.293, Reupload −0.018/3.120, Hybrid −0.190/3.374 (all quantum R² negative). | Internal contradiction inside the manuscript (Table II vs Fig. 21). Classical rows and all other datasets match the CSVs exactly. Please confirm which run is authoritative and make table, text and figures agree. |
| 3 | **Table VI vs. text.** Text: blind PCA is the properly-selected config for "three of four" GAD-7 strategies; table shows 2 Original, 1 MI-guided, 1 MI-guided (tie). The mean MI effects (−0.018 GAD-7, −0.039 WESAD) cannot be recomputed from Table VI because MI-guided F1 values are not listed. README says blind PCA (`--no_mi`) is the headline configuration, yet Table VI lists GAD-7 Reupload/Hybrid as MI-guided. | Table VI; `scripts/run_all.sh`; README. | Either list the MI-guided F1s in Table VI or reword. |
| 4 | **Quantum training-subsample sizes.** Text said "45–150" (Sec. VI-D) and "120–150" (Table II caption). `scripts/run_all.sh` (comment: "budgets used in the paper") gives 150 / 80 / 60 / 30 (StudentLife has only 30 real training rows). | I changed the text to the repo-documented values. **Please confirm** these match the original session logs. | The sizes are not stored in any results file. |
| 5 | **WESAD subject S5.** Paper said "S12 was unavailable" and "excluding S1/S5/S12 per the dataset's own documented exclusions". The processed CSV has 14 subjects, S5 and S12 absent; the public release has no S1 or S12 (15 subjects), so S5 is the subject actually left out. | `4_WESAD_windowed_features.csv`, `data/raw_info/README.md`. | I corrected the wording; **the reason S5 was not used is not documented anywhere — add one sentence stating it.** |
| 6 | **References** were not independently verifiable offline (README already says some entries are "not independently verified"). | `references.bib` | Check every DOI/volume/page against the publisher before submitting. |
| 7 | Template: the manuscript uses `IEEEtran` (journal). IEEE Access has its own Overleaf template (`ieeeaccess.cls`); the content ports directly. Author names are still placeholders. | | |

## B. Errors I found and corrected (verified against the repo data/code)
1. **AMIGOS excluded trials: 21 → 15.** Processed CSV: P12 1, P22 2, P23 5, P24 7 = 15; 15×20 − 12 absent long trials − 15 = **273** (the 273 was right, 21 was not).
2. **AMIGOS participant list** "P01, P07, P08, P12–P40" → actual IDs P01, P07, P08, P12–P15, P22–P25, P28, P36, P37, P40 (15 participants).
3. **"StronglyEntanglingLayers"**: the implemented circuit is explicit `qml.Rot` + a fixed CNOT ring (range 1 in all three layers). PennyLane's template uses ranges 1, 2, 3 for 4 wires/3 layers (verified). Wording corrected in Sec. IV-D and VI-D.
4. **StudentLife "Android/iOS-era"** → Android.
5. **Related-work overstatements** softened: Havlíček et al. demonstrated feasibility of quantum-enhanced feature-space classifiers, not a kernel advantage; the claim that Cerezo et al. identify StronglyEntanglingLayers as "near-maximal expressibility per layer" was replaced by an accurate description of that review; Biamonte et al. "reviewed" (not "established") speed-ups; Pérez-Salinas et al. "showed" (not "proved").
6. Tables III and V had a clipped "Macro-F1 (tuned)" column in the original PDF (layout only, fixed).

## C. New content (all verified numerically on the real code, PennyLane 0.45.1)
* Section III: end-to-end architecture figure + stage-by-stage description.
* Section IV: gate definitions, preprocessing-to-angle equations, equations/circuits for all four encoders, closed-form Möttönen decomposition (matches PennyLane to 1e-16), layer operator, read-out head, loss, gradients, resource table, worked example (clearly labelled illustrative, not dataset data), training configuration.
* Disclosure (new, from the code): in the hybrid encoder only two values are zero-padded into a 2-qubit amplitude embedding, so q0 stays |0> and the block encodes a single degree of freedom (the signed difference of the first two components). Amplitude encoding keeps direction only.
* Section VI-F: code availability + the README's reproducibility caveats (other quantum runs not re-executed end-to-end; StudentLife RF re-run differs 0.111 vs 0.167).
* Figures were **redrawn** from the code (`make_circuit_figures.py`) because the supplied PNGs had overlapping elements (architecture: Stage-5 box over the ENCODE/VQC boxes and a struck-through footnote; circuits: wires through labels, re-upload CNOT boxes hidden). Your originals are untouched in `figs_user_supplied_originals/`.

## D. My own verification runs
* `scripts/verify_circuit_math.py`: 6/6 identities pass (angle state, amplitude state, closed-form Möttönen, hybrid reduction, parameter-shift vs finite differences, gate counts).
* Re-ran StudentLife QM-Amplitude from the repo splits: test acc 0.500, macro-F1 0.511, PCA 86.1 % — matches Table V.
* Regenerated all splits: sizes 17,004/3,644/3,644; 405/85/134; 178/40/55; 30/8/8 — match the paper.
* Not re-run: other quantum models (slow; README says not re-executed either).
