# QuantumMind — Cross-Dataset Benchmark of Classical vs. Hardware-Efficient Quantum ML for Mental-Wellness Indicators

A reproducible benchmark that trains the **same model family** — five classical baselines and a **4-qubit variational quantum circuit (VQC)**
under four encoding strategies — on **four independent, entirely real datasets**. No synthetic data is used anywhere.

> **Why four separate benchmarks instead of one fused dataset?** Provenance checks showed WESAD, AMIGOS, StudentLife and the GAD-7 survey
> are *disjoint cohorts* — no person appears in more than one. Fusing them row-by-row would pair unrelated people, i.e. fabricate data. See
> [`docs/DATA_CARD.md`](docs/DATA_CARD.md) and paper §V.

## Headline results (best model per family, macro-F1, held-out test)

| Dataset | Real N | Predicts | Best classical | Best quantum |
|---|---|---|---|---|
| GAD-7 survey | 24,292 respondents | risk tier from response *latency* | **XGBoost 0.410** | QM-Reupload 0.381 |
| WESAD | 683 windows / 14 subjects | stress / baseline / amusement / meditation | **Logistic Reg. 0.511** | QM-Hybrid 0.360 |
| AMIGOS | 273 trials / 15 participants | arousal tercile from ECG+GSR | Logistic Reg. 0.281 | **QM-Hybrid 0.287** |
| StudentLife | 46 students | PHQ-9 risk tier from phone behaviour | MLP 0.457 | **QM-Amplitude 0.511** |

Classical wins on the two larger sets; quantum wins on the two smallest. This is a statement about *low-capacity models under data scarcity*,
**not** a claim of quantum advantage (all quantum results are noiseless simulation; StudentLife's test set has only 8 rows).
See the paper (`paper/paper.pdf`) for full tables, confusion matrices, training curves and limitations.

> ⚠️ **Pre-submission status.** Two GAD-7 quantum numbers are still being verified by the authors and are listed here exactly as in the manuscript, unchanged:
> the QM-Reupload macro-F1 (0.381; the manuscript's own validation-selected value is 0.363) and the GAD-7 quantum R²/RMSE in the results table.
> Details and evidence: [`docs/PRE_SUBMISSION_AUDIT.md`](docs/PRE_SUBMISSION_AUDIT.md). No result files were modified in the latest manuscript update.

## What changed in the latest manuscript update (PR #1)
The paper now emphasises the quantum encoding and the VQC, with the equations and circuit diagrams that were implemented. **Section / table numbers shifted**: two new sections and four new tables were inserted before the old Section IV.

| New in `paper/paper.tex` | Where | Content |
|---|---|---|
| End-to-end system architecture | §III, Fig. 1 | five-stage pipeline: sources → splits → leakage-safe preprocessing → classical branch / quantum branch → evaluation |
| Features → rotation angles | §IV-B, Eq. 5 | standardise → PCA(4) → min-max to [0, π] with training-only statistics |
| Four encoders with equations | §IV-C, Eqs. 6–11, Figs. 3–6 | angle, amplitude (closed-form Möttönen), re-upload, hybrid |
| Variational layer | §IV-D, Eq. 12, Fig. 7 | `Rot` on each qubit + directed CNOT ring, 36 trainable parameters |
| Read-out, loss, gradients | §IV-E/F, Eqs. 13–15 | ⟨Z_i⟩ → linear head → class-balanced cross-entropy; parameter-shift + chain rule |
| Resources, worked example, config | §IV-G/H, Tables I–IV | gate counts and depth, illustrative forward pass (not dataset data), training settings |
| Code availability | §VII-F | reproducibility caveats (see below) |

![end-to-end architecture](paper/figs/fig_arch_end_to_end.png)

Corrections made from the repo data (details in the audit): AMIGOS excluded trials 21 → **15** (273 total unchanged), AMIGOS participant list, WESAD subject S5, StudentLife is Android-only, quantum training-subsample sizes (150 / 80 / 60 / 30), and the circuit is **not** `qml.StronglyEntanglingLayers` (fixed CNOT range 1 in all layers).
Section numbering used elsewhere in this README follows the revised paper: Provenance = §V, Methodology = §VII, Results = §VIII, Diagnostics = §IX; old Table VI (MI ablation) is now **Table X**.

## System architecture

```mermaid
flowchart TD

    subgraph SRC["Raw Sources - Not Redistributed"]
        W["WESAD: E4 wrist CSVs and protocol timing"]
        A["AMIGOS: Preprocessed MAT files, 20 trials/person"]
        S["StudentLife: Phone sensing and PHQ-9/PSS"]
        G["GAD-7: Survey items and response times"]
    end

    W --> FW["extract_wesad.py: 60-second windows - HR, HRV, EDA, TEMP, ACC"]
    A --> FA["extract_amigos.py: Per-trial ECG/GSR and SAM ratings"]
    S --> FS["Behaviour summaries and PHQ-9 labels"]
    G --> FG["Latency features only - Answers excluded to avoid circularity"]

    FW --> DP[("data/processed/*.csv - Real rows only")]
    FA --> DP
    FS --> DP
    FG --> DP

    DP --> SP["data_splits.py: Subject-based splitting for WESAD/AMIGOS; stratified splitting for GAD-7/StudentLife"]

    SP --> PRE["mi_pca_reduce.py: Standardisation and PCA(4); fit on TRAIN only; angles in 0 to pi"]
    SP --> CL["train_classical.py: LogReg, SVM, RF, XGB, MLP; tune on VAL, refit train+val, test once"]

    PRE --> Q["vqc.py: 4-qubit Variational Quantum Circuit"]

    subgraph VQC["Quantum Circuit: 4 Qubits, 3 Layers, 36 Parameters"]
        E["Encoding: Angle, Amplitude, Re-upload, Hybrid"]
        L["3 Rot Layers with CNOT-Ring Entanglement"]
        M["Pauli-Z Measurements on 4 Qubits"]
        H["Linear Head: Class Probabilities or Regression Score"]

        E --> L
        L --> M
        M --> H
    end

    Q --> E

    CL --> R[("Results: Tables, Predictions and Training Histories")]
    H --> R

    R --> V["Visualisation and Research Paper: Figures and Performance Comparisons"]
```

![encoding pipeline](docs/Four-Qubit_Quantum_Feature_Flowchart.png)

### Quantum model details
| Item | Value |
|---|---|
| Qubits / layers | 4 / 3 (`Rot` on every wire + directed CNOT ring q0→q1→q2→q3→q0, range 1 in all layers; *not* `qml.StronglyEntanglingLayers`) → 36 quantum parameters; classical head `4·K + K` (paper §IV-D, Eq. 12) |
| Encodings | **angle** (RY per qubit) · **amplitude** (4 features → 2-qubit amplitudes) · **re-upload** (angle block before every layer) · **hybrid** (amplitude on qubits 0-1, angle on 2-3; only two values are zero-padded into the 2-qubit embedding, so that block carries one degree of freedom, see paper §IV-C) |
| Gradients / optimiser | exact parameter-shift rule, Adam (lr 0.04 clf / 0.05 reg) |
| Loss | class-balanced cross-entropy (clf) · MSE on scaled target (reg) |
| Model selection | best **validation** score checkpoint — never test |
| Simulator | PennyLane `default.qubit` (noiseless) |

### Quantum circuits
All four encoders feed the same trainable block: **3 layers**, each a trainable `Rot` on every qubit followed by a directed CNOT ring (12 parameters per layer, **36 in total**). Measurement is ⟨Z⟩ on each qubit, followed by a linear classical head. Full derivations are in paper §IV.

**One variational layer** (identical for every encoder):

![one variational layer](paper/figs/fig_vqc_layer.png)

$$\mathrm{Rot}(\phi,\theta,\omega)=R_Z(\omega)R_Y(\theta)R_Z(\phi),\qquad W_l=C\cdot\bigotimes_{i=0}^{3}\mathrm{Rot}(\phi_{l,i},\theta_{l,i},\omega_{l,i})$$

**1. Angle encoding**: each scaled PCA value `α_i ∈ [0, π]` becomes an `R_Y(α_i)` rotation on its own qubit.

![angle encoding + VQC](paper/figs/fig_enc_angle.png)

**2. Amplitude encoding**: the four values are L2-normalised and loaded as the amplitudes of qubits q0, q1; q2 and q3 start in |0⟩.

![amplitude encoding + VQC](paper/figs/fig_enc_amplitude.png)

**3. Data re-uploading**: the same `R_Y(α_i)` block is re-applied before each of the three layers (still 36 trainable parameters).

![re-uploading encoding + VQC](paper/figs/fig_enc_reupload.png)

**4. Hybrid encoding**: the first two values are shifted (`x'_j = α_j − min(α_0, α_1) + 0.1`) and amplitude-embedded on q0, q1; the last two use `R_Y` on q2, q3. Only two values are zero-padded into the 2-qubit embedding, so that block carries one degree of freedom (paper §IV-C).

![hybrid encoding + VQC](paper/figs/fig_enc_hybrid.png)

| Encoder | R_Y | AmpEmb | Rot | CNOT | Gates | Depth | Trainable params |
|---|---|---|---|---|---|---|---|
| Angle | 4 | 0 | 12 | 12 | 28 | 16 | 36 |
| Amplitude | 0 | 1 | 12 | 12 | 25 | 16 | 36 |
| Re-upload | 12 | 0 | 12 | 12 | 36 | 18 | 36 |
| Hybrid | 2 | 1 | 12 | 12 | 27 | 16 | 36 |

Counts are logical gates from the implemented PennyLane circuits (an amplitude embedding counts as one block). Reproduce the checks with `python scripts/verify_circuit_math.py`; regenerate the figures with `python scripts/make_circuit_figures.py`.

### Leakage / overfitting safeguards
* WESAD & AMIGOS are split **by subject/participant**; scalers, MI ranking, PCA and AMIGOS tercile edges are fit on **train only**.
* GAD-7 item answers are **not** used as features (score = sum of answers → circular); only response latencies.
* Hyper-parameters chosen on validation; report both default and tuned metrics.
* Quantum training uses a **class-balanced subsample of real rows** (parameter-shift simulation is costly). A proportional subsample left only ~3 real "high" cases on GAD-7 and made 3 of 4 models never predict that class — fixed, and disclosed in the paper.
* An early MI-vs-blind-PCA comparison picked configs by *test* score (leakage); it was redone with validation-only selection (paper Table X): MI selection gave **no validated gain**, so blind PCA is the headline configuration (`--no_mi`).

## Repository layout
```
data/processed/      derived feature tables (real rows)         data/raw_info/  where to get raw data + licences
src/feature_engineering/  extract_wesad.py · extract_amigos.py · mi_pca_reduce.py
src/utils/           data_splits.py (leak-safe splits)
src/classical_models/ train_classical.py · train_classical_regression.py
src/quantum_models/  vqc.py  (classification + regression, 4 encodings)
results/             per-dataset result tables, confusion/epoch figures, Excel tables
paper/               paper.tex · paper.pdf · references.bib · figs/ (fig01-fig44 + fig_arch_end_to_end, fig_enc_*, fig_vqc_layer)
docs/                DATA_CARD.md · PRE_SUBMISSION_AUDIT.md · architecture image
scripts/             run_all.sh · push_to_github.sh · verify_circuit_math.py · make_circuit_figures.py
```

## Quick start
```bash
pip install -r requirements.txt
bash scripts/run_all.sh            # splits -> PCA -> classical -> 4 quantum encodings, all 4 datasets (quantum is slow on CPU)
# or one dataset:
export PYTHONPATH=.
python -m src.utils.data_splits --dataset studentlife --out_dir data/splits
python -m src.feature_engineering.mi_pca_reduce --prefix studentlife --splits_dir data/splits --target_file studentlife_yc_train.csv --no_mi
python -m src.classical_models.train_classical --dataset studentlife --classes low medium high --out_dir results/StudentLife
python -m src.quantum_models.vqc --task clf --dataset studentlife --strategy amplitude --classes low medium high --n_train 42 --epochs 10 --out_dir results/StudentLife
```

## Reproducibility notes (honest)
* The numbers in `results/` and the paper come from the original experiment session. `src/` is a **consolidated re-implementation** of that code.
  I re-ran: all five classical StudentLife baselines (match the paper except Random Forest tuned F1 0.111 vs 0.167 — an 8-row test set and a
  scikit-learn 1.8→1.9 difference), the StudentLife **QM-Amplitude** quantum run (reproduces val-F1 peak 0.739 and test F1 0.511 exactly), and all five
  AMIGOS classical regressors (match to ≤0.002). **The other quantum runs were not re-executed end-to-end**, so expect small run-to-run differences.
* Quantum runs use fixed seeds but a head-of-split cap on val/test rows (`--n_val 300 --n_test 500`); for GAD-7 the paper's quantum test set was a 500-row *stratified* subsample, so GAD-7 quantum numbers regenerated with this script will differ slightly.
* Circuit/figure tooling: `python scripts/verify_circuit_math.py` numerically checks every closed-form statement in the paper's circuit-design section against `src/quantum_models/vqc.py`; `python scripts/make_circuit_figures.py` regenerates the architecture and circuit figures in `paper/figs/`. See `docs/PRE_SUBMISSION_AUDIT.md` for open items.
* StudentLife (n_test = 8) and AMIGOS (n_test = 55) are single-split estimates with high variance.
* WESAD windows use approximate protocol/clock alignment (no hardware sync) — see paper §V-B.

## Citation & references
See `paper/references.bib`. Reference entries marked "not independently verified" in that file should be checked before submission.
Dataset papers: Schmidt et al. (WESAD, ICMI 2018) · Miranda-Correa et al. (AMIGOS, IEEE TAC 2021) · Wang et al. (StudentLife, UbiComp 2014).

## Licence
Code: MIT (`LICENSE`). Data: governed by the original dataset terms (`data/raw_info/README.md`).
