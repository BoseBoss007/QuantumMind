# QuantumMind — Cross-Dataset Benchmark of Classical vs. Hardware-Efficient Quantum ML for Mental-Wellness Indicators

A reproducible benchmark that trains the **same model family** — five classical baselines and a **4-qubit variational quantum circuit (VQC)**
under four encoding strategies — on **four independent, entirely real datasets**. No synthetic data is used anywhere.

> **Why four separate benchmarks instead of one fused dataset?** Provenance checks showed WESAD, AMIGOS, StudentLife and the GAD-7 survey
> are *disjoint cohorts* — no person appears in more than one. Fusing them row-by-row would pair unrelated people, i.e. fabricate data. See
> [`docs/DATA_CARD.md`](docs/DATA_CARD.md) and paper §IV.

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

## System architecture

```mermaid
flowchart TD
  subgraph SRC[Raw sources - not redistributed]
    W[WESAD: E4 wrist CSVs + protocol timing]
    A[AMIGOS: preprocessed .mat, 20 trials/person]
    S[StudentLife: phone sensing + PHQ-9/PSS]
    G[GAD-7 survey: items + response times]
  end
  W --> FW[extract_wesad.py<br/>60 s windows: HR/HRV/EDA/TEMP/ACC]
  A --> FA[extract_amigos.py<br/>per-trial ECG/GSR + SAM ratings]
  S --> FS[behaviour summaries + PHQ-9 label]
  G --> FG[latency features only<br/>answers excluded to avoid circularity]
  FW & FA & FS & FG --> DP[(data/processed/*.csv<br/>real rows only)]
  DP --> SP[data_splits.py<br/>WESAD/AMIGOS: split by SUBJECT<br/>GAD-7/StudentLife: stratified, 1 row = 1 person]
  SP --> PRE[mi_pca_reduce.py<br/>standardise -> PCA(4)<br/>fit on TRAIN only -> angles in 0..pi]
  SP --> CL[train_classical*.py<br/>LogReg / SVM / RF / XGB / MLP<br/>tune on VAL, refit train+val, test once]
  PRE --> Q[vqc.py - 4-qubit VQC]
  subgraph VQC[4 qubits / 3 layers / 36 quantum params]
    E[Encoding: angle | amplitude | re-upload | hybrid] --> L[3 x Rot + CNOT-ring layers] --> M[PauliZ x4] --> H[linear head -> class probs or score]
  end
  Q --> E
  CL & H --> R[(results/*  tables, predictions, epoch histories)]
  R --> V[visualise results -> paper/figs]
```

![encoding pipeline](docs/architecture_encoding_pipeline.png)

### Quantum model details
| Item | Value |
|---|---|
| Qubits / layers | 4 / 3 (Rot gates + CNOT ring) → 36 quantum parameters; classical head `4·K + K` |
| Encodings | **angle** (RY per qubit) · **amplitude** (4 features → 2-qubit amplitudes) · **re-upload** (angle block before every layer) · **hybrid** (amplitude on qubits 0-1, angle on 2-3) |
| Gradients / optimiser | exact parameter-shift rule, Adam (lr 0.04 clf / 0.05 reg) |
| Loss | class-balanced cross-entropy (clf) · MSE on scaled target (reg) |
| Model selection | best **validation** score checkpoint — never test |
| Simulator | PennyLane `default.qubit` (noiseless) |

### Leakage / overfitting safeguards
* WESAD & AMIGOS are split **by subject/participant**; scalers, MI ranking, PCA and AMIGOS tercile edges are fit on **train only**.
* GAD-7 item answers are **not** used as features (score = sum of answers → circular); only response latencies.
* Hyper-parameters chosen on validation; report both default and tuned metrics.
* Quantum training uses a **class-balanced subsample of real rows** (parameter-shift simulation is costly). A proportional subsample left only ~3 real "high" cases on GAD-7 and made 3 of 4 models never predict that class — fixed, and disclosed in the paper.
* An early MI-vs-blind-PCA comparison picked configs by *test* score (leakage); it was redone with validation-only selection (paper Table VI): MI selection gave **no validated gain**, so blind PCA is the headline configuration (`--no_mi`).

## Repository layout
```
data/processed/      derived feature tables (real rows)         data/raw_info/  where to get raw data + licences
src/feature_engineering/  extract_wesad.py · extract_amigos.py · mi_pca_reduce.py
src/utils/           data_splits.py (leak-safe splits)
src/classical_models/ train_classical.py · train_classical_regression.py
src/quantum_models/  vqc.py  (classification + regression, 4 encodings)
results/             per-dataset result tables, confusion/epoch figures, Excel tables
paper/               paper.tex · paper.pdf · references.bib · figs/ (fig01-fig44)
docs/                DATA_CARD.md · architecture image        scripts/  run_all.sh · push_to_github.sh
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
* StudentLife (n_test = 8) and AMIGOS (n_test = 55) are single-split estimates with high variance.
* WESAD windows use approximate protocol/clock alignment (no hardware sync) — see paper §IV-B.

## Citation & references
See `paper/references.bib`. Reference entries marked "not independently verified" in that file should be checked before submission.
Dataset papers: Schmidt et al. (WESAD, ICMI 2018) · Miranda-Correa et al. (AMIGOS, IEEE TAC 2021) · Wang et al. (StudentLife, UbiComp 2014).

## Licence
Code: MIT (`LICENSE`). Data: governed by the original dataset terms (`data/raw_info/README.md`).
