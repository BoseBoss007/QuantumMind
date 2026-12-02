#!/usr/bin/env bash
# Reproduce the benchmark end-to-end (classical baselines + all four quantum encodings, classification) per dataset.
# Quantum runs are the slow part (1-5 min each on CPU). Run from the repository root.
set -euo pipefail
export PYTHONPATH=.
mkdir -p data/splits
declare -A CLASSES=( [gad7]="low medium high" [wesad]="amusement baseline meditation stress" [amigos]="low medium high" [studentlife]="low medium high" )
# per-dataset quantum budgets used in the paper (training rows, epochs)
declare -A NTRAIN=( [gad7]=150 [wesad]=80 [amigos]=60 [studentlife]=42 )   # studentlife: 42 -> uses all 30 real training rows
declare -A EPOCHS=( [gad7]=6 [wesad]=6 [amigos]=6 [studentlife]=10 )
declare -A OUT=( [gad7]=GAD7 [wesad]=WESAD [amigos]=AMIGOS [studentlife]=StudentLife )
for ds in gad7 wesad amigos studentlife; do
  echo "=== $ds ==="
  python -m src.utils.data_splits --dataset $ds --out_dir data/splits
  tgt="${ds}_yc_train.csv"
  python -m src.feature_engineering.mi_pca_reduce --prefix $ds --splits_dir data/splits --target_file $tgt --no_mi   # blind PCA = headline configuration
  python -m src.classical_models.train_classical --dataset $ds --classes ${CLASSES[$ds]} --out_dir results/${OUT[$ds]}
  for s in angle amplitude reupload hybrid; do
    python -m src.quantum_models.vqc --task clf --dataset $ds --strategy $s --classes ${CLASSES[$ds]} \
        --n_train ${NTRAIN[$ds]} --epochs ${EPOCHS[$ds]} --out_dir results/${OUT[$ds]}
  done
done
