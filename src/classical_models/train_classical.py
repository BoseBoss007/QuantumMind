"""Five classical baselines. Hyper-parameters are chosen on the VALIDATION split only; the chosen config is refit on
train+val and scored ONCE on the held-out test split. Class-balanced weighting everywhere (XGBoost via sample_weight).
Usage: python -m src.classical_models.train_classical --dataset gad7 --classes low medium high --out_dir results/GAD7"""
import os, argparse
from itertools import product
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier

SPECS = {
 "Logistic Regression": (LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42), {"C":[0.1,1,10]}),
 "SVM (RBF)": (SVC(class_weight="balanced", random_state=42), {"C":[1,10]}),
 "Random Forest": (RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1), {"n_estimators":[200],"max_depth":[8,16]}),
 "XGBoost": (XGBClassifier(random_state=42, eval_metric="mlogloss", n_jobs=-1), {"n_estimators":[200],"max_depth":[4,6]}),
 "MLP (3-layer)": (MLPClassifier(hidden_layer_sizes=(64,32), max_iter=500, random_state=42), {"alpha":[0.001,0.01]}),
}

def fit(model, X, y, sw):
    model.fit(X, y, sample_weight=sw) if sw is not None else model.fit(X, y); return model

def run_one(name, base, grid, Xtr, ytr, Xva, yva, Xte, yte, sw_on):
    mk = lambda **p: base.__class__(**{**base.get_params(), **p})
    sw = lambda y: compute_sample_weight("balanced", y) if sw_on else None
    pd_ = fit(mk(), Xtr, ytr, sw(ytr)).predict(Xte)
    best, bp = -1, None
    for combo in product(*grid.values()):
        p = dict(zip(grid, combo)); f = f1_score(yva, fit(mk(**p), Xtr, ytr, sw(ytr)).predict(Xva), average="macro")
        if f > best: best, bp = f, p                               # selection on VALIDATION macro-F1
    Xtv, ytv = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])
    pt = fit(mk(**bp), Xtv, ytv, sw(ytv)).predict(Xte)
    row = dict(model=name, acc_default=accuracy_score(yte, pd_), f1_default_macro=f1_score(yte, pd_, average="macro"),
               acc_tuned=accuracy_score(yte, pt), f1_tuned_macro=f1_score(yte, pt, average="macro"), best_params=str(bp))
    print(f"  {name:20s} default F1={row['f1_default_macro']:.3f} | tuned acc={row['acc_tuned']:.3f} F1={row['f1_tuned_macro']:.3f} {bp}")
    return row, pt

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--splits_dir", default="data/splits")
    ap.add_argument("--classes", nargs="+", required=True); ap.add_argument("--out_dir", default="results"); ap.add_argument("--model", default="all")
    a = ap.parse_args(); d = a.splits_dir; ds = a.dataset
    ycol = lambda s: f"{ds}_yc_{s}.csv"   # every split writer emits *_yc_* (class label)
    X = {s: pd.read_csv(f"{d}/{ds}_X_{s}.csv") for s in ("train","val","test")}
    le = LabelEncoder().fit(a.classes); y = {s: le.transform(pd.read_csv(f"{d}/{ycol(s)}").iloc[:,0]) for s in X}
    sc = StandardScaler().fit(X["train"]); Z = {s: sc.transform(v) for s, v in X.items()}
    os.makedirs(a.out_dir, exist_ok=True); np.save(f"{a.out_dir}/{ds}_y_test_enc.npy", y["test"]); rows = []
    for name, (m, g) in SPECS.items():
        if a.model not in ("all", name): continue
        row, pred = run_one(name, m, g, Z["train"], y["train"], Z["val"], y["val"], Z["test"], y["test"], name == "XGBoost")
        np.save(f"{a.out_dir}/{ds}_{name.replace(' ','_').replace('(','').replace(')','')}_test_pred.npy", pred); rows.append(row)
    pd.DataFrame(rows).to_csv(f"{a.out_dir}/{ds}_classical_results.csv", index=False)
