"""Five classical regressors (Ridge, SVR-RBF, Random Forest, XGBoost, MLP) on a continuous target
(GAD-7 total score 0-21; AMIGOS arousal 1-9). Tuning on VALIDATION R2 only; refit on train+val; test scored once.
Reports R2/RMSE (default & tuned) and VAF (tuned).   NOTE: the 'Logistic Regression' row of the paper's combined tables is the Ridge row here
(same linear-model family), and 'SVM (RBF)' is SVR.
Usage: python -m src.classical_models.train_classical_regression --dataset amigos --out_dir results/AMIGOS"""
import os, argparse
from itertools import product
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error
from xgboost import XGBRegressor

SPECS = {
 "Ridge": (Ridge(random_state=42), {"alpha": [0.1, 1.0, 10.0]}),
 "SVR (RBF)": (SVR(), {"C": [1, 10]}),
 "Random Forest": (RandomForestRegressor(random_state=42, n_jobs=-1), {"n_estimators": [200], "max_depth": [8, 16]}),
 "XGBoost": (XGBRegressor(random_state=42, n_jobs=-1), {"n_estimators": [200], "max_depth": [4, 6]}),
 "MLP (3-layer)": (MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42), {"alpha": [0.001, 0.01]}),
}
vaf = lambda y, p: 100.0 * (1 - np.var(y - p) / np.var(y))
rmse = lambda y, p: float(np.sqrt(mean_squared_error(y, p)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--splits_dir", default="data/splits"); ap.add_argument("--out_dir", default="results")
    a = ap.parse_args(); d, ds = a.splits_dir, a.dataset
    X = {s: pd.read_csv(f"{d}/{ds}_X_{s}.csv") for s in ("train", "val", "test")}; y = {s: pd.read_csv(f"{d}/{ds}_yr_{s}.csv").iloc[:, 0].values for s in X}
    sc = StandardScaler().fit(X["train"]); Z = {s: sc.transform(v) for s, v in X.items()}; Ztv, ytv = np.vstack([Z["train"], Z["val"]]), np.concatenate([y["train"], y["val"]])
    rows = []
    for name, (base, grid) in SPECS.items():
        mk = lambda **p: base.__class__(**{**base.get_params(), **p})
        pdef = mk().fit(Z["train"], y["train"]).predict(Z["test"]); best, bp = -1e9, None
        for combo in product(*grid.values()):
            p = dict(zip(grid, combo)); r = r2_score(y["val"], mk(**p).fit(Z["train"], y["train"]).predict(Z["val"]))
            if r > best: best, bp = r, p                                   # selection on VALIDATION R2
        pt = mk(**bp).fit(Ztv, ytv).predict(Z["test"])
        rows.append(dict(model=name, r2_default=r2_score(y["test"], pdef), rmse_default=rmse(y["test"], pdef), r2_tuned=r2_score(y["test"], pt), rmse_tuned=rmse(y["test"], pt), vaf_tuned=vaf(y["test"], pt), best_params=str(bp)))
        print(f"  {name:14s} default R2={rows[-1]['r2_default']:.3f} | tuned R2={rows[-1]['r2_tuned']:.3f} RMSE={rows[-1]['rmse_tuned']:.3f} VAF={rows[-1]['vaf_tuned']:.1f}%  {bp}")
    os.makedirs(a.out_dir, exist_ok=True); pd.DataFrame(rows).to_csv(f"{a.out_dir}/{ds}_classical_regression_results.csv", index=False)
