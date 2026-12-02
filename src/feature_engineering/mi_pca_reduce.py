"""Standardise -> (optional) mutual-information top-2k selection -> PCA(k=4) -> rescale to [0, pi] for angle encoding.
Everything is fit on the TRAIN split only. Outputs {prefix}_angles4_{train,val,test}.npy
Usage: python -m src.feature_engineering.mi_pca_reduce --prefix gad7 --splits_dir data/splits --target_file gad7_yc_train.csv [--no_mi]"""
import os, argparse
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import mutual_info_classif
from sklearn.decomposition import PCA

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True); ap.add_argument("--splits_dir", default="data/splits")
    ap.add_argument("--target_file", required=True); ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--no_mi", action="store_true", help="blind PCA (the configuration used for all headline results)")
    a = ap.parse_args(); d = a.splits_dir
    X = {s: pd.read_csv(f"{d}/{a.prefix}_X_{s}.csv") for s in ("train", "val", "test")}
    y = LabelEncoder().fit_transform(pd.read_csv(f"{d}/{a.target_file}").iloc[:, 0])
    sc = StandardScaler().fit(X["train"]); Z = {s: sc.transform(v) for s, v in X.items()}
    if not a.no_mi and X["train"].shape[1] > 2 * a.k:
        mi = mutual_info_classif(Z["train"], y, random_state=42); idx = np.argsort(mi)[::-1][:2 * a.k]
        for i in idx: print(f"  {X['train'].columns[i]:28s} MI={mi[i]:.4f}")
        Z = {s: v[:, idx] for s, v in Z.items()}
    pca = PCA(a.k, random_state=42).fit(Z["train"]); print("PCA var:", pca.explained_variance_ratio_.round(4), "cum", pca.explained_variance_ratio_.sum().round(3))
    P = {s: pca.transform(v) for s, v in Z.items()}; lo, hi = P["train"].min(0), P["train"].max(0)
    for s, v in P.items(): np.save(f"{d}/{a.prefix}_angles4_{s}.npy", np.clip((v - lo) / (hi - lo + 1e-9), 0, 1) * np.pi)
