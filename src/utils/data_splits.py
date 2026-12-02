"""Leakage-safe train/val/test splits for the four datasets.
WESAD & AMIGOS: split by SUBJECT/PARTICIPANT (many rows per person -> row-level splits would leak).
GAD-7 & StudentLife: one row per person, so stratified row splits are leak-free.
Writes {ds}_X_*.csv, {ds}_yc_*.csv (class label), {ds}_yr_*.csv (continuous, where defined) into --out_dir.
Usage: python -m src.utils.data_splits --dataset gad7 --out_dir data/splits"""
import os, argparse
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split

P = "data/processed/"
WESAD_F = ["hr_mean","hr_std","hrv_rmssd_ms","hrv_std_ms","eda_mean","eda_std","eda_peaks","skin_temp_mean","acc_mean","acc_std","hrv_hr_ratio","sympathetic_load"]
AMIGOS_F = ["ecg0_mean","ecg0_std","ecg1_mean","ecg1_std","gsr_mean","gsr_std","gsr_peak_count"]
SL_F = ["screen_hrs","sleep_hrs","sleep_std","late_night","sedentary_pct","sleep_efficiency","digital_burden","activity_deficit"]
# fixed subject partitions used in the paper (seed 42 permutation)
WESAD_SPLIT = dict(train=["S10","S13","S14","S15","S17","S2","S6","S8","S9"], val=["S4","S7"], test=["S11","S16","S3"])
AMIGOS_SPLIT = dict(train=["P01","P08","P12","P14","P15","P22","P24","P25","P28","P40"], val=["P13","P36"], test=["P07","P23","P37"])

def gad7_features(df):
    T = [f"gad7_time{i}" for i in range(1, 8)]; t = df[T].copy()
    for c in T: t[c] = t[c].clip(upper=t[c].quantile(0.99))      # winsorise idle-tab outliers
    f = t.copy(); f["time_total"] = t.sum(1); f["time_mean"] = t.mean(1); f["time_std"] = t.std(1)
    f["time_min"] = t.min(1); f["time_max"] = t.max(1); f["time_range"] = f.time_max - f.time_min
    f["time_cv"] = f.time_std / (f.time_mean + 1e-6)
    lg = np.log1p(f); lg.columns = ["log_" + c for c in f.columns]
    return pd.concat([f, lg], axis=1)       # item ANSWERS are deliberately excluded (score = sum of answers -> circular)

def dump(prefix, split, X, yc=None, yr=None):
    X.to_csv(f"{prefix}_X_{split}.csv", index=False)
    if yc is not None: yc.to_csv(f"{prefix}_yc_{split}.csv", index=False)
    if yr is not None: yr.to_csv(f"{prefix}_yr_{split}.csv", index=False)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True, choices=["gad7","wesad","amigos","studentlife"])
    ap.add_argument("--out_dir", default="data/splits"); ap.add_argument("--seed", type=int, default=42); a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True); pre = f"{a.out_dir}/{a.dataset}"
    if a.dataset == "gad7":
        df = pd.read_csv(P + "6_GAD7_anxiety_survey.csv").dropna(subset=["gad7_severity"])
        yc = df.gad7_severity.map({"minimal":"low","mild":"medium","moderate":"high","severe":"high"}).rename("risk_label")
        X, yr = gad7_features(df), df.gad7_score.astype(float)
        Xa, Xt, ya, yt, ra, rt = train_test_split(X, yc, yr, test_size=0.30, stratify=yc, random_state=a.seed)
        Xv, Xe, yv, ye, rv, re_ = train_test_split(Xt, yt, rt, test_size=0.50, stratify=yt, random_state=a.seed)
        for s, x, c, r in [("train",Xa,ya,ra),("val",Xv,yv,rv),("test",Xe,ye,re_)]: dump(pre, s, x, c, r)
    elif a.dataset == "wesad":
        df = pd.read_csv(P + "4_WESAD_windowed_features.csv").dropna(subset=WESAD_F)
        for s, g in WESAD_SPLIT.items():
            d = df[df.subject.isin(g)]; dump(pre, s, d[WESAD_F], d["condition"].rename("condition")); print(s, len(d), "windows")
    elif a.dataset == "amigos":
        df = pd.read_csv(P + "5_AMIGOS_trial_features.csv")
        q1, q2 = df[df.participant.isin(AMIGOS_SPLIT["train"])].arousal.quantile([1/3, 2/3])   # tercile edges from TRAIN only
        for s, g in AMIGOS_SPLIT.items():
            d = df[df.participant.isin(g)]
            yc = pd.cut(d.arousal, [-np.inf, q1, q2, np.inf], labels=["low","medium","high"]).astype(str).rename("risk_label")
            dump(pre, s, d[AMIGOS_F], yc, d.arousal.rename("arousal")); print(s, len(d), "trials")
    else:
        df = pd.read_csv(P + "3_StudentLife_behavior_selfreport.csv").dropna(subset=["phq9_severity"])
        yc = df.phq9_severity.map({"minimal":"low","mild":"medium","moderate":"high","moderately_severe":"high","severe":"high"}).rename("risk_label")
        Xa, Xt, ya, yt = train_test_split(df[SL_F], yc, test_size=16, stratify=yc, random_state=a.seed)
        Xv, Xe, yv, ye = train_test_split(Xt, yt, test_size=8, stratify=yt, random_state=a.seed)
        for s, x, c in [("train",Xa,ya),("val",Xv,yv),("test",Xe,ye)]: dump(pre, s, x, c); print(s, len(x))
