"""AMIGOS per-trial ECG/GSR features + real SAM self-reports from Data_Preprocessed_P*.mat.
joined_data columns: 0-13 EEG, 14 ECG0, 15 ECG1, 16 GSR. Empty trials and trials with NaN/Inf are dropped, never imputed.
Usage: python -m src.feature_engineering.extract_amigos --mat_dir <dir> --out_dir data/processed"""
import os, argparse
import numpy as np, pandas as pd, scipy.io as sio
from scipy.signal import find_peaks

FS = 128.0

def gsr_peaks(s):
    # >=1 s between peaks: without this, noise yields physiologically impossible peak rates
    if len(s) < 10 or np.std(s) == 0: return 0
    return len(find_peaks(s, prominence=0.15 * (np.std(s) + 1e-9), distance=int(FS))[0])

def extract(path, pid):
    m = sio.loadmat(path); rows = []
    for i in range(m["joined_data"].shape[1]):
        jd, vid, sa = m["joined_data"][0, i], m["VideoIDs"][0, i], m["labels_selfassessment"][0, i]
        if jd is None or not hasattr(jd, "shape") or jd.size == 0 or jd.shape[1] < 17: continue
        if not np.isfinite(jd).all(): continue
        if sa is None or not hasattr(sa, "shape") or sa.shape[1] < 5: continue
        e0, e1, g = jd[:, 14], jd[:, 15], jd[:, 16]
        rows.append(dict(participant=pid, video_id=str(vid[0]) if len(vid) else str(vid), trial_index=i, n_samples=jd.shape[0],
            ecg0_mean=float(e0.mean()), ecg0_std=float(e0.std()), ecg1_mean=float(e1.mean()), ecg1_std=float(e1.std()),
            gsr_mean=float(g.mean()), gsr_std=float(g.std()), gsr_peak_count=gsr_peaks(g),
            valence=float(sa[0, 0]), arousal=float(sa[0, 1]), dominance=float(sa[0, 2]), liking=float(sa[0, 3])))
    print(f"  {pid}: {len(rows)} trials"); return rows

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mat_dir", required=True); ap.add_argument("--out_dir", default="data/processed")
    a = ap.parse_args(); rows = []
    for f in sorted(os.listdir(a.mat_dir)):
        if f.endswith(".mat"): rows += extract(os.path.join(a.mat_dir, f), f.replace("Data_Preprocessed_", "").replace(".mat", ""))
    os.makedirs(a.out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, "5_AMIGOS_trial_features.csv"), index=False); print(len(rows), "trials")
