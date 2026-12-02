"""WESAD 60-s windowed feature extraction from Empatica E4 wrist CSVs.
Usage: python -m src.feature_engineering.extract_wesad --raw_dir <dir with S*_E4_Data + S*_quest.csv> --out_dir data/processed
Disclosed approximation: quest.csv protocol times are applied to each E4 channel's own clock
(no hardware double-tap sync), so condition boundaries carry ~seconds-1min uncertainty."""
import os, argparse
import numpy as np, pandas as pd
from scipy.signal import find_peaks

WINDOW_SEC = STEP_SEC = 60
COND = {"Base": "baseline", "TSST": "stress", "Fun": "amusement", "Medi 1": "meditation", "Medi 2": "meditation"}

def load_reg(p):
    with open(p) as f:
        ts = float(f.readline()); rate = float(f.readline())
        v = [float(x) for x in f.read().split("\n") if x.strip()]
    return rate, np.array(v)

def load_acc(p):
    with open(p) as f:
        f.readline(); rate = float(f.readline().split(",")[0])
        rows = [[float(q) for q in l.split(",")] for l in f if l.strip()]
    return rate, np.array(rows)

def load_ibi(p):
    off, dur = [], []
    with open(p) as f:
        f.readline()
        for l in f:
            a = l.strip().split(",")
            if len(a) == 2:
                try: off.append(float(a[0])); dur.append(float(a[1]))
                except ValueError: pass
    return np.array(off), np.array(dur)

def parse_quest(p):
    order = start = end = None
    for line in open(p, encoding="utf-8", errors="ignore").read().splitlines():
        a = [x.strip() for x in line.split(";")]
        if a[0] == "# ORDER": order = [x for x in a[1:] if x]
        elif a[0] == "# START": start = [x for x in a[1:] if x]
        elif a[0] == "# END": end = [x for x in a[1:] if x]
    if not (order and start and end): return []
    seg = []
    for i in range(min(len(order), len(start), len(end))):
        if order[i] in COND:
            try: seg.append((COND[order[i]], float(start[i]) * 60, float(end[i]) * 60))
            except ValueError: pass
    return seg

def eda_peaks(w, rate):
    if len(w) < 10 or np.std(w) == 0: return 0
    return len(find_peaks(w, prominence=0.15 * (np.std(w) + 1e-9), distance=max(1, int(rate)))[0])

def extract_subject(root, sid):
    e4 = os.path.join(root, f"{sid}_E4_Data"); q = os.path.join(root, f"{sid}_quest.csv")
    if not (os.path.isdir(e4) and os.path.exists(q)): return []
    seg = parse_quest(q)
    er, ev = load_reg(os.path.join(e4, "EDA.csv")); tr, tv = load_reg(os.path.join(e4, "TEMP.csv"))
    hr, hv = load_reg(os.path.join(e4, "HR.csv")); ar, aa = load_acc(os.path.join(e4, "ACC.csv"))
    io, idur = load_ibi(os.path.join(e4, "IBI.csv"))
    am = np.sqrt((aa ** 2).sum(axis=1)) / 64.0
    rows, wid = [], 0
    for cond, s0, s1 in seg:
        t = s0
        while t + WINDOW_SEC <= s1:
            a, b = t, t + WINDOW_SEC
            e = ev[int(a*er):int(b*er)]; te = tv[int(a*tr):int(b*tr)]
            h = hv[int(a*hr):int(b*hr)]; ac = am[int(a*ar):int(b*ar)]
            ib = idur[(io >= a) & (io < b)]
            if len(e) >= 10 and len(h) >= 5 and len(ac) >= 10:
                rm = float(np.sqrt(np.mean((np.diff(ib) * 1000) ** 2))) if len(ib) >= 2 else np.nan
                hs = float(np.std(ib * 1000)) if len(ib) >= 2 else np.nan
                rows.append(dict(subject=sid, window_id=wid, condition=cond,
                    window_start_sec_in_condition=round(t - s0, 1), hr_mean=float(h.mean()), hr_std=float(h.std()),
                    hrv_rmssd_ms=rm, hrv_std_ms=hs, eda_mean=float(e.mean()), eda_std=float(e.std()),
                    eda_peaks=eda_peaks(e, er), skin_temp_mean=float(te.mean()),
                    acc_mean=float(ac.mean()), acc_std=float(ac.std()), n_ibi_beats=len(ib)))
            t += STEP_SEC; wid += 1
    return rows

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--raw_dir", required=True); ap.add_argument("--out_dir", default="data/processed")
    a = ap.parse_args()
    subs = sorted({d.replace("_E4_Data", "") for d in os.listdir(a.raw_dir) if d.endswith("_E4_Data")}, key=lambda s: int(s[1:]))
    rows = [r for s in subs for r in extract_subject(a.raw_dir, s)]
    df = pd.DataFrame(rows)
    df["hrv_hr_ratio"] = df.hrv_rmssd_ms / (df.hr_mean + 1e-6)
    df["sympathetic_load"] = df.eda_mean * (df.hr_mean / 100.0)
    os.makedirs(a.out_dir, exist_ok=True)
    df.to_csv(os.path.join(a.out_dir, "4_WESAD_windowed_features.csv"), index=False)
    print(len(df), "windows"); print(df.condition.value_counts())
