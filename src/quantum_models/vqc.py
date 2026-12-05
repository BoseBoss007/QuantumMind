"""4-qubit VQC (3 layers of Rot on every wire + a fixed directed CNOT ring, range 1 in all layers = 36 quantum params; NOT qml.StronglyEntanglingLayers, whose CNOT range changes per layer) with four encodings, parameter-shift gradients, Adam.
 angle     : RY(x_i) on qubit i                      amplitude : 4 features -> amplitudes of qubits 0-1
 reupload  : angle block re-applied before each layer hybrid    : amplitude(x0,x1) on qubits 0-1 + RY(x2),RY(x3) on 2-3
Classification: linear head 4->K, class-balanced cross-entropy.  Regression: linear head 4->1, MSE on target/y_scale.
Checkpoint = best VALIDATION score (never test). Quantum training uses a class-balanced REAL subsample (simulation cost).
Usage:
  python -m src.quantum_models.vqc --task clf --dataset gad7 --strategy hybrid --classes low medium high --n_train 150 --epochs 6 --out_dir results/GAD7
  python -m src.quantum_models.vqc --task reg --dataset gad7 --strategy angle --y_scale 21 --n_train 150 --epochs 6 --out_dir results/GAD7"""
import os, argparse
import numpy as np, pandas as pd, pennylane as qml
from pennylane import numpy as pnp
from sklearn.metrics import accuracy_score, f1_score, r2_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder

NQ, NL = 4, 3
dev = qml.device("default.qubit", wires=NQ)

def enc_angle(x):
    for i in range(NQ): qml.RY(x[i], wires=i)

def enc_hybrid(x):
    qml.AmplitudeEmbedding(x[:2] - x[:2].min() + 0.1, wires=[0, 1], normalize=True, pad_with=0.0)
    qml.RY(x[2], wires=2); qml.RY(x[3], wires=3)

def layer(w):
    for i in range(NQ): qml.Rot(*w[i], wires=i)
    for i in range(NQ): qml.CNOT(wires=[i, (i + 1) % NQ])

def make_circuit(strategy):
    @qml.qnode(dev, diff_method="parameter-shift")
    def c(x, w):
        if strategy == "angle": enc_angle(x)
        elif strategy == "amplitude": qml.AmplitudeEmbedding(x[:4], wires=[0, 1], normalize=True, pad_with=0.0)
        elif strategy == "hybrid": enc_hybrid(x)
        for l in range(NL):
            if strategy == "reupload": enc_angle(x)
            layer(w[l])
        return [qml.expval(qml.PauliZ(i)) for i in range(NQ)]
    return c

def feats(circ, X, w): return np.array([circ(x, w) for x in X])
def softmax(z): z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)

def balanced_idx(y, n, seed=42):
    r = np.random.default_rng(seed); k = len(np.unique(y)); per = max(1, n // k)
    return np.concatenate([r.choice(np.where(y == c)[0], size=min(per, (y == c).sum()), replace=False) for c in range(k)])

def train(task, strategy, Xtr, ytr, Xva, yva, K=3, y_scale=1.0, epochs=6, bs=32, lr=0.04, seed=42, Xte=None, yte=None):
    rng = np.random.default_rng(seed); circ = make_circuit(strategy)
    w = pnp.array(rng.normal(0, .3, (NL, NQ, 3)), requires_grad=True)
    if task == "clf":
        Wc = pnp.array(rng.normal(0, .3, (NQ, K)), requires_grad=True); bc = pnp.array(np.zeros(K), requires_grad=True)
        cw = len(ytr) / (K * np.maximum(np.bincount(ytr, minlength=K), 1)); sw = cw[ytr]; Y = np.eye(K)[ytr]
    else:
        Wc = pnp.array(rng.normal(0, .3, (NQ,)), requires_grad=True); bc = pnp.array(float(ytr.mean()) / y_scale, requires_grad=True); Y = ytr / y_scale
    def cost(w, Wc, bc, Xb, Yb, wb):
        o = pnp.stack([pnp.stack(circ(x, w)) for x in Xb])
        if task == "reg": return pnp.mean((o @ Wc + bc - Yb) ** 2)
        z = o @ Wc + bc; z = z - pnp.max(z, axis=1, keepdims=True); p = pnp.exp(z) / pnp.sum(pnp.exp(z), axis=1, keepdims=True)
        return pnp.sum(-pnp.sum(Yb * pnp.log(p + 1e-9), axis=1) * wb) / pnp.sum(wb)
    def predict(X, w, Wc, bc):
        o = feats(circ, X, np.array(w)); Wc, bc = np.array(Wc), np.array(bc)
        return np.argmax(softmax(o @ Wc + bc), 1) if task == "clf" else (o @ Wc + float(bc)) * y_scale
    opt = qml.AdamOptimizer(lr); best, bp, hist = -1e9, None, []
    for ep in range(epochs):
        perm = rng.permutation(len(Xtr))
        for s in range(0, len(Xtr), bs):
            i = perm[s:s + bs]; wb = sw[i] if task == "clf" else None
            (w, Wc, bc), _ = opt.step_and_cost(lambda a, b, c: cost(a, b, c, Xtr[i], Y[i], wb), w, Wc, bc)
        pv = predict(Xva, w, Wc, bc)
        if task == "clf":
            ptr = predict(Xtr, w, Wc, bc); score = f1_score(yva, pv, average="macro")
            h = dict(epoch=ep, train_acc=accuracy_score(ytr, ptr), val_acc=accuracy_score(yva, pv), val_f1_macro=score)
            if Xte is not None: pt = predict(Xte, w, Wc, bc); h.update(test_acc=accuracy_score(yte, pt), test_f1_macro=f1_score(yte, pt, average="macro"))
        else:
            score = r2_score(yva, pv); h = dict(epoch=ep, val_r2=score)
        hist.append(h); print(f"  [{strategy}] epoch {ep+1}/{epochs} {h}")
        if score > best: best, bp = score, (np.array(w), np.array(Wc), np.array(bc))
    return bp, hist, predict

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--task", choices=["clf", "reg"], required=True); ap.add_argument("--dataset", required=True)
    ap.add_argument("--strategy", choices=["angle", "amplitude", "reupload", "hybrid"], required=True); ap.add_argument("--splits_dir", default="data/splits")
    ap.add_argument("--classes", nargs="+"); ap.add_argument("--y_scale", type=float, default=1.0); ap.add_argument("--n_train", type=int, default=150)
    ap.add_argument("--n_val", type=int, default=300); ap.add_argument("--n_test", type=int, default=500); ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=0.04); ap.add_argument("--out_dir", default="results"); a = ap.parse_args()
    d, ds = a.splits_dir, a.dataset; A = {s: np.load(f"{d}/{ds}_angles4_{s}.npy") for s in ("train", "val", "test")}
    lab = lambda s: pd.read_csv(f"{d}/{ds}_{'yc' if a.task == 'clf' else 'yr'}_{s}.csv").iloc[:, 0]
    if a.task == "clf":
        le = LabelEncoder().fit(a.classes); Y = {s: le.transform(lab(s)) for s in A}; K = len(a.classes); strat = Y["train"]
    else:
        Y = {s: lab(s).values for s in A}; K = 0; le = LabelEncoder().fit(pd.read_csv(f"{d}/{ds}_yc_train.csv").iloc[:, 0]); strat = le.transform(pd.read_csv(f"{d}/{ds}_yc_train.csv").iloc[:, 0])
    i = balanced_idx(strat, a.n_train); Xs, ys = A["train"][i], Y["train"][i]
    cap = lambda X, y, n: (X[:n], y[:n]) if len(X) > n else (X, y)       # fixed head-of-split caps for simulation cost
    Xv, yv = cap(A["val"], Y["val"], a.n_val); Xe, ye = cap(A["test"], Y["test"], a.n_test)
    bp, hist, predict = train(a.task, a.strategy, Xs, ys, Xv, yv, K=K, y_scale=a.y_scale, epochs=a.epochs, lr=a.lr, Xte=Xe if a.task == "clf" else None, yte=ye if a.task == "clf" else None)
    pe = predict(Xe, *bp); os.makedirs(a.out_dir, exist_ok=True); tag = f"{ds}_{a.strategy}"
    if a.task == "clf":
        row = dict(model=f"QM-{a.strategy.capitalize()}", acc_tuned=accuracy_score(ye, pe), f1_tuned_macro=f1_score(ye, pe, average="macro"), n_train_used=len(Xs), n_epochs=a.epochs)
        np.savez(f"{a.out_dir}/vqc_{tag}_results.npz", test_pred=pe, test_true=ye); pd.DataFrame(hist).to_csv(f"{a.out_dir}/vqc_epoch_history_{tag}.csv", index=False); out = f"{a.out_dir}/{ds}_quantum_results.csv"
    else:
        row = dict(model=f"QM-{a.strategy.capitalize()}", r2_tuned=r2_score(ye, pe), rmse_tuned=float(np.sqrt(mean_squared_error(ye, pe))), n_train_used=len(Xs), n_epochs=a.epochs); out = f"{a.out_dir}/{ds}_quantum_regression_results.csv"
    print("TEST", row)
    try: old = pd.read_csv(out); pd.concat([old[old.model != row["model"]], pd.DataFrame([row])]).to_csv(out, index=False)
    except FileNotFoundError: pd.DataFrame([row]).to_csv(out, index=False)
