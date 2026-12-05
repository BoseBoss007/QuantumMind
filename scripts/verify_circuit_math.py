"""Numerically verifies every closed-form statement made in the paper's circuit-design section against src/quantum_models/vqc.py.
Usage (from repo root):  PYTHONPATH=. python scripts/verify_circuit_math.py
The input vector below is ILLUSTRATIVE (not taken from any dataset)."""
import numpy as np, pennylane as qml
from pennylane import numpy as pnp
from src.quantum_models import vqc

x = np.array([0.5, 1.2, 2.0, 2.8])                       # illustrative angles in [0, pi]; NOT dataset data
w = pnp.array(np.random.default_rng(42).normal(0, .3, (vqc.NL, vqc.NQ, 3)))   # same init as vqc.train(seed=42)
dev = vqc.dev
def state(f, *a):
    @qml.qnode(dev)
    def c(*a): f(*a); return qml.state()
    return c(*a)
ok = lambda name, v, tol=1e-9: print(f"[{'PASS' if v < tol else 'FAIL'}] {name}: max|diff| = {v:.2e}")

# 1. angle encoding: product state, <Z_i> = cos(alpha_i) before the variational block
s = state(vqc.enc_angle, x)
prod = np.array([1.0 + 0j])
for a in x: prod = np.kron(prod, np.array([np.cos(a/2), np.sin(a/2)]))
ok("angle: |psi> = (x)_i [cos(a_i/2)|0>+sin(a_i/2)|1>]", np.abs(s - prod).max())
@qml.qnode(dev)
def zs(x): vqc.enc_angle(x); return [qml.expval(qml.PauliZ(i)) for i in range(4)]
ok("angle: <Z_i> = cos(alpha_i)", np.abs(np.array(zs(x)) - np.cos(x)).max())

# 2. amplitude encoding and closed-form Mottonen decomposition (3 RY + 2 CNOT)
t = x / np.linalg.norm(x)
amp = state(lambda x: qml.AmplitudeEmbedding(x[:4], wires=[0, 1], normalize=True, pad_with=0.0), x)
exp = np.zeros(16, complex); exp[[0, 4, 8, 12]] = t
ok("amplitude: state = sum_k t_k |k>_{q0q1} |00>_{q2q3}", np.abs(amp - exp).max())
def cf(t):
    b0 = 2*np.arctan2(np.hypot(t[2], t[3]), np.hypot(t[0], t[1])); b1 = 2*np.arctan2(t[1], t[0]); b2 = 2*np.arctan2(t[3], t[2])
    qml.RY(b0, wires=0); qml.RY((b1+b2)/2, wires=1); qml.CNOT([0, 1]); qml.RY((b1-b2)/2, wires=1); qml.CNOT([0, 1])
ok("amplitude: closed-form Mottonen (RY, UCRY=2RY+2CNOT) == PennyLane", np.abs(state(cf, t) - amp).max())

# 3. hybrid encoding reduces to RY(eta) on q1 with q0 = |0>
xp = x[:2] - x[:2].min() + 0.1; eta = 2*np.arctan2(xp[1], xp[0])
def hy(x): vqc.enc_hybrid(x)
def hy2(x): qml.RY(eta, wires=1); qml.RY(x[2], wires=2); qml.RY(x[3], wires=3)
ok("hybrid: state == RY(eta) on q1, q0 untouched", np.abs(state(hy, x) - state(hy2, x)).max())
print(f"       x' = {xp}, eta = {eta:.4f} rad")

# 4. parameter-shift rule vs central finite differences
c = vqc.make_circuit("reupload")
g = qml.grad(lambda w: c(x, w)[0])(w); f = lambda w: float(c(x, w)[0])
w2, w3 = np.array(w), np.array(w); w2[1, 2, 0] += 1e-6; w3[1, 2, 0] -= 1e-6
ok("parameter-shift == finite difference (d<Z0>/dphi_{2,3})", abs(g[1, 2, 0] - (f(w2)-f(w3))/2e-6), 1e-6)

# 5. logical resources and forward pass at the seed-42 initial weights
print("\nstrategy    gates  depth  RY  Rot  CNOT  AmpEmb |  <Z_0..3> at initial weights (illustrative input)")
for st in ["angle", "amplitude", "reupload", "hybrid"]:
    c = vqc.make_circuit(st); r = qml.specs(c, level="device")(x, w)["resources"]; gt = dict(r.gate_types)
    z = np.round(np.array(c(x, w)), 4)
    print(f"{st:10s} {r.num_gates:5d} {r.depth:6d} {gt.get('RY',0):4d} {gt.get('Rot',0):4d} {gt.get('CNOT',0):5d} {gt.get('AmplitudeEmbedding',0):6d} |  {z}")
print("\nCNOT ranges used by qml.StronglyEntanglingLayers (4 wires, 3 layers):", [(l % 3) + 1 for l in range(3)], "| this repo: [1, 1, 1]")
