"""Federated misbehaviour detection in pure NumPy (no PyTorch, no GPU needed):
FedAvg vs local-only vs centralised.

The data are SYNTHETIC (generated below). Use them to test the code; for the
paper, evaluate on a public dataset such as VeReMi Extension and say which.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

CLIENTS, ROUNDS, LOCAL_EPOCHS = 16, 30, 2


def make_data(rng, n, attack_mix):
    """Features: speed, position/speed mismatch, msg rate, message age,
    distance to RSU, heading change. Class 0 = honest, 1-4 = attack types."""
    kind = rng.choice(5, n, p=np.r_[0.75, 0.25 * attack_mix])
    x = np.stack([rng.uniform(20, 80, n), np.abs(rng.normal(0, 4, n)),
                  rng.normal(10, 1.2, n), rng.gamma(2, 0.05, n),
                  rng.uniform(0, 360, n), np.abs(rng.normal(0, 12, n))], 1)
    a = [kind == k for k in range(1, 5)]
    x[a[0], 1] += rng.gamma(2, 5, a[0].sum())         # position falsification
    x[a[1], 0] += rng.normal(0, 35, a[1].sum())       # speed falsification
    x[a[1], 1] += rng.gamma(2, 3, a[1].sum())
    x[a[2], 3] += rng.gamma(2, 0.2, a[2].sum())       # replay / delayed
    x[a[3], 2] += rng.gamma(2, 2.5, a[3].sum())       # flooding
    scale = np.array([50, 5, 10, 0.2, 180, 15])
    return (x / scale).astype(np.float32), (kind > 0).astype(np.float32)


def model(rng):
    """6-64-32-1 network as a list of [weights, bias, weights, bias, ...]."""
    net = []
    for i, o in [(6, 64), (64, 32), (32, 1)]:
        lim = 1 / np.sqrt(i)
        net += [rng.uniform(-lim, lim, (i, o)).astype(np.float32),
                rng.uniform(-lim, lim, o).astype(np.float32)]
    return net


def forward(net, x):
    h1 = np.maximum(x @ net[0] + net[1], 0)
    h2 = np.maximum(h1 @ net[2] + net[3], 0)
    return h1, h2, (h2 @ net[4] + net[5])[:, 0]


def train(net, x, y, epochs, rng, lr=3e-3):
    """Mini-batch Adam on binary cross-entropy. Returns a new network."""
    net = [p.copy() for p in net]
    m, v = [np.zeros_like(p) for p in net], [np.zeros_like(p) for p in net]
    step = 0
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 256):
            idx = order[start:start + 256]
            xb, yb = x[idx], y[idx]
            h1, h2, z = forward(net, xb)
            prob = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
            d3 = ((prob - yb) / len(xb))[:, None]
            d2 = (d3 @ net[4].T) * (h2 > 0)
            d1 = (d2 @ net[2].T) * (h1 > 0)
            grads = [xb.T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0), h2.T @ d3, d3.sum(0)]
            step += 1
            for k, g in enumerate(grads):
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                net[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
    return net


def score(net, x, y):
    pred = forward(net, x)[2] > 0
    truth = y > 0.5
    tp = np.sum(pred & truth)
    p = tp / max(1, pred.sum())                  # precision
    r = tp / max(1, truth.sum())                 # recall
    f = 2 * tp / max(1, pred.sum() + truth.sum())  # F1
    return np.array([p, r, f])


def experiment(seed):
    rng = np.random.default_rng(seed)
    data = [make_data(rng, 3000, rng.dirichlet([0.3] * 4)) for _ in range(CLIENTS)]  # non-IID
    test = make_data(rng, 20000, np.full(4, 0.25))
    init = model(rng)

    glob, history = init, []
    for rnd in range(ROUNDS):
        states = [train(glob, x, y, LOCAL_EPOCHS, rng) for x, y in data]
        glob = [np.mean(layer, axis=0) for layer in zip(*states)]
        history.append(score(glob, *test)[2])

    local = np.mean([score(train(init, x, y, ROUNDS * LOCAL_EPOCHS, rng), *test)
                     for x, y in data], axis=0)
    central = score(train(init, np.concatenate([d[0] for d in data]),
                          np.concatenate([d[1] for d in data]), ROUNDS * LOCAL_EPOCHS, rng), *test)
    size = sum(p.size * 4 for p in init)
    res = [("fedavg", *score(glob, *test)), ("local_only", *local), ("centralised", *central)]
    return res, history, size * 2 * CLIENTS * ROUNDS / 1e6


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    quick = ap.parse_args().quick
    if quick:
        ROUNDS = 3
    print("Training on CPU with NumPy")
    out = Path("results_quick" if quick else "results"); out.mkdir(exist_ok=True)
    rows, hist = [], []
    for seed in range(2 if quick else 5):
        res, h, mb = experiment(seed)
        rows += [{"seed": seed, "method": m, "precision": p, "recall": r, "f1": f} for m, p, r, f in res]
        hist.append(h); print("seed", seed, "done")
    df = pd.DataFrame(rows); df.to_csv(out / "fl_runs.csv", index=False)
    pd.DataFrame(hist).T.to_csv(out / "fl_convergence_f1.csv", index_label="round")
    print(df.groupby("method")[["precision", "recall", "f1"]].agg(["mean", "std"]).round(4))
    print(f"FedAvg model traffic per experiment: {mb:.1f} MB")
