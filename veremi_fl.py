"""Federated misbehaviour detection on the public VeReMi dataset (van der Heijden
et al., 2018), low- and medium-density runs. NumPy only.  Run: python veremi_fl.py
The first run downloads 150 files (a few hundred MB) into data/veremi."""
import io, json, re, tarfile, time, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from fl_numpy2 import forward, train, score

BASE = "https://github.com/VeReMi-dataset/VeReMi/"
CACHE = Path("data/veremi")
CLIENTS, ROUNDS, SEEDS, PER_RUN = 16, 30, range(5), 3000
ATTACKS = {1: "constant position", 2: "constant offset", 4: "random position",
           8: "random offset", 16: "eventual stop"}
N_FEATURES = 8


def fetch(url, path):
    for attempt in range(4):
        try:
            if not path.exists():
                data = urllib.request.urlopen(url, timeout=120).read()
                path.write_bytes(data)
            return path
        except Exception:
            if attempt == 3:
                raise
            time.sleep(5)


def run_list():
    CACHE.mkdir(parents=True, exist_ok=True)
    page = fetch(BASE + "releases/expanded_assets/v1.0", CACHE / "assets.html").read_text(encoding="utf-8")
    names = sorted(set(re.findall(r"releases/download/v1\.0/[^\"]+\.tgz", page)))
    assert len(names) == 225, f"expected 225 runs, found {len(names)}"
    # Index order: 45 runs per attack; within them 15 low, 15 medium, 15 high density
    return [(i, n) for i, n in enumerate(names) if i % 45 < 30]


def features(path):
    """One row per received beacon. Only information the receiver really has."""
    truth, logs = {}, []
    with tarfile.open(path, "r:gz") as tar:
        for m in tar:
            if m.name.endswith("GroundTruthJSONlog.json"):
                for line in tar.extractfile(m):
                    j = json.loads(line)
                    truth[j["messageID"]] = j["attackerType"]
            elif re.search(r"/JSONlog-", m.name):
                logs.append([json.loads(line) for line in tar.extractfile(m) if line.strip()])
    X, kind = [], []
    for log in logs:
        me, last = None, {}
        for j in log:
            if j["type"] == 2:                      # receiver's own GPS
                me = np.array(j["pos"][:2])
                continue
            if j["type"] != 3 or me is None or j["messageID"] not in truth:
                continue
            pos, vel = np.array(j["pos"][:2]), np.array(j["spd"][:2])
            speed = np.linalg.norm(vel)
            dist = np.linalg.norm(pos - me)
            rssi = np.log10(j["RSSI"] + 1e-15)
            prev = last.get(j["sender"])
            if prev is None:
                dt = moved = gap = 0.0
                first = 1.0
            else:
                dt = j["sendTime"] - prev[0]
                moved = np.linalg.norm(pos - prev[1])
                gap = np.linalg.norm(pos - (prev[1] + prev[2] * dt))
                first = 0.0
            last[j["sender"]] = (j["sendTime"], pos, vel)
            X.append([speed / 30, np.log1p(dist) / 7, rssi / 10, (rssi + 2 * np.log10(dist + 1)) / 5,
                      np.log1p(moved) / 5, np.log1p(gap) / 5, min(dt, 10) / 10, first])
            kind.append(truth[j["messageID"]])
    return np.array(X, np.float32), np.array(kind, np.int16)


def load():
    out = []
    runs = run_list()
    for count, (i, name) in enumerate(runs, 1):
        npz = CACHE / f"run{i:03d}.npz"
        if not npz.exists():
            tgz = fetch(BASE + name, CACHE / f"run{i:03d}.tgz")
            X, kind = features(tgz)
            keep = np.random.default_rng(i).permutation(len(X))[:PER_RUN]
            np.savez_compressed(npz, X=X[keep], kind=kind[keep])
        d = np.load(npz)
        attack = i // 45
        out.append((attack, i % 5 == 4, d["X"], d["kind"]))   # 5th repetition = test
        if count % 10 == 0:
            print(f"prepared {count}/{len(runs)} runs", flush=True)
    return out


def init_model(rng):
    net = []
    for i, o in [(N_FEATURES, 64), (64, 32), (32, 1)]:
        lim = 1 / np.sqrt(i)
        net += [rng.uniform(-lim, lim, (i, o)).astype(np.float32),
                rng.uniform(-lim, lim, o).astype(np.float32)]
    return net


def main():
    runs = load()
    train_runs = [r for r in runs if not r[1]]
    Xte = np.concatenate([r[2] for r in runs if r[1]])
    kte = np.concatenate([r[3] for r in runs if r[1]])
    yte = (kte > 0).astype(np.float32)
    print(f"test messages: {len(yte)}, attacker share: {yte.mean():.3f}")
    rows, hist = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        # non-IID: runs ordered by attack type, then cut into 16 client shards
        order = sorted(range(len(train_runs)), key=lambda i: (train_runs[i][0], rng.random()))
        data = []
        for shard in np.array_split(order, CLIENTS):
            X = np.concatenate([train_runs[i][2] for i in shard])
            k = np.concatenate([train_runs[i][3] for i in shard])
            data.append((X, (k > 0).astype(np.float32)))
        sizes = np.array([len(d[1]) for d in data], float)
        init = init_model(rng)

        glob, history = init, []
        for _ in range(ROUNDS):
            states = [train(glob, x, y, 1, rng) for x, y in data]
            glob = [np.average(np.stack(layer), axis=0, weights=sizes).astype(np.float32)
                    for layer in zip(*states)]
            history.append(score(glob, Xte, yte)[2])
        hist.append(history)

        def evaluate(method, nets):
            res = np.mean([score(n, Xte, yte) for n in nets], axis=0)
            row = {"seed": seed, "method": method, "precision": res[0], "recall": res[1], "f1": res[2]}
            for code, label in ATTACKS.items():
                row["recall " + label] = np.mean([(forward(n, Xte[kte == code])[2] > 0).mean() for n in nets])
            rows.append(row)

        evaluate("fedavg", [glob])
        evaluate("local_only", [train(init, x, y, ROUNDS, rng) for x, y in data])
        evaluate("centralised", [train(init, np.concatenate([d[0] for d in data]),
                                       np.concatenate([d[1] for d in data]), ROUNDS, rng)])
        print("seed", seed, "done", flush=True)

    Path("results").mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv("results/veremi_fl_runs.csv", index=False)
    pd.DataFrame(hist).T.to_csv("results/veremi_fl_convergence.csv", index_label="round")
    summary = df.drop(columns="seed").groupby("method").agg(["mean", "std"]).T
    summary.to_csv("results/veremi_fl_summary.csv")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
