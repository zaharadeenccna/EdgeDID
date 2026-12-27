"""python run_experiments.py          full experiment
   python run_experiments.py --quick  one-minute smoke test (not for the paper)"""
import argparse, json
from dataclasses import asdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from config import Config
from crypto_bench import bench
from sim import SCHEMES, run, workload

METRICS = ["auth_mean_ms", "auth_p95_ms", "success_rate", "bytes_per_auth",
           "cache_hit_rate", "revocation_all_rsus_s", "revoked_accept_rate"]


def holm(p):
    order, out, worst = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, min(1.0, (len(p) - rank) * p[i]))
        out[i] = worst
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    quick = ap.parse_args().quick
    cfg = Config()
    if quick:
        cfg.densities, cfg.seeds, cfg.sim_time_s = (50, 200), (0, 1, 2), 200
    out = Path("results_quick" if quick else "results")
    out.mkdir(exist_ok=True)
    crypto = bench()
    (out / "config_used.json").write_text(json.dumps({**asdict(cfg), "crypto": crypto}, indent=2))

    rows = []
    for n in cfg.densities:
        for seed in cfg.seeds:
            work = workload(cfg, n, seed)
            rows += [{"vehicles": n, "seed": seed, **run(cfg, crypto, s, work, seed)} for s in SCHEMES]
        print(f"done: {n} vehicles")
    raw = pd.DataFrame(rows)
    raw.to_csv(out / "raw_runs.csv", index=False)

    summary = []
    for (n, s), g in raw.groupby(["vehicles", "scheme"]):
        for met in METRICS:
            x = g[met].to_numpy()
            half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
            summary.append((n, s, met, x.mean(), x.std(ddof=1), x.mean() - half, x.mean() + half))
    pd.DataFrame(summary, columns=["vehicles", "scheme", "metric", "mean", "sd", "ci95_low",
                                   "ci95_high"]).to_csv(out / "summary.csv", index=False)

    tests = []
    for n, g in raw.groupby("vehicles"):
        for met in ["auth_mean_ms", "revocation_all_rsus_s", "revoked_accept_rate"]:
            piv = g.pivot(index="seed", columns="scheme", values=met)
            for other in SCHEMES[1:]:
                d = piv["edgedid"] - piv[other]
                p = 1.0 if np.allclose(d, 0) else stats.ttest_rel(piv["edgedid"], piv[other]).pvalue
                tests.append({"vehicles": n, "metric": met, "baseline": other,
                              "mean_difference": d.mean(), "p": p})
    tests = pd.DataFrame(tests)
    tests["p_holm"] = holm(tests["p"].to_numpy())
    tests.to_csv(out / "paired_tests.csv", index=False)

    for met, label in [("auth_mean_ms", "Mean authentication latency (ms)"),
                       ("revocation_all_rsus_s", "Revocation reaches all RSUs (s)"),
                       ("revoked_accept_rate", "Revoked requests wrongly accepted"),
                       ("bytes_per_auth", "Bytes per authentication")]:
        plt.figure(figsize=(6, 4))
        for s, marker in zip(SCHEMES, "os^d"):
            g = raw[raw.scheme == s].groupby("vehicles")[met]
            plt.errorbar(g.mean().index, g.mean(), yerr=g.sem() * stats.t.ppf(0.975, len(cfg.seeds) - 1),
                         marker=marker, capsize=3, label=s)
        plt.xlabel("Number of vehicles"); plt.ylabel(label); plt.legend(); plt.grid(alpha=.3)
        plt.tight_layout(); plt.savefig(out / f"{met}.png", dpi=300); plt.close()

    print(raw.groupby("scheme")[METRICS].mean().T.round(3).to_string())
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
