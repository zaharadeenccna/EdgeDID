"""Changes one assumption at a time (500 vehicles, 10 seeds).
Uses the SAME measured crypto times as your main run.  Run: python sensitivity.py"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from config import Config
from sim import SCHEMES, run, workload

SWEEPS = {
    "batch_timeout_s": [0.5, 1.0, 2.0, 4.0],
    "crl_period_s": [5.0, 15.0, 30.0, 60.0, 120.0],
    "pseudonym_life_s": [10, 30, 60, 300],
    "compute_slowdown_factor": [0.5, 1.0, 2.0, 4.0],   # multiplies OBU 5x and RSU 2x
}
METRICS = ["auth_mean_ms", "auth_p95_ms", "cache_hit_rate",
           "revocation_all_rsus_s", "revoked_accept_rate"]

crypto = json.load(open("results/config_used.json"))["crypto"]
rows, works = [], {}
for name, values in SWEEPS.items():
    for value in values:
        cfg = Config()
        if name == "compute_slowdown_factor":
            cfg.obu_slowdown *= value
            cfg.rsu_slowdown *= value
        else:
            setattr(cfg, name, value)
        for seed in cfg.seeds:
            key = (seed, cfg.pseudonym_life_s)
            if key not in works:
                works[key] = workload(cfg, 500, seed)
            for s in SCHEMES:
                r = run(cfg, crypto, s, works[key], seed)
                rows.append({"parameter": name, "value": value, "seed": seed, "scheme": s,
                             **{m: r[m] for m in METRICS}})
        print(name, "=", value, "done")

raw = pd.DataFrame(rows)
raw.to_csv("results/sensitivity_runs.csv", index=False)
g = raw.groupby(["parameter", "value", "scheme"])[METRICS]
g.agg(["mean", "std"]).to_csv("results/sensitivity_summary.csv")

panels = [("batch_timeout_s", "revocation_all_rsus_s", "Batch timeout (s)", "Revocation time (s)"),
          ("crl_period_s", "revoked_accept_rate", "List period (s)", "Revoked requests accepted"),
          ("pseudonym_life_s", "auth_mean_ms", "Pseudonym lifetime (s)", "Mean latency (ms)"),
          ("compute_slowdown_factor", "auth_mean_ms", "Compute slowdown factor", "Mean latency (ms)")]
fig, axes = plt.subplots(2, 2, figsize=(8, 6))
for ax, (p, m, xl, yl), tag in zip(axes.flat, panels, "abcd"):
    for s, mk in zip(SCHEMES, "os^d"):
        d = raw[(raw.parameter == p) & (raw.scheme == s)].groupby("value")[m].mean()
        ax.plot(d.index, d.values, marker=mk, label=s)
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(f"({tag})"); ax.grid(alpha=.3)
axes[0, 0].legend(fontsize=7)
fig.tight_layout(); fig.savefig("results/sensitivity.png", dpi=300)
print("Saved results/sensitivity_summary.csv and results/sensitivity.png")
