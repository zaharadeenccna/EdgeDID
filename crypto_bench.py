"""Measures real ECDSA P-256 sign/verify times on this computer."""
import json, os, platform, time
from pathlib import Path
import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec

OUT = Path("results/crypto_bench.json")


def bench(n=3000):
    key = ec.generate_private_key(ec.SECP256R1())
    pub, alg = key.public_key(), ec.ECDSA(hashes.SHA256())
    sign, verify = [], []
    for _ in range(n):
        msg = os.urandom(236)
        t0 = time.perf_counter_ns(); sig = key.sign(msg, alg)
        t1 = time.perf_counter_ns(); pub.verify(sig, msg, alg)
        t2 = time.perf_counter_ns()
        sign.append((t1 - t0) / 1e6); verify.append((t2 - t1) / 1e6)
    res = {"machine": platform.processor() or platform.machine(), "n": n,
           "sign_ms": float(np.median(sign)), "verify_ms": float(np.median(verify)),
           "sign_p95_ms": float(np.percentile(sign, 95)),
           "verify_p95_ms": float(np.percentile(verify, 95))}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    print(bench())
