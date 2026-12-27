"""Discrete-event simulation of V2I authentication and revocation.

All schemes are run on the SAME mobility trace and the SAME random radio draws
(common random numbers), so differences come from the schemes themselves.
"""
import numpy as np
from config import Config

SCHEMES = ("edgedid", "did_nocache", "pki_periodic_crl", "pki_push_crl")


def mobility(cfg, n, rng):
    """Vehicle positions (time, vehicle, xy) on a Manhattan grid."""
    g = int(cfg.area_m // cfg.block_m)
    node = rng.integers(0, g + 1, (n, 2))
    dirs = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    speed = rng.uniform(*cfg.speed_kmh, n) / 3.6

    def turn(node_i):
        ok = [d for d in dirs if np.all((node_i + d >= 0) & (node_i + d <= g))]
        return ok[rng.integers(len(ok))]

    head = np.array([turn(x) for x in node])
    done = rng.uniform(0, cfg.block_m, n)
    pos = np.zeros((cfg.sim_time_s, n, 2))
    for t in range(cfg.sim_time_s):
        done += speed
        for i in np.where(done >= cfg.block_m)[0]:
            node[i] += head[i]
            head[i] = turn(node[i])
            done[i] -= cfg.block_m
        pos[t] = node * cfg.block_m + head * done[:, None]
    return pos


def workload(cfg, n, seed):
    """Authentication events and revocations, shared by all schemes."""
    rng = np.random.default_rng(seed)
    pos = mobility(cfg, n, rng)
    g = int(cfg.area_m // cfg.block_m) + 1
    cell = np.rint(pos / cfg.block_m).astype(int)
    rsu = cell[..., 0] * g + cell[..., 1]
    offset = rng.uniform(0, 1, n)
    phase = rng.integers(0, cfg.pseudonym_life_s, n)
    events, last_rsu, last_t = [], np.full(n, -1), np.full(n, -10**9)
    for t in range(cfg.sim_time_s):
        dist = np.linalg.norm(pos[t] - cell[t] * cfg.block_m, axis=1)
        due = np.where((rsu[t] != last_rsu) | (t - last_t >= cfg.reauth_s))[0]
        for i in due:
            if dist[i] > cfg.range_m:
                continue
            near = int((np.linalg.norm(pos[t] - pos[t, i], axis=1) <= cfg.range_m).sum()) - 1
            events.append((t + offset[i], int(i), int(rsu[t, i]), dist[i], near,
                           int((t + phase[i]) // cfg.pseudonym_life_s)))
            last_rsu[i], last_t[i] = rsu[t, i], t
    events.sort()
    k = max(1, round(cfg.revoke_fraction * n))
    revoked = dict(zip(rng.choice(n, k, replace=False).tolist(),
                       rng.uniform(0.2, 0.8, k) * cfg.sim_time_s))
    return events, revoked, g * g


def revocation_arrival(cfg, scheme, t_req, n_rsu, rng):
    """Time (s) at which each RSU learns about a revocation requested at t_req."""
    back = rng.uniform(*cfg.backhaul_ms, n_rsu) / 1000
    up = rng.uniform(*cfg.backhaul_ms) / 1000
    if scheme.startswith("pki"):
        issued = t_req + up + cfg.ca_processing_ms / 1000
        if scheme == "pki_push_crl":
            return issued + back
        phase = rng.uniform(0, cfg.crl_period_s, n_rsu)      # RSU polling offsets
        polls = np.ceil((issued - phase) / cfg.crl_period_s) * cfg.crl_period_s + phase
        return polls + 2 * back
    # Ledger: order (block timeout + Raft majority), commit, deliver to peers
    rtt = np.sort(rng.uniform(*cfg.orderer_rtt_ms, cfg.orderers - 1)) / 1000
    majority_ack = rtt[cfg.orderers // 2 - 1]            # leader counts as one vote
    return t_req + up + cfg.batch_timeout_s + majority_ack + cfg.commit_ms / 1000 + back


def run(cfg: Config, crypto, scheme, work, seed):
    events, revoked, n_rsu = work
    rng = np.random.default_rng(10_000 + seed)
    m = len(events)
    u_loss = rng.uniform(size=(m, 2, cfg.max_tries))     # same draws for every scheme
    u_mac = rng.exponential(size=(m, 2, cfg.max_tries))
    u_cpu = rng.lognormal(0, 0.10, size=(m, 2))
    u_back = rng.uniform(*cfg.backhaul_ms, m)
    known = {v: revocation_arrival(cfg, scheme, t, n_rsu, np.random.default_rng([seed, v]))
             for v, t in revoked.items()}
    pki = scheme.startswith("pki")
    cache, free_at = [set() for _ in range(n_rsu)], np.zeros(n_rsu)
    lat, bytes_, sent, failed, hits, looked = [], [], 0, 0, 0, 0
    exposed, after_revocation = 0, 0

    def radio(j, leg, nbytes, dist, near):
        airtime = 40e-6 + nbytes * 8 / cfg.bitrate_bps
        busy = min(0.8, near * cfg.bsm_hz * (40e-6 + cfg.bsm_bytes * 8 / cfg.bitrate_bps))
        p = cfg.base_loss + cfg.edge_loss * (dist / cfg.range_m) ** 2 + 0.3 * busy
        delay = 0.0
        for k in range(cfg.max_tries):
            delay += airtime + u_mac[j, leg, k] * 0.0002 / (1 - busy)
            if u_loss[j, leg, k] >= p:
                return delay, True
            delay += cfg.retry_ms / 1000
        return delay, False

    for j, (t, v, r, dist, near, epoch) in enumerate(events):
        is_revoked = v in revoked and t >= revoked[v]
        sent += 1
        size = cfg.msg_bytes + (cfg.pki_req_overhead if pki else cfg.did_req_overhead)
        sign = crypto["sign_ms"] * cfg.obu_slowdown * u_cpu[j, 0] / 1000
        up, ok = radio(j, 0, size, dist, near)
        if not ok:
            failed += not is_revoked
            continue
        arrive = t + sign + up
        known_bad = v in revoked and arrive >= known[v][r]
        key = (v, epoch)
        service, verifies = 0.0, 1
        if not known_bad:
            looked += 1
            hit = key in cache[r] and scheme != "did_nocache"
            hits += hit
            if not hit:
                if pki:
                    verifies = 2                               # certificate + message
                elif scheme == "edgedid":
                    service += cfg.local_peer_ms / 1000
                else:
                    service += 2 * u_back[j] / 1000 + cfg.local_peer_ms / 1000
                cache[r].add(key)
            service += verifies * crypto["verify_ms"] * cfg.rsu_slowdown * u_cpu[j, 1] / 1000
        # one CPU queue per RSU; a remote ledger wait does not block the CPU
        cpu = verifies * crypto["verify_ms"] * cfg.rsu_slowdown * u_cpu[j, 1] / 1000 if not known_bad else 0
        start = max(arrive, free_at[r])
        free_at[r] = start + cpu
        down, ok = radio(j, 1, cfg.response_bytes, dist, near)
        if is_revoked:
            after_revocation += 1
            exposed += not known_bad               # revoked vehicle was accepted
            continue
        if not ok:
            failed += 1
            continue
        lat.append((start - t + service + down) * 1000)
        bytes_.append(size + cfg.response_bytes)

    prop = [known[v].max() - t for v, t in revoked.items()]
    lat = np.array(lat)
    return {"scheme": scheme, "auth_mean_ms": lat.mean(), "auth_p95_ms": np.percentile(lat, 95),
            "success_rate": len(lat) / max(1, len(lat) + failed),
            "bytes_per_auth": float(np.mean(bytes_)), "cache_hit_rate": hits / max(1, looked),
            "revocation_all_rsus_s": float(np.mean(prop)),
            "revoked_accept_rate": exposed / max(1, after_revocation), "events": sent}
