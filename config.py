"""Every assumption of the simulation lives here. Report these values in the paper."""
from dataclasses import dataclass


@dataclass
class Config:
    # Mobility: Manhattan grid, RSU at every intersection
    area_m: float = 4000.0
    block_m: float = 500.0
    speed_kmh: tuple = (20.0, 80.0)
    sim_time_s: int = 500
    densities: tuple = (50, 100, 200, 300, 400, 500)
    seeds: tuple = tuple(range(10))

    # Authentication workload
    reauth_s: int = 5                  # periodic re-authentication
    pseudonym_life_s: int = 60         # pseudonym change -> RSU cache miss
    msg_bytes: int = 200

    # Simplified IEEE 802.11p radio (an abstraction, not a PHY model)
    bitrate_bps: float = 6e6
    range_m: float = 360.0             # covers the centre of a 500 m block
    bsm_hz: float = 10.0
    bsm_bytes: int = 300
    base_loss: float = 0.01
    edge_loss: float = 0.10            # extra loss at the edge of range
    retry_ms: float = 10.0
    max_tries: int = 4

    # Compute: slowdown relative to YOUR computer. Assumptions, so measure on
    # embedded boards (e.g. Raspberry Pi, Jetson) and replace.
    obu_slowdown: float = 5.0
    rsu_slowdown: float = 2.0

    # Network and ledger
    local_peer_ms: float = 1.5         # query of the peer co-located with the RSU
    backhaul_ms: tuple = (5.0, 15.0)   # one-way RSU <-> data centre
    orderers: int = 5                  # Raft ordering nodes
    orderer_rtt_ms: tuple = (2.0, 10.0)
    batch_timeout_s: float = 2.0
    commit_ms: float = 50.0            # block validation + commit. Calibrate on Fabric

    # PKI baseline
    crl_period_s: float = 60.0
    ca_processing_ms: float = 20.0

    # Revocation experiment
    revoke_fraction: float = 0.05

    # Message sizes in bytes. P-256 signature = 64, compressed public key = 33
    did_req_overhead: int = 16 + 8 + 8 + 4 + 64          # DID, T, N, RSU id, signature
    pki_req_overhead: int = 8 + 8 + 4 + 64 + 162         # ... plus certificate (assumed)
    response_bytes: int = 80
