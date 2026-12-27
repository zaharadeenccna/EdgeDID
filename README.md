# EdgeDID: V2I authentication and revocation simulation

Code for the study "Edge-Cached Decentralized Identifiers for Vehicle-to-Infrastructure
Authentication and Revocation: A Comparative Simulation Study".

Run on Windows with Python 3.14.11. Runs on the CPU; no GPU is needed.

## Setup
    python -m venv .venv
    .venv\Scripts\activate          (Linux: source .venv/bin/activate)
    pip install -r requirements.txt

## Run, in this order
    python -m unittest -v test_protocol    security tests of the protocol
    python run_experiments.py              network experiment
    python sensitivity.py                  sensitivity analysis (after run_experiments.py)
    python veremi_fl.py                    misbehaviour detection (downloads VeReMi)

run_experiments.py times cryptography on the machine it runs on, so latency values
vary between computers. The times used in the paper are in results/config_used.json.
Re-running it overwrites the files in results/, so keep a copy of the originals.

## Files
    config.py            simulation assumptions
    crypto_bench.py      ECDSA P-256 timing
    protocol.py          authentication protocol
    test_protocol.py     protocol tests
    sim.py               mobility, radio, RSU and revocation model
    run_experiments.py   repetitions, confidence intervals, paired tests
    sensitivity.py       one-parameter-at-a-time analysis
    fl_numpy2.py         neural network functions used by veremi_fl.py
    veremi_fl.py         federated, local-only and centralised training
    results/             outputs reported in the paper

## Dataset
Original VeReMi (van der Heijden et al., 2018): https://github.com/VeReMi-dataset/VeReMi
The dataset is not included in this repository.
