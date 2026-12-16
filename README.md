# `ocs-optics-sim`

[![CI](https://github.com/paulofilip3/ocs-optics-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/paulofilip3/ocs-optics-sim/actions/workflows/ci.yml)
[![Pages](https://github.com/paulofilip3/ocs-optics-sim/actions/workflows/pages.yml/badge.svg)](https://paulofilip3.github.io/ocs-optics-sim/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

**An open-source physical-layer optical-budget, Monte Carlo fault-recovery, MILP topology optimization, and 3-year TCO co-simulator for AI datacenter clusters with Optical Circuit Switches (OCS).**

👉 **Interactive Web Simulator & Benchmark Explorer:** [https://paulofilip3.github.io/ocs-optics-sim/](https://paulofilip3.github.io/ocs-optics-sim/)

---

## Why This Exists

Recent AI networking research (*TopoOpt*, *Flux* [`arXiv:2609.25949`], *Workload-Static OCS* [`arXiv:2611.05104`]) treats Optical Circuit Switches as **idealized, lossless, fault-free crossbars**. Meanwhile, vendor spreadsheets run static averages that ignore distributed-training checkpoint rollbacks, correlated rack failures, and port-level insertion-loss heterogeneity.

`ocs-optics-sim` closes that gap across three layers:

1. **Physical Optical Link-Budget Engine (`optical_budget.py`):** Exact dB accounting (fiber attenuation, chromatic dispersion/TDECQ penalty, MPO connectors, multi-hop OCS IL + PDL + uniformity, EOL aging) across **800G / 1.6T / 3.2T** transceivers (GaAs VCSEL, InP CW + SiPh, InP EML, Coherent ZR+) and SMF / MMF / Hollow-Core Fiber (HC-NANF). Automatically detects **insertion-loss cliffs** and selects minimum-cost compliant optics.
2. **Vectorized Monte Carlo Fault & Checkpoint Simulator (`monte_carlo.py`):** Models independent GPU faults, correlated rack/ToR faults, 2× vs. 1× transceiver exposure, solid-state **Digital Liquid Crystal (DLC)** vs. mechanical **3D-MEMS** vs. electrical spine failures, **Young-Daly** checkpointing & rollback waste, **Erlang-B** optical warm-spare pools, and multi-tenant workload re-partitioning fragmentation with **exact additive loss conservation**.
3. **Optical-Budget-Constrained MILP Topology Optimizer (`topology_optimizer.py`):** Quantifies the **"Lossless-Crossbar Illusion"** using SciPy HiGHS MILP + 2-opt port-bank assignment—eliminating physical link-closure violations while retaining **96.5–99.9%** of lossless AI traffic demand and cutting hidden transceiver upgrade costs by **50–100%**.

---

## Key Headline Results (32,768 GPUs @ 1.6T, 0.5 km SMF, 3-Year Horizon, 1 Upgrade Cycle)

| Spine Architecture | Auto-Selected Optic | Path Loss (dB) | Network Power | 3-Yr Network TCO | Mean Goodput (P05–P95) | Net Economic Value |
|---|---|---:|---:|---:|---:|---:|
| **DLC OCS 320×320** (Solid-State) | 1.6T-2xFR4 (InP EML) | 6.29 dB | **1.04 MW** | **$121.7M** | **92.41%** (92.33–92.49%) | **$1,867.8M** |
| **3D-MEMS OCS 320×320** | 1.6T-2xFR4 (InP EML) | 5.54 dB | **1.04 MW** | **$124.2M** | **92.41%** (92.33–92.49%) | **$1,865.1M** |
| **Electrical Packet Spine** (102.4T) | 1.6T-DR8 (InP CW+SiPh) | 2.52 dB | 2.99 MW | $280.5M | 90.81% (90.58–91.00%) | $1,674.6M |

- **65% lower network power** (1.04 MW vs. 2.99 MW) and **57% lower 3-year network TCO** ($121.7M vs. $280.5M)—even *after* the OCS forces an automatic upgrade from 1.6T-DR8 SiPh to higher-budget **1.6T-2xFR4 InP EML** transceivers.
- **+$193.2M net 3-year economic advantage** per 32k-GPU cluster driven by eliminated spine-side optics, rate-transparent upgrades, optical warm-spare failover, and reduced multi-tenant fragmentation.
- **Physics-Aware MILP vs. Lossless Routing:** At 3.6 dB mean IL ($\sigma = 0.55$ dB), naive lossless scheduling breaks **20% of allocated optical circuits** ($1.54M hidden upgrade tax); our port-matched hybrid MILP retains **99.0% demand** with **0 violations** and **83.3% lower upgrade CapEx** ($0.26M).

---

## Quickstart & Reproducibility

```bash
git clone https://github.com/paulofilip3/ocs-optics-sim.git
cd ocs-optics-sim
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Verify all physical-law, Monte Carlo conservation, and MILP tests
pytest -v

# Run baseline 32k-GPU comparison
ocs-sim --config configs/baseline_cluster.json

# Regenerate all sensitivity sweeps, warm-spare curves & MILP benchmarks for the web showcase
ocs-sim --config configs/baseline_cluster.json --export-benchmarks docs/data/benchmarks.json
```

See [`METHODOLOGY.md`](./METHODOLOGY.md) for full equations, assumptions, and OCP OCS alignment.

## License

MIT License — see [`LICENSE`](./LICENSE). All hardware defaults reflect public IEEE 802.3 / OCP ranges and are designed to be overridden with user-supplied JSON configs.
