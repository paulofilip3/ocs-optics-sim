# `ocs-optics-sim` — Physical-Layer Optical Circuit Switch (OCS) Simulator for AI Datacenters

[![CI](https://github.com/paulofilip3/ocs-optics-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/paulofilip3/ocs-optics-sim/actions/workflows/ci.yml)
[![Pages](https://github.com/paulofilip3/ocs-optics-sim/actions/workflows/pages.yml/badge.svg)](https://paulofilip3.github.io/ocs-optics-sim/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

**Open-source physical-layer optical link-budget, vectorized Monte Carlo fault-recovery, MILP optical-budget-constrained topology optimization, and 3-year TCO co-simulator for hyperscale AI clusters using Digital Liquid Crystal (DLC) OCS, 3D-MEMS OCS, and Electrical Packet Spines.**

👉 **Try the Live Interactive Simulator & Benchmark Explorer:** [https://paulofilip3.github.io/ocs-optics-sim/](https://paulofilip3.github.io/ocs-optics-sim/)

---

## Key Novel Findings (TL;DR)

1. **The "Lossless-Crossbar Illusion" on Frontier AI Traces (Dense 3D LLM, DeepSeek-V3 MoE, 5T MoE Decode):**
   - Recent OCS scheduling papers (*TopoOpt*, *Flux* [`arXiv:2609.25949`], *Workload-Static OCS* [`arXiv:2611.05104`]) assume lossless optical crossbars. Under realistic OCS port insertion-loss spread ($\mu_{\text{IL}} = 3.6\text{ dB}, \sigma = 0.55\text{ dB}$) and warehouse cabling, naive lossless routing **breaks 16.7%–20.0% of allocated optical circuits** (dropping effective throughput to 80–93% or adding **$1.28M–$1.54M** in hidden transceiver upgrade tax per 20-pod fabric).
   - Our **2-opt port-bank assignment + optical-budget-constrained HiGHS MILP** achieves **0 broken circuits**, **96.4%–100.0% collective throughput**, and **up to 100% upgrade CapEx savings**.
2. **The "InP EML Pull-Through Paradox":**
   - Adding a 320×320 DLC OCS (~3.0 dB IL) breaks 1.6T-DR8 SiPh link closure and forces an upgrade to extended-budget **1.6T-2xFR4 / LR8 InP EML** transceivers. Even *after* paying for higher-ASP InP optics, eliminating spine-side transceivers and surviving line-rate upgrades (800G → 1.6T → 3.2T) cuts **3-year network TCO by 56.6% ($121.7M vs. $280.5M)** and **network power by 65.2% (1.04 vs. 2.99 MW)**.
3. **Sharp Optical Warm-Spare Optimum (~0.5% of Racks):**
   - Coupling exact recursive **Erlang-B** spare-rack blocking with **Young-Daly** distributed-training checkpoint rollbacks reveals a tight optimum at **0.5% warm-spare racks** (`93.17%` goodput, `+$209.5M` 3-year net economic value vs. EPS on 32,768 GPUs). Over-provisioning to 5% spares destroys ~$88M in idle GPU capacity.
4. **v2.0 ML Breakthrough — Zero-Violation Edge-GNN Real-Time OCS Controller (`ml_gnn_controller.py`):**
   - Trained in JAX via imitation learning on exact HiGHS MILP solutions over 20-pod optical graphs (`19,748` params, saved in [`models/edge_gnn_v2.npz`](./models/edge_gnn_v2.npz)) with a hard $O(E \log E)$ optical-closure feasibility projection.
   - Achieves **97.24% held-out MILP optimality** with **0 optical violations** in **0.55 ms**, and generalizes **zero-shot up to 96 pods (4,560 candidate edges) in 3.66 ms** (`5.5×` faster than HiGHS MILP, **98.91% optimality**, 0 violations — comfortably inside the `<10 ms` DLC OCS real-time switching envelope).
5. **v2.0 ML Breakthrough — Temporal 1D-CNN + Self-Attention DOM Telemetry Proactive Failover (`ml_predictive_failover.py`):**
   - Trained in JAX on realistic 5-channel 24-hour optical transceiver DOM telemetry (`laser_bias_ma`, `tx_power_dbm`, `rx_power_dbm`, `case_temp_c`, `pre_fec_ber`) with hard-negative rack thermal transients (`5,641` params, saved in [`models/dom_hazard_v2.npz`](./models/dom_hazard_v2.npz), strict 80/20 split with zero leakage).
   - Achieves **0.9449 held-out AUROC**, **98.78% Precision**, **79.80% Recall**, and **0.56% FPR** (4.5× lower false-alarm rate than static DOM threshold rules). Coupled into the 32,768-GPU synchronous training economic model, it adds **+$27.77M** in 3-year net value (`+1.29 pts` goodput) — **8.2×** more value than static threshold alarms (`+$3.38M`).

---

## v2.0 Production JAX ML Benchmarks

### Edge-GNN Zero-Shot Scale Generalization (Trained on 20-Pod Graphs Only)

| Cluster Scale | Candidate Optical Edges | Edge-GNN Latency | Exact MILP Latency | Speedup | GNN Optimality vs. MILP | GNN Optical Violations |
|---:|---:|---:|---:|---:|---:|---:|
| **20 pods** | 190 | **0.65 ms** | 3.46 ms | 5.3× | **99.20%** | **0** |
| **40 pods** | 780 | **1.28 ms** | 6.79 ms | 5.3× | **96.39%** | **0** |
| **64 pods** | 2,016 | **2.13 ms** | 15.66 ms | 7.4× | **93.01%** | **0** |
| **96 pods** | 4,560 | **3.66 ms** | 20.11 ms | 5.5× | **98.91%** | **0** |

### DOM Telemetry Hazard Model vs. Static Alarms (32,768-GPU 3-Year Cluster Economics)

| Failover Strategy | Held-Out AUROC | Precision | Recall | FPR | Cluster Goodput | 3-Yr Net Value Added |
|---|---:|---:|---:|---:|---:|---:|
| Reactive DLC OCS (Baseline) | — | — | — | — | 92.41% | $0.00M |
| Static DOM Threshold Rule | — | 94.7% | 79.8% | 2.52% | 92.57% | +$3.38M |
| **Temporal 1D-CNN + Self-Attention (thr=0.92)** | **0.9449** | **98.8%** | **79.8%** | **0.56%** | **93.70%** | **+$27.77M (8.2×)** |

---

## Frontier AI Workload Trace Benchmarks (`3.6 dB mean IL, σ = 0.55 dB, 1.6T-2xFR4 base`)

| Frontier AI Workload Trace | *Flux*-Style Lossless Broken Circuits | Un-Upgraded Throughput | Hidden Upgrade Tax | **Our Strict MILP (0 Broken)** | **CapEx Saved** |
|---|---:|---:|---:|---:|---:|
| **Dense Frontier LLM Training** (3D Parallel: PP + DP Ring) | 20.0% | 80.0% | $1.54M | **100.0%** ($0 upg) | **100%** |
| **DeepSeek-V3 Scale MoE Training** (Skewed EP All-to-All) | 16.7% | 86.6% | $1.28M | **96.4%** ($0 upg) | **100%** |
| **5T-Param MoE Inference Decode** (`arXiv:2611.05104` style) | 16.7% | 92.8% | $1.28M | **99.2%** ($0 upg) | **100%** |

*(Also supports importing custom Chakra / ASTRA-sim JSON traffic matrices via `load_traffic_matrix_json`.)*

---

## Baseline 32,768-GPU Cluster Summary (1.6T Scale-Out, 3-Year Horizon, 1 Upgrade Cycle)

| Spine Architecture | Auto-Selected Optic | Path Loss | Network Power | 3-Yr Network TCO | Mean Goodput (P05–P95) | Net Economic Value |
|---|---|---:|---:|---:|---:|---:|
| **DLC OCS 320×320** (Solid-State) | 1.6T-2xFR4 (InP EML) | 6.29 dB | **1.04 MW** | **$121.7M** | **92.41%** (92.33–92.49%) | **$1,867.8M** |
| **3D-MEMS OCS 320×320** | 1.6T-2xFR4 (InP EML) | 5.54 dB | **1.04 MW** | **$124.2M** | **92.41%** (92.33–92.49%) | **$1,865.1M** |
| **Electrical Packet Spine** (102.4T) | 1.6T-DR8 (InP CW+SiPh) | 2.52 dB | 2.99 MW | $280.5M | 90.81% (90.58–91.00%) | $1,674.6M |

---

## Quickstart & Reproducibility

```bash
git clone https://github.com/paulofilip3/ocs-optics-sim.git
cd ocs-optics-sim
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -v
ocs-sim --config configs/baseline_cluster.json
ocs-sim --config configs/baseline_cluster.json --export-benchmarks docs/data/benchmarks.json
```

See [`METHODOLOGY.md`](./METHODOLOGY.md) for complete equations, OCP OCS alignment, and citation details ([`CITATION.cff`](./CITATION.cff)).

## License

MIT License — see [`LICENSE`](./LICENSE).
