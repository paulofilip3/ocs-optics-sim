"""Frontier AI collective communication traces & Flux-style physical degradation benchmarks.

Synthesizes realistic pod-level communication demand matrices matching published frontier AI
workloads (with optional import of custom Chakra / ASTRA-sim JSON traffic matrices):
  1. Dense Frontier LLM Training (3D Parallelism: TP=8 intra-rack, PP=16, DP Ring/FSDP)
  2. DeepSeek-V3 / Frontier MoE Training (EP=64 Expert Parallelism All-to-All with Zipfian hot experts)
  3. 5T-Parameter MoE Inference Decode (arXiv:2611.05104 style skewed decode All-to-All)

Benchmarks how much Flux-style lossless dynamic OCS scheduling degrades when realistic
OCS port-to-port insertion-loss heterogeneity and warehouse fiber budgets are enforced,
and quantifies recovery via our 2-opt port-matched + optical-budget-constrained MILP.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np

from .models import ClusterConfig, FiberSpec, SwitchSpec, TransceiverSpec
from .topology_optimizer import (
    _compute_path_loss_matrix,
    _solve_circuit_milp,
)
from scipy.optimize import linear_sum_assignment

WorkloadTraceKind = Literal["dense_3d_train", "deepseek_moe_train", "moe_5t_decode"]


@dataclass(frozen=True)
class TraceBenchmarkResult:
    """Comparison of Flux-style lossless routing vs. Physics-Aware MILP on a frontier AI trace."""

    trace_id: str
    trace_label: str
    num_pods: int
    ports_per_pod: int
    il_mean_db: float
    il_std_db: float
    base_transceiver: str
    upgrade_transceiver: str
    # Flux-style lossless dynamic schedule evaluated against real physical dB budgets
    flux_lossless_demand: float
    flux_total_circuits: int
    flux_broken_circuits: int
    flux_broken_rate_pct: float
    flux_effective_throughput_no_upgrade_pct: float  # % of traffic surviving if broken links drop!
    flux_hidden_upgrade_cost_usd: float
    # Physics-aware 2-opt port-matched strict-closure MILP (0 violations, $0 upgrades)
    physics_strict_throughput_pct: float
    physics_strict_broken_circuits: int
    # Physics-aware hybrid MILP (selectively upgrades only critical bottleneck trunks)
    physics_hybrid_throughput_pct: float
    physics_hybrid_upgraded_circuits: int
    physics_hybrid_upgrade_cost_usd: float
    upgrade_cost_savings_pct: float


def generate_frontier_trace_demand(
    kind: WorkloadTraceKind,
    num_pods: int = 20,
    seed: int = 42,
) -> tuple[str, np.ndarray]:
    """Generate symmetric pod-to-pod communication demand matrix W[u, v] (relative Tb/s weight)."""
    rng = np.random.default_rng(seed)
    w = np.zeros((num_pods, num_pods), dtype=float)

    if kind == "dense_3d_train":
        label = "Dense Frontier LLM Training (3D Parallel: PP + DP Ring)"
        # Pipeline-parallel stages (heavy nearest-neighbor ring) + Data-parallel AllReduce chords
        for u in range(num_pods):
            v_pp = (u + 1) % num_pods
            w[u, v_pp] += 18.0
            w[v_pp, u] += 18.0
            # DP AllReduce orthogonal stride (e.g. 4-way DP groups across PP pipeline)
            v_dp = (u + 4) % num_pods
            if v_dp != u:
                w[u, v_dp] += 11.0
                w[v_dp, u] += 11.0
            # Secondary FSDP parameter gather stride
            v_fsdp = (u + 2) % num_pods
            if v_fsdp != u:
                w[u, v_fsdp] += 4.5
                w[v_fsdp, u] += 4.5
        return label, w

    if kind == "deepseek_moe_train":
        label = "DeepSeek-V3 Scale MoE Training (EP All-to-All + DP Ring)"
        # Zipfian hot-expert popularity across pods (top experts attract 4-8x token dispatch traffic)
        ranks = np.arange(1, num_pods + 1, dtype=float)
        expert_pop = 1.0 / (ranks**1.10)
        expert_pop = expert_pop / np.mean(expert_pop)
        perm = rng.permutation(num_pods)
        pop = expert_pop[perm]
        # All-to-All dispatch proportional to receiver expert popularity + mild noise
        a2a = 4.2 * (pop[:, None] + pop[None, :]) * rng.uniform(0.75, 1.25, size=(num_pods, num_pods))
        a2a = 0.5 * (a2a + a2a.T)
        np.fill_diagonal(a2a, 0.0)
        w += a2a
        # Superimposed DP/PP backbone ring
        for u in range(num_pods):
            v = (u + 1) % num_pods
            w[u, v] += 8.0
            w[v, u] += 8.0
        return label, w

    if kind == "moe_5t_decode":
        label = "5T-Param MoE Inference Decode (Skewed Expert All-to-All)"
        # Ultra-skewed decode collectives (Zipf alpha=1.35): small subset of shared/hot expert pods
        ranks = np.arange(1, num_pods + 1, dtype=float)
        expert_pop = 1.0 / (ranks**1.35)
        expert_pop = expert_pop / np.mean(expert_pop)
        perm = rng.permutation(num_pods)
        pop = expert_pop[perm]
        w = 6.0 * np.sqrt(np.outer(pop, pop)) * rng.uniform(0.8, 1.2, size=(num_pods, num_pods))
        w = 0.5 * (w + w.T)
        np.fill_diagonal(w, 0.0)
        return label, w

    raise ValueError(f"Unknown workload trace kind: {kind}")


def load_traffic_matrix_json(path: Path) -> tuple[str, np.ndarray]:
    """Load an external Chakra / ASTRA-sim exported pod traffic matrix JSON.

    Expected schema: {"label": "...", "matrix": [[0, ...], ...]} (symmetric NxN float matrix).
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    mat = np.asarray(data["matrix"], dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Traffic matrix must be square NxN, got shape {mat.shape}")
    mat = 0.5 * (mat + mat.T)
    np.fill_diagonal(mat, 0.0)
    return str(data.get("label", path.stem)), mat


def evaluate_trace_on_physical_ocs(
    trace_id: str,
    trace_label: str,
    demand: np.ndarray,
    config: ClusterConfig,
    switch: SwitchSpec,
    fiber: FiberSpec,
    base_tx: TransceiverSpec,
    upgrade_tx: TransceiverSpec,
    *,
    ports_per_pod: int = 6,
    links_per_pod_trunk: int = 128,
    seed: int = 42,
) -> TraceBenchmarkResult:
    """Audit Flux-style lossless scheduling vs. Physics-Aware MILP on a specific AI traffic matrix."""
    num_pods = demand.shape[0]
    rng = np.random.default_rng(seed)

    # Datacenter floorplan (Manhattan pod distances) + heterogeneous OCS port-bank IL
    cols = max(2, int(np.ceil(np.sqrt(num_pods))))
    coords = np.array([(i // cols, i % cols) for i in range(num_pods)], dtype=float)
    manh = np.abs(coords[:, None, 0] - coords[None, :, 0]) + np.abs(
        coords[:, None, 1] - coords[None, :, 1]
    )
    fiber_km = 0.06 + 0.085 * manh
    np.fill_diagonal(fiber_km, 0.0)

    port_offset = rng.normal(0.0, switch.insertion_loss_std_db * 0.75, size=num_pods)
    pair_ripple = rng.normal(0.0, switch.insertion_loss_std_db * 0.55, size=(num_pods, num_pods))
    pair_ripple = 0.5 * (pair_ripple + pair_ripple.T)
    ocs_il_raw = np.clip(
        switch.insertion_loss_db + port_offset[:, None] + port_offset[None, :] + pair_ripple,
        max(0.5, switch.insertion_loss_db - 2.5 * switch.insertion_loss_std_db),
        switch.insertion_loss_db + 3.0 * switch.insertion_loss_std_db,
    )
    np.fill_diagonal(ocs_il_raw, 0.0)

    triu = np.triu(np.ones((num_pods, num_pods), dtype=bool), k=1)
    all_allowed = np.ones((num_pods, num_pods), dtype=bool)
    np.fill_diagonal(all_allowed, False)

    # 1. Flux-style lossless scheduling (ignores physical dB budgets)
    flux_x, _ = _solve_circuit_milp(demand, all_allowed, ports_per_pod=ports_per_pod)
    raw_loss_base = _compute_path_loss_matrix(fiber_km, ocs_il_raw, switch, fiber, base_tx, config)
    raw_feasible = (raw_loss_base <= base_tx.optical_power_budget_db) & (
        fiber_km <= base_tx.max_reach_km
    )
    np.fill_diagonal(raw_feasible, False)

    flux_demand = float(np.sum(demand[triu] * flux_x[triu]))
    flux_surviving = float(np.sum(demand[triu] * flux_x[triu] * raw_feasible[triu]))
    flux_circuits = int(np.sum(flux_x[triu]))
    flux_broken = int(np.sum(flux_x[triu] * (~raw_feasible[triu])))

    delta_price = max(0.0, upgrade_tx.unit_price_usd - base_tx.unit_price_usd)
    cost_per_trunk = 2.0 * links_per_pod_trunk * delta_price
    flux_hidden_cost = flux_broken * cost_per_trunk

    # 2. Physics-aware 2-opt port-bank assignment
    def _excess_obj(perm: np.ndarray) -> float:
        il_p = ocs_il_raw[np.ix_(perm, perm)]
        lp = _compute_path_loss_matrix(fiber_km, il_p, switch, fiber, base_tx, config)
        return float(np.sum(demand[triu] * np.maximum(0.0, lp - base_tx.optical_power_budget_db)[triu]))

    _, lsa_perm = linear_sum_assignment(
        np.outer(np.sum(demand * fiber_km, axis=1), np.mean(ocs_il_raw, axis=1))
    )
    id_perm = np.arange(num_pods, dtype=int)
    best_perm = lsa_perm.copy() if _excess_obj(lsa_perm) < _excess_obj(id_perm) else id_perm
    best_obj = _excess_obj(best_perm)
    improved = True
    while improved:
        improved = False
        for i in range(num_pods):
            for j in range(i + 1, num_pods):
                cand = best_perm.copy()
                cand[i], cand[j] = cand[j], cand[i]
                obj = _excess_obj(cand)
                if obj + 1e-9 < best_obj:
                    best_perm = cand
                    best_obj = obj
                    improved = True

    ocs_il_matched = ocs_il_raw[np.ix_(best_perm, best_perm)]
    m_loss_base = _compute_path_loss_matrix(fiber_km, ocs_il_matched, switch, fiber, base_tx, config)
    m_feas_base = (m_loss_base <= base_tx.optical_power_budget_db) & (fiber_km <= base_tx.max_reach_km)
    np.fill_diagonal(m_feas_base, False)

    m_loss_upg = _compute_path_loss_matrix(fiber_km, ocs_il_matched, switch, fiber, upgrade_tx, config)
    m_feas_upg = (m_loss_upg <= upgrade_tx.optical_power_budget_db) & (fiber_km <= upgrade_tx.max_reach_km)
    np.fill_diagonal(m_feas_upg, False)

    # 3. Strict-closure MILP (0 violations, $0 upgrades)
    strict_x, _ = _solve_circuit_milp(demand, m_feas_base, ports_per_pod=ports_per_pod)
    strict_demand = float(np.sum(demand[triu] * strict_x[triu]))
    strict_broken = int(np.sum(strict_x[triu] * (~m_feas_base[triu])))

    # 4. Hybrid selective-upgrade MILP
    p75 = float(np.percentile(demand[triu], 75))
    hyb_base, hyb_upg = _solve_circuit_milp(
        demand,
        m_feas_base,
        ports_per_pod=ports_per_pod,
        upgrade_feasible_mask=m_feas_upg,
        upgrade_penalty_per_circuit=p75,
    )
    hyb_demand = float(np.sum(demand[triu] * (hyb_base[triu] + hyb_upg[triu])))
    hyb_upg_cnt = int(np.sum(hyb_upg[triu]))
    hyb_upg_cost = hyb_upg_cnt * cost_per_trunk
    save_pct = 100.0 * (1.0 - hyb_upg_cost / flux_hidden_cost) if flux_hidden_cost > 0 else 0.0

    return TraceBenchmarkResult(
        trace_id=trace_id,
        trace_label=trace_label,
        num_pods=num_pods,
        ports_per_pod=ports_per_pod,
        il_mean_db=switch.insertion_loss_db,
        il_std_db=switch.insertion_loss_std_db,
        base_transceiver=base_tx.name,
        upgrade_transceiver=upgrade_tx.name,
        flux_lossless_demand=flux_demand,
        flux_total_circuits=flux_circuits,
        flux_broken_circuits=flux_broken,
        flux_broken_rate_pct=100.0 * flux_broken / max(1, flux_circuits),
        flux_effective_throughput_no_upgrade_pct=100.0 * flux_surviving / max(1e-9, flux_demand),
        flux_hidden_upgrade_cost_usd=flux_hidden_cost,
        physics_strict_throughput_pct=100.0 * strict_demand / max(1e-9, flux_demand),
        physics_strict_broken_circuits=strict_broken,
        physics_hybrid_throughput_pct=100.0 * hyb_demand / max(1e-9, flux_demand),
        physics_hybrid_upgraded_circuits=hyb_upg_cnt,
        physics_hybrid_upgrade_cost_usd=hyb_upg_cost,
        upgrade_cost_savings_pct=save_pct,
    )


def benchmark_flux_physical_degradation(
    config: ClusterConfig,
    switch: SwitchSpec,
    fiber: FiberSpec,
    base_tx: TransceiverSpec,
    upgrade_tx: TransceiverSpec,
    *,
    il_mean_db: float = 3.6,
    il_std_db: float = 0.55,
    num_pods: int = 20,
    ports_per_pod: int = 6,
    seed: int = 42,
) -> list[dict]:
    """Run Flux-vs-Physics-Aware audit across Dense 3D, DeepSeek-V3 MoE, and 5T MoE Decode traces."""
    sw_eval = replace(switch, insertion_loss_db=il_mean_db, insertion_loss_std_db=il_std_db)
    rows: list[dict] = []
    for tid in ("dense_3d_train", "deepseek_moe_train", "moe_5t_decode"):
        label, demand = generate_frontier_trace_demand(tid, num_pods=num_pods, seed=seed)
        res = evaluate_trace_on_physical_ocs(
            tid,
            label,
            demand,
            config,
            sw_eval,
            fiber,
            base_tx,
            upgrade_tx,
            ports_per_pod=ports_per_pod,
            seed=seed,
        )
        rows.append(asdict(res))
    return rows
