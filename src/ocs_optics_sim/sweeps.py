"""Reproducible sensitivity sweeps, Pareto frontier, and benchmark export for docs/pages."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from .catalog import DEFAULT_FIBER_SMF, DEFAULT_SWITCHES, DEFAULT_TRANSCEIVERS
from .economics import evaluate_architecture, optimize_warm_spare_fraction
from .ml_gnn_controller import train_and_benchmark_gnn_controller
from .ml_predictive_failover import train_and_benchmark_predictive_failover
from .models import ClusterConfig, FiberSpec, SwitchSpec, TransceiverSpec
from .topology_optimizer import optimize_physics_aware_topology
from .workload_traces import benchmark_flux_physical_degradation


def generate_benchmark_suite(
    config: ClusterConfig,
    fiber: FiberSpec = DEFAULT_FIBER_SMF,
    switches: dict[str, SwitchSpec] = DEFAULT_SWITCHES,
    transceivers: tuple[TransceiverSpec, ...] = DEFAULT_TRANSCEIVERS,
    *,
    trials: int = 1500,
    include_ml: bool = False,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all baseline, sensitivity, Pareto, warm-spare, and MILP topology benchmarks."""
    # 1. Baseline 3-way comparison (DLC OCS vs 3D-MEMS vs EPS)
    baseline: dict[str, Any] = {}
    for key, sw in switches.items():
        ev = evaluate_architecture(config, sw, fiber, transceivers, trials=trials)
        baseline[key] = asdict(ev)

    # 2. Insertion-loss cliff sweep for DLC OCS (1.0 dB -> 5.5 dB)
    il_sweep: list[dict[str, Any]] = []
    dlc_sw = switches["ocs_dlc"]
    eps_ev = evaluate_architecture(config, switches["eps_spine"], fiber, transceivers, trials=trials)
    for il_tenths in range(10, 56, 2):  # 1.0 to 5.4 dB in 0.2 dB increments
        il_db = il_tenths / 10.0
        ev = evaluate_architecture(
            config, dlc_sw, fiber, transceivers, override_switch_il_db=il_db, trials=400
        )
        il_sweep.append(
            {
                "ocs_il_db": il_db,
                "total_loss_db": round(ev.link_budget.total_loss_db, 3),
                "residual_margin_db": round(ev.link_budget.residual_margin_db, 3),
                "transceiver": ev.link_budget.transceiver.name,
                "laser_tech": ev.link_budget.transceiver.laser_tech,
                "dlc_tco_usd_m": round(ev.total_network_tco_usd / 1e6, 2),
                "eps_tco_usd_m": round(eps_ev.total_network_tco_usd / 1e6, 2),
                "dlc_power_mw": round(ev.network_power_mw, 3),
                "eps_power_mw": round(eps_ev.network_power_mw, 3),
                "tco_savings_pct": round(
                    100.0 * (1.0 - ev.total_network_tco_usd / eps_ev.total_network_tco_usd), 2
                ),
            }
        )

    # 3. Cluster scale sweep (2k -> 131k GPUs)
    scale_sweep: list[dict[str, Any]] = []
    for n_gpus in (2048, 4096, 8192, 16384, 32768, 65536, 131072):
        cfg_n = replace(config, num_gpus=n_gpus)
        row: dict[str, Any] = {"num_gpus": n_gpus}
        for key in ("ocs_dlc", "ocs_mems", "eps_spine"):
            ev = evaluate_architecture(cfg_n, switches[key], fiber, transceivers, trials=500)
            row[f"{key}_tco_usd_m"] = round(ev.total_network_tco_usd / 1e6, 2)
            row[f"{key}_power_mw"] = round(ev.network_power_mw, 3)
            row[f"{key}_goodput_pct"] = round(ev.monte_carlo.mean_goodput * 100.0, 3)
            row[f"{key}_net_value_usd_m"] = round(ev.net_economic_value_usd / 1e6, 1)
        scale_sweep.append(row)

    # 4. Upgrade-transparency sweep (0, 1, 2 line-rate upgrades in 3–5 yr life)
    upgrade_sweep: list[dict[str, Any]] = []
    for upgrades in (0, 1, 2):
        cfg_u = replace(config, line_rate_upgrades_in_horizon=upgrades)
        row = {"upgrades": upgrades}
        for key in ("ocs_dlc", "ocs_mems", "eps_spine"):
            ev = evaluate_architecture(cfg_u, switches[key], fiber, transceivers, trials=400)
            row[f"{key}_tco_usd_m"] = round(ev.total_network_tco_usd / 1e6, 2)
            row[f"{key}_upgrade_capex_usd_m"] = round(ev.upgrade_capex_usd / 1e6, 2)
        upgrade_sweep.append(row)

    # 5. Optimal warm-spare pool sizing sweep for DLC OCS
    warm_spare_sweep = optimize_warm_spare_fraction(
        config, dlc_sw, fiber, transceivers, trials=800
    )

    # 6. Physics-Aware vs. Naive ("Lossless-Crossbar") MILP Topology Optimizer sweep across IL std
    tx_fr4 = next(t for t in transceivers if t.name.startswith("1.6T-2xFR4"))
    tx_lr8 = next(t for t in transceivers if t.name.startswith("1.6T-LR8"))
    # Evaluate under tighter optical margin (e.g. 2-hop / slightly higher IL or DR8/FR4 boundary)
    # where port-to-port IL variance creates real physical closure violations!
    milp_sweep: list[dict[str, Any]] = []
    for il_mean in (2.8, 3.2, 3.6, 4.0, 4.4):
        sw_var = replace(dlc_sw, insertion_loss_db=il_mean, insertion_loss_std_db=0.55)
        cfg_opt = replace(config, ocs_hops=1, num_patch_connectors=4, eol_margin_db=1.0)
        res = optimize_physics_aware_topology(
            cfg_opt,
            sw_var,
            fiber,
            base_tx=tx_fr4,
            upgrade_tx=tx_lr8,
            num_pods=20,
            ports_per_pod=6,
            links_per_pod_trunk=128,
            seed=config.seed,
        )
        milp_sweep.append(asdict(res))

    # 7. Frontier AI Workload Traces (Dense 3D LLM, DeepSeek-V3 MoE Training, 5T MoE Decode)
    flux_trace_benchmarks = benchmark_flux_physical_degradation(
        config,
        dlc_sw,
        fiber,
        base_tx=tx_fr4,
        upgrade_tx=tx_lr8,
        il_mean_db=3.6,
        il_std_db=0.55,
        num_pods=20,
        ports_per_pod=6,
        seed=config.seed,
    )

    result: dict[str, Any] = {
        "config": asdict(config),
        "baseline": baseline,
        "il_sweep": il_sweep,
        "scale_sweep": scale_sweep,
        "upgrade_sweep": upgrade_sweep,
        "warm_spare_sweep": warm_spare_sweep,
        "milp_topology_sweep": milp_sweep,
        "flux_trace_benchmarks": flux_trace_benchmarks,
    }

    if include_ml:
        gnn_path = (models_dir / "edge_gnn_v2.npz") if models_dir is not None else None
        dom_path = (models_dir / "dom_hazard_v2.npz") if models_dir is not None else None
        gnn_bench = train_and_benchmark_gnn_controller(
            config,
            n_train=64,
            n_test=20,
            epochs=90,
            seed=config.seed,
            save_weights_path=gnn_path,
        )
        dom_bench = train_and_benchmark_predictive_failover(
            config,
            n_sequences=2800,
            epochs=75,
            seed=config.seed,
            save_weights_path=dom_path,
        )
        result["ml_gnn_benchmark"] = asdict(gnn_bench)
        result["ml_predictive_failover"] = asdict(dom_bench)

    return result
