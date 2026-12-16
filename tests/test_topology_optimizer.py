"""Verification tests for the Optical-Budget-Constrained MILP Topology Optimizer."""

from dataclasses import replace
from pathlib import Path

from ocs_optics_sim import (
    DEFAULT_FIBER_SMF,
    DEFAULT_SWITCHES,
    DEFAULT_TRANSCEIVERS,
    generate_benchmark_suite,
    optimize_physics_aware_topology,
)
from ocs_optics_sim.cli import load_config


def _baseline():
    return load_config(Path(__file__).resolve().parents[1] / "configs" / "baseline_cluster.json")


def test_physics_aware_milp_eliminates_all_optical_violations() -> None:
    """Under realistic OCS IL variance near the 2xFR4 margin boundary, naive lossless routing
    causes physical link-closure violations while our physics-aware MILP guarantees 0 violations."""
    cfg = _baseline()
    sw = replace(DEFAULT_SWITCHES["ocs_dlc"], insertion_loss_db=3.8, insertion_loss_std_db=0.55)
    tx_fr4 = next(t for t in DEFAULT_TRANSCEIVERS if t.name.startswith("1.6T-2xFR4"))
    tx_lr8 = next(t for t in DEFAULT_TRANSCEIVERS if t.name.startswith("1.6T-LR8"))

    res = optimize_physics_aware_topology(
        cfg, sw, DEFAULT_FIBER_SMF, base_tx=tx_fr4, upgrade_tx=tx_lr8, num_pods=16, ports_per_pod=6, seed=42
    )

    assert res.naive_violating_circuits > 0
    assert res.naive_violation_rate > 0.05
    assert res.physics_strict_violating_circuits == 0
    assert res.physics_hybrid_satisfied_demand >= res.physics_strict_satisfied_demand
    assert res.physics_hybrid_upgrade_cost_usd <= res.naive_hidden_upgrade_cost_usd
    assert res.physics_hybrid_demand_retention_pct > 90.0


def test_full_benchmark_suite_schema() -> None:
    cfg = replace(_baseline(), monte_carlo_trials=200)
    suite = generate_benchmark_suite(cfg, trials=200)
    for key in (
        "config",
        "baseline",
        "il_sweep",
        "scale_sweep",
        "upgrade_sweep",
        "warm_spare_sweep",
        "milp_topology_sweep",
    ):
        assert key in suite
        assert len(suite[key]) > 0
