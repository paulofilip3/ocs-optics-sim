"""Unit & benchmark verification tests for ML Models 3 & 4 (Edge-GNN & DOM Predictive Failover)."""

from pathlib import Path

from ocs_optics_sim.cli import load_config
from ocs_optics_sim.ml_gnn_controller import train_and_benchmark_gnn_controller
from ocs_optics_sim.ml_predictive_failover import train_and_benchmark_predictive_failover


def _baseline():
    return load_config(Path(__file__).resolve().parents[1] / "configs" / "baseline_cluster.json")


def test_edge_gnn_controller_zero_violations_and_scale_generalization() -> None:
    """Edge-GNN must guarantee 0% optical violations, match >92% of exact MILP, and generalize to 96 pods."""
    cfg = _baseline()
    res = train_and_benchmark_gnn_controller(cfg, n_train=32, n_test=10, epochs=50, seed=42)

    assert res.held_out_optical_violations == 0
    assert res.held_out_milp_optimality_pct >= 92.0
    assert len(res.scale_generalization) == 4
    # At 96 pods (4,560 candidate edges), GNN runs significantly faster than MILP with 0 violations
    pt96 = res.scale_generalization[-1]
    assert pt96["num_pods"] == 96
    assert pt96["gnn_optical_violations"] == 0
    assert pt96["gnn_optimality_pct"] >= 90.0
    assert pt96["speedup_vs_milp"] > 5.0


def test_dom_hazard_model_beats_static_threshold_and_adds_3yr_cluster_value() -> None:
    """Temporal 1D-CNN + Self-Attention must achieve >0.85 AUROC, crush static FPR, and add positive 3-yr value."""
    cfg = _baseline()
    res = train_and_benchmark_predictive_failover(cfg, n_sequences=1800, epochs=45, seed=42)

    assert res.neural_auroc > 0.85
    assert res.neural_fpr < res.static_rule_fpr
    assert res.proactive_ml_ocs_goodput_pct > res.reactive_ocs_goodput_pct
    assert res.proactive_3yr_value_added_usd_m > 10.0
    assert res.proactive_3yr_value_added_usd_m > res.static_rule_3yr_value_added_usd_m
