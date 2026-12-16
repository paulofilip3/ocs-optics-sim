"""Unit tests for frontier AI workload traces (Dense 3D, DeepSeek-V3 MoE, 5T MoE Decode)."""

import json
from pathlib import Path

from ocs_optics_sim import (
    DEFAULT_FIBER_SMF,
    DEFAULT_SWITCHES,
    DEFAULT_TRANSCEIVERS,
    benchmark_flux_physical_degradation,
    generate_frontier_trace_demand,
    load_traffic_matrix_json,
)
from ocs_optics_sim.cli import load_config


def _baseline():
    return load_config(Path(__file__).resolve().parents[1] / "configs" / "baseline_cluster.json")


def test_frontier_traces_flux_degradation_and_milp_recovery() -> None:
    cfg = _baseline()
    tx_fr4 = next(t for t in DEFAULT_TRANSCEIVERS if t.name.startswith("1.6T-2xFR4"))
    tx_lr8 = next(t for t in DEFAULT_TRANSCEIVERS if t.name.startswith("1.6T-LR8"))

    rows = benchmark_flux_physical_degradation(
        cfg,
        DEFAULT_SWITCHES["ocs_dlc"],
        DEFAULT_FIBER_SMF,
        base_tx=tx_fr4,
        upgrade_tx=tx_lr8,
        il_mean_db=3.6,
        il_std_db=0.55,
        num_pods=20,
        ports_per_pod=6,
        seed=42,
    )
    assert len(rows) == 3
    for r in rows:
        # Flux lossless routing breaks physical optical circuits on every frontier trace
        assert r["flux_broken_circuits"] > 0
        assert r["flux_effective_throughput_no_upgrade_pct"] < 95.0
        # Physics-aware strict MILP has 0 broken circuits and beats un-upgraded Flux throughput
        assert r["physics_strict_broken_circuits"] == 0
        assert r["physics_strict_throughput_pct"] > r["flux_effective_throughput_no_upgrade_pct"]
        # Hybrid MILP recovers >=95% throughput while saving upgrade CapEx vs Flux
        assert r["physics_hybrid_throughput_pct"] >= 95.0
        assert r["physics_hybrid_upgrade_cost_usd"] < r["flux_hidden_upgrade_cost_usd"]


def test_load_external_chakra_traffic_matrix_json(tmp_path: Path) -> None:
    _, mat = generate_frontier_trace_demand("deepseek_moe_train", num_pods=8, seed=7)
    f = tmp_path / "trace.json"
    f.write_text(json.dumps({"label": "custom-chakra", "matrix": mat.tolist()}), encoding="utf-8")
    label, loaded = load_traffic_matrix_json(f)
    assert label == "custom-chakra"
    assert loaded.shape == (8, 8)
    assert (loaded == loaded.T).all()
