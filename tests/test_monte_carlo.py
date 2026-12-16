"""Verification tests for the vectorized Monte Carlo fault, checkpoint, and warm-spare engine."""

from dataclasses import replace
from pathlib import Path

import pytest

from ocs_optics_sim import (
    DEFAULT_FIBER_SMF,
    DEFAULT_SWITCHES,
    DEFAULT_TRANSCEIVERS,
    optimize_warm_spare_fraction,
    run_monte_carlo,
    select_min_cost_transceiver,
    young_daly_interval_hours,
)
from ocs_optics_sim.cli import load_config


def _baseline():
    return load_config(Path(__file__).resolve().parents[1] / "configs" / "baseline_cluster.json")


def test_monte_carlo_exact_conservation_and_determinism() -> None:
    """Loss breakdown components must sum exactly to (1 - mean_goodput) with deterministic seeds."""
    cfg = replace(_baseline(), monte_carlo_trials=800, seed=1234)
    sw = DEFAULT_SWITCHES["ocs_dlc"]
    tx = select_min_cost_transceiver(DEFAULT_TRANSCEIVERS, sw, DEFAULT_FIBER_SMF, cfg).transceiver

    r1 = run_monte_carlo(cfg, sw, tx)
    r2 = run_monte_carlo(cfg, sw, tx)

    assert r1 == r2
    assert r1.p05_goodput <= r1.p50_goodput <= r1.p95_goodput
    assert 0.5 < r1.mean_goodput < 0.999
    # Exact additive conservation (no clipping occurs in normal operating regime)
    assert r1.mean_goodput == pytest.approx(1.0 - r1.loss_breakdown.total_loss_frac, abs=1e-6)


def test_young_daly_checkpoint_decreases_with_higher_failure_rate() -> None:
    tau_low = young_daly_interval_hours(0.05, checkpoint_write_hours=0.08)
    tau_high = young_daly_interval_hours(0.50, checkpoint_write_hours=0.08)
    assert tau_high < tau_low


def test_warm_spare_hit_rate_is_monotonic_and_has_interior_optimum() -> None:
    """Adding optical warm spares monotonically improves spare hit rate (Erlang-B),
    while excessive spares waste GPU capacity -> interior optimum exists."""
    cfg = _baseline()
    rows = optimize_warm_spare_fraction(
        cfg,
        DEFAULT_SWITCHES["ocs_dlc"],
        DEFAULT_FIBER_SMF,
        DEFAULT_TRANSCEIVERS,
        fractions=(0.0, 0.005, 0.01, 0.02, 0.05),
        trials=600,
    )
    hit_rates = [r["warm_spare_hit_rate"] for r in rows]
    assert hit_rates == sorted(hit_rates)
    assert hit_rates[0] == 0.0
    assert hit_rates[-1] > 0.95
    # 5% spare pool wastes more capacity than 1-2% spare pool once hit rate saturates
    best = max(rows, key=lambda r: r["net_value_usd_m"])
    assert 0.0 < best["warm_spare_fraction"] < 0.05
