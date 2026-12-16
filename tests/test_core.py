"""Unit tests for physical optical link budgets, dispersion, fiber compatibility, and TCO logic."""

from dataclasses import replace
from pathlib import Path

import pytest

from ocs_optics_sim import (
    ClusterConfig,
    DEFAULT_FIBER_HCF,
    DEFAULT_FIBER_MMF,
    DEFAULT_FIBER_SMF,
    DEFAULT_SWITCHES,
    DEFAULT_TRANSCEIVERS,
    evaluate_architecture,
    evaluate_link_budget,
    select_min_cost_transceiver,
)
from ocs_optics_sim.cli import load_config


def _baseline_config() -> ClusterConfig:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "baseline_cluster.json"
    return load_config(cfg_path)


def test_dlc_ocs_forces_higher_budget_transceiver_than_eps() -> None:
    """DLC OCS (~3.8 dB switch loss) pushes total path loss past 1.6T-DR8 (4.5 dB),
    requiring 1.6T-2xFR4 (InP EML) while EPS closes cleanly on DR8."""
    cfg = _baseline_config()
    eps_pick = select_min_cost_transceiver(
        DEFAULT_TRANSCEIVERS, DEFAULT_SWITCHES["eps_spine"], DEFAULT_FIBER_SMF, cfg
    )
    dlc_pick = select_min_cost_transceiver(
        DEFAULT_TRANSCEIVERS, DEFAULT_SWITCHES["ocs_dlc"], DEFAULT_FIBER_SMF, cfg
    )

    assert eps_pick.transceiver.laser_tech == "siph_cw_inp"
    assert dlc_pick.transceiver.laser_tech == "inp_eml"
    assert dlc_pick.total_loss_db > eps_pick.total_loss_db
    assert dlc_pick.residual_margin_db >= 0.0
    # Verify exact additive accounting
    expected = (
        dlc_pick.fiber_loss_db
        + dlc_pick.dispersion_penalty_db
        + dlc_pick.connector_loss_db
        + dlc_pick.switch_loss_db
        + dlc_pick.eol_margin_db
    )
    assert dlc_pick.total_loss_db == pytest.approx(expected, abs=1e-9)


def test_insertion_loss_cliffs_monotonically_step_transceivers() -> None:
    """Increasing OCS IL from 1.0 dB to 5.4 dB must monotonically increase path loss and unit price."""
    cfg = _baseline_config()
    prev_loss = -1.0
    prev_price = 0.0
    for il_db in (1.0, 2.0, 3.0, 4.0, 5.4):
        pick = select_min_cost_transceiver(
            DEFAULT_TRANSCEIVERS,
            DEFAULT_SWITCHES["ocs_dlc"],
            DEFAULT_FIBER_SMF,
            cfg,
            override_switch_il_db=il_db,
        )
        assert pick.total_loss_db > prev_loss
        assert pick.transceiver.unit_price_usd >= prev_price
        prev_loss = pick.total_loss_db
        prev_price = pick.transceiver.unit_price_usd


def test_multihop_ocs_rejects_insufficient_budget() -> None:
    cfg = replace(_baseline_config(), ocs_hops=3)
    dr8 = next(t for t in DEFAULT_TRANSCEIVERS if t.name.startswith("1.6T-DR8"))
    res = evaluate_link_budget(dr8, DEFAULT_SWITCHES["ocs_dlc"], DEFAULT_FIBER_SMF, cfg)
    assert not res.feasible
    assert "exceeded" in res.reason.lower()


def test_hollow_core_fiber_accepts_smf_transceivers_and_mmf_rejects_smf() -> None:
    cfg = replace(_baseline_config(), avg_fiber_length_km=2.0)
    lr8 = next(t for t in DEFAULT_TRANSCEIVERS if t.name.startswith("1.6T-LR8"))
    hcf_res = evaluate_link_budget(lr8, DEFAULT_SWITCHES["ocs_dlc"], DEFAULT_FIBER_HCF, cfg)
    mmf_res = evaluate_link_budget(lr8, DEFAULT_SWITCHES["ocs_dlc"], DEFAULT_FIBER_MMF, cfg)
    assert hcf_res.feasible
    assert not mmf_res.feasible
    assert "mismatch" in mmf_res.reason.lower()


def test_multigeneration_3p2t_and_800g_closure() -> None:
    cfg_800 = replace(_baseline_config(), link_rate_gbps=800)
    cfg_3200 = replace(_baseline_config(), link_rate_gbps=3200)
    pick_800 = select_min_cost_transceiver(
        DEFAULT_TRANSCEIVERS, DEFAULT_SWITCHES["ocs_dlc"], DEFAULT_FIBER_SMF, cfg_800
    )
    pick_3200 = select_min_cost_transceiver(
        DEFAULT_TRANSCEIVERS, DEFAULT_SWITCHES["ocs_dlc"], DEFAULT_FIBER_SMF, cfg_3200
    )
    assert pick_800.transceiver.rate_gbps == 800
    assert pick_3200.transceiver.rate_gbps == 3200


def test_ocs_beats_eps_on_power_tco_and_goodput() -> None:
    cfg = replace(_baseline_config(), monte_carlo_trials=600)
    dlc = evaluate_architecture(cfg, DEFAULT_SWITCHES["ocs_dlc"], DEFAULT_FIBER_SMF, DEFAULT_TRANSCEIVERS)
    mems = evaluate_architecture(cfg, DEFAULT_SWITCHES["ocs_mems"], DEFAULT_FIBER_SMF, DEFAULT_TRANSCEIVERS)
    eps = evaluate_architecture(cfg, DEFAULT_SWITCHES["eps_spine"], DEFAULT_FIBER_SMF, DEFAULT_TRANSCEIVERS)

    assert dlc.network_power_mw < eps.network_power_mw
    assert dlc.total_network_tco_usd < eps.total_network_tco_usd
    assert dlc.monte_carlo.mean_goodput > eps.monte_carlo.mean_goodput
    assert dlc.monte_carlo.mean_annual_switch_faults < mems.monte_carlo.mean_annual_switch_faults
    assert dlc.net_economic_value_usd > eps.net_economic_value_usd
