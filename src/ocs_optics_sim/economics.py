"""3-year CapEx, OpEx, upgrade-transparency, and Monte Carlo goodput-adjusted TCO engine."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

from .models import ClusterConfig, FiberSpec, SwitchSpec, TransceiverSpec
from .monte_carlo import HOURS_PER_YEAR, MonteCarloResult, run_monte_carlo
from .optical_budget import LinkBudgetResult, select_min_cost_transceiver


@dataclass(frozen=True)
class ArchitectureEvaluation:
    """Coupled physical link-budget, Monte Carlo reliability, and 3-year TCO summary."""

    switch: SwitchSpec
    link_budget: LinkBudgetResult
    monte_carlo: MonteCarloResult
    num_transceivers: int
    initial_capex_usd: float
    upgrade_capex_usd: float
    network_power_mw: float
    network_energy_opex_usd: float
    total_network_tco_usd: float
    mean_gpu_goodput_value_usd: float
    p05_gpu_goodput_value_usd: float
    p95_gpu_goodput_value_usd: float
    net_economic_value_usd: float  # mean_gpu_goodput_value - total_network_tco


def evaluate_architecture(
    config: ClusterConfig,
    switch: SwitchSpec,
    fiber: FiberSpec,
    transceivers: Iterable[TransceiverSpec],
    *,
    override_switch_il_db: float | None = None,
    override_fiber_km: float | None = None,
    trials: int | None = None,
) -> ArchitectureEvaluation:
    """Run coupled physical link-budget -> Monte Carlo fault/goodput -> 3-year TCO evaluation."""
    link_budget = select_min_cost_transceiver(
        transceivers,
        switch,
        fiber,
        config,
        override_switch_il_db=override_switch_il_db,
        override_fiber_km=override_fiber_km,
    )
    tx = link_budget.transceiver
    mc = run_monte_carlo(config, switch, tx, trials=trials)

    switch_capex = mc.num_spine_switches * switch.chassis_price_usd
    tx_capex = mc.num_transceivers * tx.unit_price_usd
    initial_capex = switch_capex + tx_capex

    # Multi-generation rate transparency (e.g. 1.6T -> 3.2T within the 3-year horizon):
    # Rate-transparent OCS preserves spine switches; EPS requires forklift spine swap + 2x optics.
    if config.line_rate_upgrades_in_horizon > 0:
        cycles = config.line_rate_upgrades_in_horizon
        spine_upgrade = 0.0 if switch.rate_transparent else switch_capex * cycles
        tx_upgrade = tx_capex * cycles
        upgrade_capex = spine_upgrade + tx_upgrade
    else:
        upgrade_capex = 0.0

    # Continuous facility network power (switches + transceivers) scaled by datacenter PUE:
    switch_power_w = mc.num_spine_switches * switch.power_w_per_chassis
    tx_power_w = mc.num_transceivers * tx.power_w
    total_it_power_w = switch_power_w + tx_power_w
    facility_power_mw = (total_it_power_w * config.pue) / 1e6

    total_kwh = (total_it_power_w * config.pue / 1000.0) * HOURS_PER_YEAR * config.horizon_years
    energy_opex = total_kwh * config.electricity_usd_per_kwh

    total_network_tco = initial_capex + upgrade_capex + energy_opex

    ideal_gpu_hours = config.num_gpus * HOURS_PER_YEAR * config.horizon_years
    mean_goodput_val = ideal_gpu_hours * mc.mean_goodput * config.gpu_hourly_value_usd
    p05_goodput_val = ideal_gpu_hours * mc.p05_goodput * config.gpu_hourly_value_usd
    p95_goodput_val = ideal_gpu_hours * mc.p95_goodput * config.gpu_hourly_value_usd

    return ArchitectureEvaluation(
        switch=switch,
        link_budget=link_budget,
        monte_carlo=mc,
        num_transceivers=mc.num_transceivers,
        initial_capex_usd=initial_capex,
        upgrade_capex_usd=upgrade_capex,
        network_power_mw=facility_power_mw,
        network_energy_opex_usd=energy_opex,
        total_network_tco_usd=total_network_tco,
        mean_gpu_goodput_value_usd=mean_goodput_val,
        p05_gpu_goodput_value_usd=p05_goodput_val,
        p95_gpu_goodput_value_usd=p95_goodput_val,
        net_economic_value_usd=mean_goodput_val - total_network_tco,
    )


def optimize_warm_spare_fraction(
    config: ClusterConfig,
    switch: SwitchSpec,
    fiber: FiberSpec,
    transceivers: Iterable[TransceiverSpec],
    fractions: Iterable[float] = (0.0, 0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05),
    *,
    trials: int = 1000,
) -> list[dict[str, float]]:
    """Sweep optical warm-spare rack pool size to locate optimal goodput vs. reserve tradeoff."""
    tx_list = tuple(transceivers)
    rows: list[dict[str, float]] = []
    for f in fractions:
        cfg_f = replace(config, warm_spare_fraction=float(f))
        ev = evaluate_architecture(cfg_f, switch, fiber, tx_list, trials=trials)
        rows.append(
            {
                "warm_spare_fraction": float(f),
                "warm_spare_hit_rate": ev.monte_carlo.warm_spare_hit_rate,
                "mean_goodput_pct": ev.monte_carlo.mean_goodput * 100.0,
                "p05_goodput_pct": ev.monte_carlo.p05_goodput * 100.0,
                "net_value_usd_m": ev.net_economic_value_usd / 1e6,
                "network_tco_usd_m": ev.total_network_tco_usd / 1e6,
            }
        )
    return rows
