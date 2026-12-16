"""Physical-layer optical link-budget calculator, transition cliffs, and transceiver selector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .models import ClusterConfig, FiberSpec, SwitchSpec, TransceiverSpec


@dataclass(frozen=True)
class LinkBudgetResult:
    """Breakdown of end-to-end physical optical path loss and residual margin."""

    transceiver: TransceiverSpec
    fiber_loss_db: float
    dispersion_penalty_db: float
    connector_loss_db: float
    switch_loss_db: float
    eol_margin_db: float
    total_loss_db: float
    residual_margin_db: float
    feasible: bool
    reason: str


def evaluate_link_budget(
    transceiver: TransceiverSpec,
    switch: SwitchSpec,
    fiber: FiberSpec,
    config: ClusterConfig,
    *,
    override_switch_il_db: float | None = None,
    override_fiber_km: float | None = None,
    include_uniformity: bool = True,
) -> LinkBudgetResult:
    """Evaluate physical optical link closure for a transceiver-switch-fiber path."""
    fiber_km = config.avg_fiber_length_km if override_fiber_km is None else override_fiber_km
    fiber_loss = fiber_km * fiber.attenuation_db_per_km
    dispersion_penalty = fiber_km * transceiver.dispersion_penalty_db_per_km
    connector_loss = config.num_patch_connectors * fiber.connector_loss_db

    if switch.kind == "eps":
        # Electrical spine terminates the optical link at the spine transceiver (O-E-O)
        switch_loss = 0.0
    else:
        hops = max(1, config.ocs_hops)
        mean_il = switch.insertion_loss_db if override_switch_il_db is None else override_switch_il_db
        uniformity = switch.uniformity_penalty_db if include_uniformity else 0.0
        per_hop_loss = mean_il + switch.pdl_db + uniformity
        switch_loss = hops * per_hop_loss

    total_loss = fiber_loss + dispersion_penalty + connector_loss + switch_loss + config.eol_margin_db
    residual = transceiver.optical_power_budget_db - total_loss

    if transceiver.rate_gbps != config.link_rate_gbps:
        return LinkBudgetResult(
            transceiver=transceiver,
            fiber_loss_db=fiber_loss,
            dispersion_penalty_db=dispersion_penalty,
            connector_loss_db=connector_loss,
            switch_loss_db=switch_loss,
            eol_margin_db=config.eol_margin_db,
            total_loss_db=total_loss,
            residual_margin_db=residual,
            feasible=False,
            reason=f"Rate mismatch ({transceiver.rate_gbps}G != {config.link_rate_gbps}G)",
        )

    if transceiver.fiber_type != fiber.fiber_type and not (
        transceiver.fiber_type == "smf" and fiber.fiber_type == "hcf"
    ):
        return LinkBudgetResult(
            transceiver=transceiver,
            fiber_loss_db=fiber_loss,
            dispersion_penalty_db=dispersion_penalty,
            connector_loss_db=connector_loss,
            switch_loss_db=switch_loss,
            eol_margin_db=config.eol_margin_db,
            total_loss_db=total_loss,
            residual_margin_db=residual,
            feasible=False,
            reason=f"Fiber mismatch ({transceiver.fiber_type} vs {fiber.fiber_type})",
        )

    if fiber_km > transceiver.max_reach_km:
        return LinkBudgetResult(
            transceiver=transceiver,
            fiber_loss_db=fiber_loss,
            dispersion_penalty_db=dispersion_penalty,
            connector_loss_db=connector_loss,
            switch_loss_db=switch_loss,
            eol_margin_db=config.eol_margin_db,
            total_loss_db=total_loss,
            residual_margin_db=residual,
            feasible=False,
            reason=f"Reach exceeded ({fiber_km:.2f} km > {transceiver.max_reach_km:.2f} km)",
        )

    if residual < 0.0:
        return LinkBudgetResult(
            transceiver=transceiver,
            fiber_loss_db=fiber_loss,
            dispersion_penalty_db=dispersion_penalty,
            connector_loss_db=connector_loss,
            switch_loss_db=switch_loss,
            eol_margin_db=config.eol_margin_db,
            total_loss_db=total_loss,
            residual_margin_db=residual,
            feasible=False,
            reason=f"Optical budget exceeded by {-residual:.2f} dB",
        )

    return LinkBudgetResult(
        transceiver=transceiver,
        fiber_loss_db=fiber_loss,
        dispersion_penalty_db=dispersion_penalty,
        connector_loss_db=connector_loss,
        switch_loss_db=switch_loss,
        eol_margin_db=config.eol_margin_db,
        total_loss_db=total_loss,
        residual_margin_db=residual,
        feasible=True,
        reason="OK",
    )


def select_min_cost_transceiver(
    candidates: Iterable[TransceiverSpec],
    switch: SwitchSpec,
    fiber: FiberSpec,
    config: ClusterConfig,
    *,
    override_switch_il_db: float | None = None,
    override_fiber_km: float | None = None,
) -> LinkBudgetResult:
    """Pick the lowest-cost transceiver that closes the physical optical link budget."""
    evaluations = [
        evaluate_link_budget(
            tx,
            switch,
            fiber,
            config,
            override_switch_il_db=override_switch_il_db,
            override_fiber_km=override_fiber_km,
        )
        for tx in candidates
    ]
    feasible = [ev for ev in evaluations if ev.feasible]
    if not feasible:
        details = "; ".join(f"{ev.transceiver.name}: {ev.reason}" for ev in evaluations)
        raise ValueError(f"No transceiver closes the link budget for {switch.name}: {details}")
    return min(feasible, key=lambda ev: ev.transceiver.unit_price_usd)
