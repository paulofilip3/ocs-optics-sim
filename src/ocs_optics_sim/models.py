"""Typed physical, workload, reliability, and economic data models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

FabricKind = Literal["ocs_dlc", "ocs_mems", "ocs_piezo", "eps"]
FiberType = Literal["smf", "mmf", "hcf"]
LaserTech = Literal["gaas_vcsel", "siph_cw_inp", "inp_eml", "coherent_inp_siph"]


@dataclass(frozen=True)
class TransceiverSpec:
    """Physical optical budget, dispersion, power, reliability, and cost of a transceiver tier."""

    name: str
    rate_gbps: int
    laser_tech: LaserTech
    fiber_type: FiberType
    max_reach_km: float
    optical_power_budget_db: float
    dispersion_penalty_db_per_km: float  # Chromatic dispersion / TDECQ incremental penalty
    power_w: float
    unit_price_usd: float
    annual_failure_rate: float


@dataclass(frozen=True)
class FiberSpec:
    """Optical fiber attenuation and connector loss parameters."""

    name: str
    fiber_type: FiberType
    attenuation_db_per_km: float
    connector_loss_db: float
    propagation_ns_per_m: float = 5.0  # ~5.0 ns/m in silica SMF; ~3.34 ns/m in hollow-core fiber


@dataclass(frozen=True)
class SwitchSpec:
    """Physical, reliability, and cost profile of a spine switching fabric."""

    name: str
    kind: FabricKind
    radix_ports: int
    insertion_loss_db: float  # Mean per-hop insertion loss (0.0 for O-E-O electrical switches)
    insertion_loss_std_db: float  # Port-to-port IL standard deviation across the matrix
    pdl_db: float  # Polarization-dependent loss
    uniformity_penalty_db: float  # Worst-case corner-port IL spread above mean
    reconfig_time_ms: float
    power_w_per_chassis: float
    chassis_price_usd: float
    annual_failure_rate: float
    rate_transparent: bool  # True for OCS (survives 800G -> 1.6T -> 3.2T without spine swap)
    requires_spine_transceivers: bool  # True for EPS (O-E-O terminates optics on spine side too)


@dataclass(frozen=True)
class WorkloadMix:
    """Annual AI cluster workload composition and distributed-training checkpointing parameters."""

    monolithic_training_frac: float = 0.50
    multi_job_training_frac: float = 0.25
    moe_inference_frac: float = 0.25
    monolithic_job_gpus: int = 8192
    multi_job_gpus: int = 1024
    inference_pod_gpus: int = 128
    gpus_per_rack: int = 64
    checkpoint_write_hours: float = 0.08  # ~4.8 min to flush checkpoint to NVMe/storage
    checkpoint_reload_hours: float = 0.12  # ~7.2 min to reload weights & rebuild NCCL rings
    eps_multitenant_fragmentation_loss: float = 0.035  # 3.5% stranding during multi-tenant/inference phases
    ocs_multitenant_fragmentation_loss: float = 0.004  # 0.4% residual fragmentation with dynamic OCS slicing

    def __post_init__(self) -> None:
        total = self.monolithic_training_frac + self.multi_job_training_frac + self.moe_inference_frac
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"WorkloadMix fractions must sum to 1.0, got {total:.6f}")


@dataclass(frozen=True)
class ClusterConfig:
    """Scenario configuration for an AI datacenter scale-out fabric evaluation."""

    name: str
    num_gpus: int
    gpu_hourly_value_usd: float
    link_rate_gbps: int
    links_per_gpu_scale_out: int
    avg_fiber_length_km: float
    num_patch_connectors: int
    ocs_hops: int
    eol_margin_db: float
    pue: float
    electricity_usd_per_kwh: float
    horizon_years: float
    line_rate_upgrades_in_horizon: int
    workload_repartitions_per_year: int
    gpu_annual_failure_rate: float
    rack_annual_failure_rate: float = 0.025  # Correlated rack power / ToR / liquid-cooling faults
    manual_patch_mttr_hours: float = 12.0
    ocs_failover_mttr_hours: float = 0.08  # ~4.8 min optical failover + health check + NCCL re-init
    warm_spare_fraction: float = 0.015  # 1.5% optical warm-spare racks for OCS rapid failover
    monte_carlo_trials: int = 1000
    seed: int = 42
    workload: WorkloadMix = field(default_factory=WorkloadMix)
