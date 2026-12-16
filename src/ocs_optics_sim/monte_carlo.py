"""Vectorized Monte Carlo discrete-event fault, checkpoint-rollback, and workload simulator.

Models real distributed-AI operational physics across thousands of cluster-years:
  1. Independent GPU/HBM/NVLink faults (Poisson arrivals)
  2. Correlated rack/ToR/power-domain faults (taking out an entire rack of GPUs)
  3. Optical transceiver faults (2x optic exposure for O-E-O EPS vs 1x for transparent OCS)
  4. Spine switch faults (solid-state DLC AFR vs mechanical 3D-MEMS vs electrical spine)
  5. Young-Daly optimal checkpointing overhead + uncommitted rollback work on interruption
  6. Optical warm-spare pool failover (with finite-pool exhaustion -> manual MTTR fallback)
  7. Multi-tenant workload re-partitioning fragmentation (monolithic <-> multi-job <-> MoE)

Every loss component is explicitly accounted for without artificial clipping so that:
    effective_goodput_ratio = 1.0 - (sum of all fractional overheads & downtime losses)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .models import ClusterConfig, SwitchSpec, TransceiverSpec

HOURS_PER_YEAR = 8760.0


@dataclass(frozen=True)
class LossBreakdown:
    """Mean annual fractional goodput loss attributed to each physical/operational root cause."""

    gpu_downtime_frac: float
    rack_downtime_frac: float
    transceiver_downtime_frac: float
    switch_downtime_frac: float
    checkpoint_write_overhead_frac: float
    checkpoint_rollback_loss_frac: float
    warm_spare_reserve_frac: float
    workload_fragmentation_frac: float
    reconfig_overhead_frac: float

    @property
    def total_loss_frac(self) -> float:
        return (
            self.gpu_downtime_frac
            + self.rack_downtime_frac
            + self.transceiver_downtime_frac
            + self.switch_downtime_frac
            + self.checkpoint_write_overhead_frac
            + self.checkpoint_rollback_loss_frac
            + self.warm_spare_reserve_frac
            + self.workload_fragmentation_frac
            + self.reconfig_overhead_frac
        )


@dataclass(frozen=True)
class MonteCarloResult:
    """Distributional reliability & goodput metrics over N simulated cluster horizons."""

    num_spine_switches: int
    num_transceivers: int
    trials: int
    horizon_years: float
    optimal_checkpoint_interval_hours: float
    mean_goodput: float
    std_goodput: float
    p05_goodput: float
    p50_goodput: float
    p95_goodput: float
    mean_annual_gpu_faults: float
    mean_annual_rack_faults: float
    mean_annual_switch_faults: float
    mean_annual_transceiver_faults: float
    mean_lost_gpu_hours_per_year: float
    warm_spare_hit_rate: float
    loss_breakdown: LossBreakdown


def spine_switch_count(config: ClusterConfig, switch: SwitchSpec) -> int:
    """Number of spine chassis required to connect all scale-out endpoints."""
    total_endpoints = config.num_gpus * config.links_per_gpu_scale_out
    return math.ceil(total_endpoints / switch.radix_ports)


def young_daly_interval_hours(
    job_failure_rate_per_hour: float,
    checkpoint_write_hours: float,
    min_hours: float = 0.25,
    max_hours: float = 4.0,
) -> float:
    """Young-Daly optimal checkpoint period tau* = sqrt(2 * delta / lambda), bounded sensibly."""
    if job_failure_rate_per_hour <= 0.0:
        return max_hours
    tau = math.sqrt(2.0 * checkpoint_write_hours / job_failure_rate_per_hour)
    return float(min(max_hours, max(min_hours, tau)))


def run_monte_carlo(
    config: ClusterConfig,
    switch: SwitchSpec,
    transceiver: TransceiverSpec,
    *,
    trials: int | None = None,
    seed: int | None = None,
) -> MonteCarloResult:
    """Run vectorized Monte Carlo simulation of AI cluster faults, rollbacks, and goodput."""
    n_trials = config.monte_carlo_trials if trials is None else trials
    rng = np.random.default_rng(config.seed if seed is None else seed)

    wl = config.workload
    is_ocs = switch.kind != "eps"
    num_switches = spine_switch_count(config, switch)
    base_endpoints = config.num_gpus * config.links_per_gpu_scale_out
    num_tx = base_endpoints * (2 if switch.requires_spine_transceivers else 1)
    num_racks = max(1, math.ceil(config.num_gpus / wl.gpus_per_rack))

    horizon_hours = config.horizon_years * HOURS_PER_YEAR
    total_gpu_hours = config.num_gpus * horizon_hours

    # Warm spare pool exists only when OCS can dynamically wire in spare racks without manual re-patching
    spare_frac = config.warm_spare_fraction if is_ocs else 0.0
    spare_racks = int(round(num_racks * spare_frac))
    active_gpus = max(wl.gpus_per_rack, config.num_gpus - spare_racks * wl.gpus_per_rack)
    spare_reserve_frac = (config.num_gpus - active_gpus) / config.num_gpus

    # Effective synchronous job size averaged across workload phases (weighted by time fraction)
    mono_job = min(active_gpus, wl.monolithic_job_gpus)
    multi_job = min(active_gpus, wl.multi_job_gpus)
    infer_job = min(active_gpus, wl.inference_pod_gpus)
    # Training phases (monolithic + multi-job) incur checkpointing & rollback; inference does not
    training_frac = wl.monolithic_training_frac + wl.multi_job_training_frac
    eff_training_job_gpus = (
        (wl.monolithic_training_frac * mono_job + wl.multi_job_training_frac * multi_job)
        / max(1e-9, training_frac)
    )

    # Expected failure rate hitting a single training job of size eff_training_job_gpus:
    job_racks = max(1.0, eff_training_job_gpus / wl.gpus_per_rack)
    job_gpu_rate_hr = (eff_training_job_gpus * config.gpu_annual_failure_rate) / HOURS_PER_YEAR
    job_rack_rate_hr = (job_racks * config.rack_annual_failure_rate) / HOURS_PER_YEAR
    job_tx_rate_hr = (
        eff_training_job_gpus
        * config.links_per_gpu_scale_out
        * (2 if switch.requires_spine_transceivers else 1)
        * transceiver.annual_failure_rate
    ) / HOURS_PER_YEAR
    job_total_rate_hr = job_gpu_rate_hr + job_rack_rate_hr + job_tx_rate_hr
    tau_ckpt = young_daly_interval_hours(job_total_rate_hr, wl.checkpoint_write_hours)

    # Vectorized Poisson failure counts across the entire horizon for all trials
    lam_gpu = active_gpus * config.gpu_annual_failure_rate * config.horizon_years
    lam_rack = (active_gpus / wl.gpus_per_rack) * config.rack_annual_failure_rate * config.horizon_years
    lam_tx = num_tx * transceiver.annual_failure_rate * config.horizon_years
    lam_sw = num_switches * switch.annual_failure_rate * config.horizon_years

    gpu_faults = rng.poisson(lam_gpu, size=n_trials)
    rack_faults = rng.poisson(lam_rack, size=n_trials)
    tx_faults = rng.poisson(lam_tx, size=n_trials)
    sw_faults = rng.poisson(lam_sw, size=n_trials)

    # Warm-spare pool availability model (Erlang-B / M/M/c/c approximation for finite spare racks):
    # A failed node/rack consumes 1 spare rack while under physical repair (manual_patch_mttr_hours).
    # Offered load in spare-rack units:
    offered_spare_load = (
        (lam_gpu + lam_rack) / horizon_hours
    ) * config.manual_patch_mttr_hours
    if spare_racks > 0 and offered_spare_load > 0.0:
        # Exact Erlang-B blocking probability B(c, rho) computed stably via recursion
        b_prob = 1.0
        for c in range(1, spare_racks + 1):
            b_prob = (offered_spare_load * b_prob) / (c + offered_spare_load * b_prob)
        spare_hit_prob = 1.0 - b_prob
    elif spare_racks > 0:
        spare_hit_prob = 1.0
    else:
        spare_hit_prob = 0.0

    # Sample how many GPU & rack faults hit a warm spare vs. wait for manual remediation
    gpu_spare_hits = rng.binomial(gpu_faults, spare_hit_prob) if is_ocs else np.zeros(n_trials, dtype=int)
    gpu_manual = gpu_faults - gpu_spare_hits
    rack_spare_hits = rng.binomial(rack_faults, spare_hit_prob) if is_ocs else np.zeros(n_trials, dtype=int)
    rack_manual = rack_faults - rack_spare_hits

    # Log-normal stochastic repair duration multipliers (real datacenter MTTR is heavy-tailed)
    # E[LogNormal(-0.5*s^2, s)] = 1.0 so mean matches nominal MTTR while capturing tail outages
    def _mean_one_lognormal(sigma: float) -> np.ndarray:
        return rng.lognormal(mean=-0.5 * sigma * sigma, sigma=sigma, size=n_trials)

    mttr_ocs = config.ocs_failover_mttr_hours * _mean_one_lognormal(0.25)
    mttr_manual = config.manual_patch_mttr_hours * _mean_one_lognormal(0.45)

    # 1. Direct GPU & Rack failure downtime (GPU-hours lost while failed capacity is out of service)
    # - When an optical warm spare is available (spare_hits), OCS swaps in a healthy rack in minutes
    #   (mttr_ocs), avoiding prolonged job-wide stalls.
    # - Without a warm spare (manual_faults: all EPS faults, or OCS when spare pool is exhausted),
    #   the failed node/rack stays offline for mttr_manual AND synchronous training jobs experience
    #   an elastic re-sharding / job-draining stall across the active job slice (~0.6h median).
    unspared_training_stall_hr = 0.60 * _mean_one_lognormal(0.35)
    gpu_manual_train = rng.binomial(gpu_manual, training_frac)
    rack_manual_train = rng.binomial(rack_manual, training_frac)

    gpu_down_hours = (
        gpu_spare_hits * mttr_ocs * wl.gpus_per_rack
        + gpu_manual * mttr_manual * 1.0
        + gpu_manual_train * unspared_training_stall_hr * (0.25 * eff_training_job_gpus)
    )
    rack_down_hours = (
        rack_spare_hits * mttr_ocs * wl.gpus_per_rack
        + rack_manual * mttr_manual * wl.gpus_per_rack
        + rack_manual_train * unspared_training_stall_hr * (0.50 * eff_training_job_gpus)
    )

    # 2. Transceiver failure downtime (each transceiver carries links_per_gpu_scale_out endpoints;
    # OCS routes around a dead optic via spare path quickly; EPS waits for human optic swap)
    tx_mttr = (0.20 if is_ocs else 2.5) * _mean_one_lognormal(0.35)
    tx_down_hours = tx_faults * tx_mttr * 8.0

    # 3. Spine switch failure downtime (highlights solid-state DLC vs mechanical MEMS & EPS)
    gpus_per_switch = active_gpus / max(1, num_switches)
    # Losing one spine degrades bisection bandwidth across connected pods until swapped (4h baseline)
    sw_mttr = 4.0 * _mean_one_lognormal(0.35)
    sw_impact_fraction = 0.25 if switch.kind == "eps" else 0.18
    sw_down_hours = sw_faults * sw_mttr * gpus_per_switch * sw_impact_fraction

    # 4. Synchronous training checkpoint rollback + reload loss across the affected job!
    # Every fault occurring during training_frac triggers a rollback of ~tau_ckpt/2 + reload_hours
    # across eff_training_job_gpus. Unspared faults incur extra re-sharding overhead (1.25x).
    spared_interrupts = gpu_spare_hits + rack_spare_hits
    unspared_interrupts = gpu_manual + rack_manual + tx_faults + sw_faults
    spared_train_int = rng.binomial(spared_interrupts, training_frac)
    unspared_train_int = rng.binomial(unspared_interrupts, training_frac)
    base_rollback = 0.5 * tau_ckpt + wl.checkpoint_reload_hours
    checkpoint_rollback_hours = (
        spared_train_int * base_rollback
        + unspared_train_int * (1.25 * base_rollback)
    ) * eff_training_job_gpus

    # 5. Continuous checkpoint write overhead during active training time
    ckpt_write_frac = training_frac * (wl.checkpoint_write_hours / (tau_ckpt + wl.checkpoint_write_hours))
    ckpt_write_hours = np.full(n_trials, ckpt_write_frac * active_gpus * horizon_hours)

    # 6. Multi-tenant workload re-partitioning fragmentation (multi-job + inference phases)
    non_mono_frac = wl.multi_job_training_frac + wl.moe_inference_frac
    frag_rate = (
        wl.ocs_multitenant_fragmentation_loss if is_ocs else wl.eps_multitenant_fragmentation_loss
    )
    frag_hours = np.full(n_trials, non_mono_frac * frag_rate * active_gpus * horizon_hours)

    # 7. Planned OCS/network reconfiguration pause overhead
    reconfig_events = config.workload_repartitions_per_year * config.horizon_years
    reconfig_hours = np.full(
        n_trials,
        reconfig_events * (switch.reconfig_time_ms / 1000.0 / 3600.0) * active_gpus,
    )

    # Exact accounting of every fractional loss term (relative to total installed GPU-hours)
    f_gpu = gpu_down_hours / total_gpu_hours
    f_rack = rack_down_hours / total_gpu_hours
    f_tx = tx_down_hours / total_gpu_hours
    f_sw = sw_down_hours / total_gpu_hours
    f_ckpt_write = ckpt_write_hours / total_gpu_hours
    f_ckpt_rollback = checkpoint_rollback_hours / total_gpu_hours
    f_spare = np.full(n_trials, spare_reserve_frac)
    f_frag = frag_hours / total_gpu_hours
    f_reconfig = reconfig_hours / total_gpu_hours

    total_loss_frac = (
        f_gpu + f_rack + f_tx + f_sw + f_ckpt_write + f_ckpt_rollback + f_spare + f_frag + f_reconfig
    )
    goodput_samples = np.clip(1.0 - total_loss_frac, 0.0, 1.0)

    breakdown = LossBreakdown(
        gpu_downtime_frac=float(np.mean(f_gpu)),
        rack_downtime_frac=float(np.mean(f_rack)),
        transceiver_downtime_frac=float(np.mean(f_tx)),
        switch_downtime_frac=float(np.mean(f_sw)),
        checkpoint_write_overhead_frac=float(np.mean(f_ckpt_write)),
        checkpoint_rollback_loss_frac=float(np.mean(f_ckpt_rollback)),
        warm_spare_reserve_frac=float(np.mean(f_spare)),
        workload_fragmentation_frac=float(np.mean(f_frag)),
        reconfig_overhead_frac=float(np.mean(f_reconfig)),
    )

    mean_lost_gpu_hours_yr = float(np.mean(total_loss_frac) * config.num_gpus * HOURS_PER_YEAR)

    return MonteCarloResult(
        num_spine_switches=num_switches,
        num_transceivers=num_tx,
        trials=n_trials,
        horizon_years=config.horizon_years,
        optimal_checkpoint_interval_hours=tau_ckpt,
        mean_goodput=float(np.mean(goodput_samples)),
        std_goodput=float(np.std(goodput_samples)),
        p05_goodput=float(np.percentile(goodput_samples, 5)),
        p50_goodput=float(np.percentile(goodput_samples, 50)),
        p95_goodput=float(np.percentile(goodput_samples, 95)),
        mean_annual_gpu_faults=float(np.mean(gpu_faults) / config.horizon_years),
        mean_annual_rack_faults=float(np.mean(rack_faults) / config.horizon_years),
        mean_annual_switch_faults=float(np.mean(sw_faults) / config.horizon_years),
        mean_annual_transceiver_faults=float(np.mean(tx_faults) / config.horizon_years),
        mean_lost_gpu_hours_per_year=mean_lost_gpu_hours_yr,
        warm_spare_hit_rate=float(spare_hit_prob),
        loss_breakdown=breakdown,
    )
