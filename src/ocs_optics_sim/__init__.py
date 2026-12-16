"""ocs-optics-sim: Physical-layer optical-budget, Monte Carlo fault, MILP topology & TCO simulator."""

from .catalog import DEFAULT_FIBER_HCF, DEFAULT_FIBER_MMF, DEFAULT_FIBER_SMF, DEFAULT_SWITCHES, DEFAULT_TRANSCEIVERS
from .economics import ArchitectureEvaluation, evaluate_architecture, optimize_warm_spare_fraction
from .models import ClusterConfig, FiberSpec, SwitchSpec, TransceiverSpec, WorkloadMix
from .monte_carlo import LossBreakdown, MonteCarloResult, run_monte_carlo, young_daly_interval_hours
from .optical_budget import LinkBudgetResult, evaluate_link_budget, select_min_cost_transceiver
from .sweeps import generate_benchmark_suite
from .topology_optimizer import TopologyOptimizationComparison, optimize_physics_aware_topology
from .workload_traces import (
    TraceBenchmarkResult,
    benchmark_flux_physical_degradation,
    evaluate_trace_on_physical_ocs,
    generate_frontier_trace_demand,
    load_traffic_matrix_json,
)

__all__ = [
    "ArchitectureEvaluation",
    "ClusterConfig",
    "DEFAULT_FIBER_HCF",
    "DEFAULT_FIBER_MMF",
    "DEFAULT_FIBER_SMF",
    "DEFAULT_SWITCHES",
    "DEFAULT_TRANSCEIVERS",
    "FiberSpec",
    "LinkBudgetResult",
    "LossBreakdown",
    "MonteCarloResult",
    "SwitchSpec",
    "TopologyOptimizationComparison",
    "TraceBenchmarkResult",
    "TransceiverSpec",
    "WorkloadMix",
    "benchmark_flux_physical_degradation",
    "evaluate_architecture",
    "evaluate_link_budget",
    "evaluate_trace_on_physical_ocs",
    "generate_benchmark_suite",
    "generate_frontier_trace_demand",
    "load_traffic_matrix_json",
    "optimize_physics_aware_topology",
    "optimize_warm_spare_fraction",
    "run_monte_carlo",
    "select_min_cost_transceiver",
    "young_daly_interval_hours",
]
