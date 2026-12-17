"""ocs-optics-sim: Physical-layer optical-budget, Monte Carlo fault, MILP topology & TCO simulator."""

from .catalog import DEFAULT_FIBER_HCF, DEFAULT_FIBER_MMF, DEFAULT_FIBER_SMF, DEFAULT_SWITCHES, DEFAULT_TRANSCEIVERS
from .economics import ArchitectureEvaluation, evaluate_architecture, optimize_warm_spare_fraction
from .ml_gnn_controller import (
    GNNControllerBenchmark,
    edge_gnn_forward,
    project_scores_to_valid_circuits,
    train_and_benchmark_gnn_controller,
)
from .ml_predictive_failover import (
    PredictiveFailoverBenchmark,
    dom_hazard_forward,
    generate_dom_telemetry_dataset,
    train_and_benchmark_predictive_failover,
)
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
    "GNNControllerBenchmark",
    "LinkBudgetResult",
    "LossBreakdown",
    "MonteCarloResult",
    "PredictiveFailoverBenchmark",
    "SwitchSpec",
    "TopologyOptimizationComparison",
    "TraceBenchmarkResult",
    "TransceiverSpec",
    "WorkloadMix",
    "benchmark_flux_physical_degradation",
    "dom_hazard_forward",
    "edge_gnn_forward",
    "evaluate_architecture",
    "evaluate_link_budget",
    "evaluate_trace_on_physical_ocs",
    "generate_benchmark_suite",
    "generate_dom_telemetry_dataset",
    "generate_frontier_trace_demand",
    "load_traffic_matrix_json",
    "optimize_physics_aware_topology",
    "optimize_warm_spare_fraction",
    "project_scores_to_valid_circuits",
    "run_monte_carlo",
    "select_min_cost_transceiver",
    "train_and_benchmark_gnn_controller",
    "train_and_benchmark_predictive_failover",
    "young_daly_interval_hours",
]
