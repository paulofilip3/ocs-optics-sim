"""CLI entrypoint for DLC OCS vs. 3D-MEMS vs. Electrical Spine simulation & benchmark export."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .catalog import DEFAULT_FIBER_SMF, DEFAULT_SWITCHES, DEFAULT_TRANSCEIVERS
from .economics import ArchitectureEvaluation, evaluate_architecture
from .models import ClusterConfig, WorkloadMix
from .sweeps import generate_benchmark_suite


def load_config(path: Path) -> ClusterConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "workload" in data and isinstance(data["workload"], dict):
        data["workload"] = WorkloadMix(**data["workload"])
    return ClusterConfig(**data)


def format_markdown(config: ClusterConfig, results: list[ArchitectureEvaluation]) -> str:
    lines = [
        f"# OCS Physical-Layer, Monte Carlo & TCO Simulation: `{config.name}`",
        "",
        f"- **Cluster:** {config.num_gpus:,} GPUs @ {config.link_rate_gbps}G scale-out "
        f"({config.avg_fiber_length_km} km SMF, {config.num_patch_connectors} connectors, "
        f"{config.horizon_years:.0f}-yr horizon, {config.line_rate_upgrades_in_horizon} upgrade cycle, "
        f"{config.monte_carlo_trials:,} Monte Carlo trials)",
        "",
        "| Architecture | Selected Transceiver | Path Loss (dB) | Margin (dB) | Spine Qty | Network Power (MW) | 3-Yr Network TCO ($M) | Mean Goodput (P05–P95) | Net Value ($M) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        mc = r.monte_carlo
        lines.append(
            f"| {r.switch.name} | {r.link_budget.transceiver.name} "
            f"| {r.link_budget.total_loss_db:.2f} | {r.link_budget.residual_margin_db:.2f} "
            f"| {mc.num_spine_switches} | {r.network_power_mw:.2f} "
            f"| ${r.total_network_tco_usd / 1e6:,.1f}M "
            f"| {mc.mean_goodput * 100:.2f}% ({mc.p05_goodput * 100:.2f}–{mc.p95_goodput * 100:.2f}%) "
            f"| ${r.net_economic_value_usd / 1e6:,.1f}M |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Simulate DLC OCS vs. 3D-MEMS vs. Electrical AI cluster fabrics."
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to cluster config JSON.")
    parser.add_argument(
        "--json", action="store_true", dest="as_json", help="Output baseline JSON instead of Markdown."
    )
    parser.add_argument(
        "--export-benchmarks",
        type=Path,
        default=None,
        help="Run full sensitivity/Pareto/MILP benchmark suite and write JSON to this path.",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)

    if args.export_benchmarks is not None:
        models_dir = args.export_benchmarks.resolve().parents[1] / "models"
        if args.export_benchmarks.parent.name == "data":
            models_dir = args.export_benchmarks.resolve().parents[2] / "models"
        suite = generate_benchmark_suite(config, include_ml=True, models_dir=models_dir)
        args.export_benchmarks.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(suite, indent=2)
        args.export_benchmarks.write_text(payload, encoding="utf-8")
        js_path = args.export_benchmarks.with_suffix(".js")
        js_path.write_text(f"window.OCS_BENCHMARKS = {payload};\n", encoding="utf-8")
        print(f"Exported full benchmark suite (incl. v2.0 ML models) to {args.export_benchmarks} and {js_path}")
        return 0

    results = [
        evaluate_architecture(config, sw, DEFAULT_FIBER_SMF, DEFAULT_TRANSCEIVERS)
        for sw in DEFAULT_SWITCHES.values()
    ]

    if args.as_json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        print(format_markdown(config, results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
