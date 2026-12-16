# Contributing to `ocs-optics-sim`

We welcome contributions from optical networking engineers, datacenter architects, OCP OCS contributors, and researchers.

## High-Value Contributions
- **Vendor Hardware Profiles:** Add validated JSON profiles under `configs/profiles/` for additional transceivers (400G/800G/1.6T/3.2T, LPO, CPO), hollow-core fiber links, or OCS technologies (DLC, 3D-MEMS, piezoelectric, PIC).
- **Collective Workload Traces:** Add real or Chakra/ASTRA-sim-derived communication demand matrices (`topology_optimizer.py`).
- **Physical-Layer Refinements:** Model wavelength-dependent dispersion, polarization mode dispersion (PMD), or optical amplification (EDFA/SOA) for multi-hop scale-across DCI topologies.

## Development Workflow
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
ocs-sim --config configs/baseline_cluster.json --export-benchmarks docs/data/benchmarks.json
```

All pull requests must pass `pytest` and preserve exact loss-conservation and deterministic-seed invariants.
