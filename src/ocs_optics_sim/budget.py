"""Link-budget and port arithmetic. Deliberately simple: every result can be redone by hand."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .catalog import CIRCULATOR_DB, CONNECTION_DB, FIBRE_DB_PER_KM, Module


@dataclass(frozen=True)
class Path:
    """Plant between the modules. Switch loss figures are taken to include the switch's own connectors."""

    fibre_km: float = 0.3
    connections: int = 2
    switches: int = 1
    bidirectional: bool = False
    fibre_db_per_km: float = FIBRE_DB_PER_KM
    connection_db: float = CONNECTION_DB
    circulator_db: float = CIRCULATOR_DB

    def __post_init__(self):
        if self.fibre_km < 0 or self.connections < 0 or self.switches < 1:
            raise ValueError("fibre_km and connections must be >= 0, switches >= 1")

    @property
    def passive_db(self) -> float:
        """Loss of everything except the optical switches."""
        circ = 2 * self.circulator_db if self.bidirectional else 0.0
        return self.fibre_km * self.fibre_db_per_km + self.connections * self.connection_db + circ


def switch_allowance_db(module: Module, path: Path) -> float:
    """Largest loss each switch may have for the link to stay inside the module's channel limit."""
    return (module.channel_loss_db - path.passive_db) / path.switches


def margin_db(module: Module, path: Path, switch_loss_db: float) -> float:
    """Loss left over. Negative means the link is outside the module's specification."""
    return module.channel_loss_db - path.passive_db - path.switches * switch_loss_db


def switches_needed(modules: int, module: Module, switch_ports: int, bidirectional: bool = False) -> int:
    """Lower bound on N x N switches for one stage connecting `modules` in pairs (no spares).

    A duplex fibre pair needs two cross-connects per link, one in each direction. With circulators
    one fibre carries both directions, so each link needs a single cross-connect.
    """
    cross_connects = modules / 2 * module.fibre_pairs * (1 if bidirectional else 2)
    return math.ceil(cross_connects / switch_ports)


def reconfiguration_overhead(switch_s: float, recovery_s: float, interval_s: float) -> float:
    """Fraction of time a link is dark if it is re-pointed once every `interval_s`."""
    if interval_s <= 0:
        raise ValueError("interval_s must be positive")
    return min(1.0, (switch_s + recovery_s) / interval_s)
