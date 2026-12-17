"""Command line: print the link-budget table, or export the catalogue used by the web page."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path as FilePath

from . import catalog
from .budget import Path, margin_db, switch_allowance_db


def export() -> dict:
    return dict(
        modules={k: asdict(v) for k, v in catalog.MODULES.items()},
        switches={k: asdict(v) for k, v in catalog.SWITCHES.items()},
        defaults=dict(fibre_db_per_km=catalog.FIBRE_DB_PER_KM, connection_db=catalog.CONNECTION_DB,
                      circulator_db=catalog.CIRCULATOR_DB, circulator_source=catalog.CIRCULATOR_SOURCE),
    )


def main(argv=None):
    p = argparse.ArgumentParser(prog="ocs-sim", description=__doc__)
    p.add_argument("--fibre-km", type=float, default=0.3)
    p.add_argument("--connections", type=int, default=2, help="mated connector pairs outside the switch")
    p.add_argument("--switches", type=int, default=1, help="optical switches in series")
    p.add_argument("--bidirectional", action="store_true", help="one fibre per pair, with circulators")
    p.add_argument("--export", metavar="FILE", help="write the catalogue as JSON and exit")
    a = p.parse_args(argv)
    if a.export:
        FilePath(a.export).write_text(json.dumps(export(), indent=1) + "\n")
        return
    path = Path(a.fibre_km, a.connections, a.switches, a.bidirectional)
    names = list(catalog.SWITCHES)
    print(f"Loss outside the switches: {path.passive_db:.2f} dB. Margins in dB (worst case / typical).\n")
    print(f"{'module':<13}{'allowed/switch':>15}" + "".join(f"{n:>17}" for n in names))
    for key, m in catalog.MODULES.items():
        cells = []
        for n in names:
            s = catalog.SWITCHES[n]
            f = lambda v: "n/a" if v is None else f"{margin_db(m, path, v):+.1f}"
            cells.append(f"{f(s.loss_max_db)} / {f(s.loss_typ_db)}")
        reach = "" if a.fibre_km <= m.reach_km else "  (beyond module reach)"
        print(f"{key:<13}{switch_allowance_db(m, path):>15.2f}" + "".join(f"{c:>17}" for c in cells) + reach)


if __name__ == "__main__":
    main()
