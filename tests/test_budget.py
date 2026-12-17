import json
from pathlib import Path as FilePath

import pytest

from ocs_optics_sim import catalog
from ocs_optics_sim.budget import Path, margin_db, reconfiguration_overhead, switch_allowance_db, switches_needed
from ocs_optics_sim.cli import export, main

DR, FR, LR = (catalog.MODULES[k] for k in ("800G-DR4", "800G-FR4", "400G-LR4-10"))


def test_msa_channel_allocation_is_recovered():
    # 400G-LR4-10: 10 km at 0.47 dB/km plus 2 dB for connections. The MSA rounds 6.7 down to 6.3 and
    # says so (note c), so the fibre figure used here is the conservative one.
    assert Path(10, 4).passive_db == pytest.approx(6.7)
    assert LR.channel_loss_db == 6.3


def test_hand_calculated_margins():
    p = Path(0.3, 2)
    assert p.passive_db == pytest.approx(1.141)
    assert margin_db(DR, p, 3.0) == pytest.approx(-1.141)
    assert margin_db(FR, p, 2.0) == pytest.approx(0.859)
    assert margin_db(LR, p, 3.0) == pytest.approx(2.159)


def test_allowance_closes_the_link_exactly():
    p = Path(0.5, 3, switches=2, bidirectional=True)
    assert margin_db(LR, p, switch_allowance_db(LR, p)) == pytest.approx(0)


def test_circulators_cost_loss_and_halve_cross_connects():
    assert Path(bidirectional=True).passive_db - Path().passive_db == pytest.approx(1.2)
    assert switches_needed(600, FR, 300) == 2
    assert switches_needed(600, FR, 300, bidirectional=True) == 1
    assert switches_needed(600, DR, 300) == 8


def test_reconfiguration_overhead():
    assert reconfiguration_overhead(0.02, 0.98, 100) == pytest.approx(0.01)
    with pytest.raises(ValueError):
        reconfiguration_overhead(1, 1, 0)


def test_bad_path_rejected():
    with pytest.raises(ValueError):
        Path(fibre_km=-1)


def test_every_entry_is_sourced():
    for e in (*catalog.MODULES.values(), *catalog.SWITCHES.values()):
        assert e.source.startswith("https://")


def test_web_page_data_matches_package():
    f = FilePath(__file__).parents[1] / "docs/data/catalog.json"
    assert json.loads(f.read_text()) == export()


def test_cli(capsys):
    main(["--fibre-km", "1"])
    out = capsys.readouterr().out
    assert "beyond module reach" in out and "palomar" in out
