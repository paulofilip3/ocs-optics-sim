"""Published specifications only. Each entry links to the document the numbers came from."""

from __future__ import annotations

from dataclasses import dataclass

_DF = "https://grouper.ieee.org/groups/802/3/df/public/22_05/22_0602/welch_3df_01b_220602.pdf"
_LR = "https://100glambda.com/specifications/send/2-specifications/10-400g-lr4-10-technical-spec-rev1-0"
_PAL = "https://arxiv.org/abs/2208.10041"


@dataclass(frozen=True)
class Module:
    """channel_loss_db: maximum loss allowed between the two modules, everything included."""

    name: str
    channel_loss_db: float
    reach_km: float
    fibre_pairs: int
    status: str
    source: str


@dataclass(frozen=True)
class Switch:
    """loss_max_db is the specified maximum. None where the vendor publishes only a typical value."""

    name: str
    ports: int | None
    loss_typ_db: float | None
    loss_max_db: float | None
    source: str


MODULES = {
    "800G-DR4": Module("800GBASE-DR4", 3.0, 0.5, 4, "IEEE 802.3df proposal, June 2022", _DF),
    "1.6T-DR8": Module("1.6TBASE-DR8", 3.0, 0.5, 8, "IEEE 802.3df proposal, June 2022", _DF),
    "800G-DR4-2": Module("800GBASE-DR4-2", 4.0, 2.0, 4, "IEEE 802.3df proposal, June 2022", _DF),
    "1.6T-DR8-2": Module("1.6TBASE-DR8-2", 4.0, 2.0, 8, "IEEE 802.3df proposal, June 2022", _DF),
    "800G-FR4": Module("800GBASE-FR4", 4.0, 2.0, 1, "IEEE 802.3df proposal, June 2022", _DF),
    "400G-LR4-10": Module("400G-LR4-10", 6.3, 10.0, 1, "100G Lambda MSA, draft 1.0 text", _LR),
}

SWITCHES = {
    "palomar": Switch("Google Palomar (MEMS, in-house)", 136, None, 2.0, _PAL),
    "lumentum-r300": Switch("Lumentum R300 (MEMS)", 300, 1.5, 3.0,
                            "https://www.itu.int/en/ITU-T/Workshops-and-Seminars/2026/0705/Documents/05-Session1-Amjad.pdf"),
    "calient-s320": Switch("Calient S-Series (MEMS)", 320, 1.5, 3.0, 
                           "https://www.calient.net/wp-content/uploads/2022/06/Datasheet_Calients-Optical-Circuit-Switches.pdf"),
    "molex": Switch("Molex high-radix OCS", None, 3.0, None,
                    "https://www.molex.com/en-us/blog/optical-circuit-switching-for-ai-data-centers"),
}

# Cabled-fibre attenuation and connection allocation: 400G-LR4-10 specification, sections 5.1 and 5.2.1
FIBRE_DB_PER_KM = 0.47
CONNECTION_DB = 0.5
# One pass through an O-band circulator (AFL data sheet); a bidirectional link has one at each end
CIRCULATOR_DB = 0.6
CIRCULATOR_SOURCE = "https://afl-delivery.stylelabs.cloud/api/public/content/Optical-Circulators?v=64648d14"
