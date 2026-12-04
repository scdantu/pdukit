"""Palette: every colour the viewer uses, with presets and JSON save/load."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, replace

from pdukit.errors import PduError
from pdukit.viz.pymol import ROLE_COLORS, UNIT_COLORS

CLASS_KEYS = ("core", "shared", "port", "bridge", "loose")
GRADIENTS = {
    "blue-teal-yellow": ("#2C3E8C", "#1F9E89", "#F5D21F"),
    "viridis": ("#440154", "#21918C", "#FDE725"),
    "magma": ("#000004", "#B63679", "#FCFDBF"),
    "white-blue": ("#F7FBFF", "#6BAED6", "#08306B"),
    "grey-red": ("#F7F7F7", "#F4A582", "#B2182B"),
    "white-purple": ("#FCFBFD", "#9E9AC8", "#3F007D"),
}
HEATMAPS = ("Blues", "Greys", "Viridis", "Magma", "Purples", "YlGnBu")
_HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")


def _default_classes():
    return {**ROLE_COLORS, "shared": "#5A8F29"}


def _default_units():
    return list(UNIT_COLORS) + ["#E08E0B", "#5C8A8A", "#8C564B", "#C2185B"]


@dataclass
class Palette:
    """Colours of the protein, residue classes, units and highlights."""

    name: str = "pdukit"
    protein: str = "#E3E3E3"
    background: str = "#FFFFFF"
    classes: dict = field(default_factory=_default_classes)
    units: list = field(default_factory=_default_units)
    selection: str = "#FFC400"
    partners: str = "#5E5E5E"
    no_value: str = "#F2F2F2"
    gradient: str = "blue-teal-yellow"
    change_gradient: str = "grey-red"
    heatmap: str = "Blues"

    def unit(self, k):
        """Return the colour of unit (or group) ``k``; the list repeats."""
        return self.units[int(k) % len(self.units)]

    def stops(self, change=False):
        """Return the colour stops of the score (or change) gradient."""
        return GRADIENTS[self.change_gradient if change else self.gradient]

    def copy(self, **changes):
        """Return a copy, with some fields changed."""
        changes.setdefault("classes", dict(self.classes))
        changes.setdefault("units", list(self.units))
        return replace(self, **changes)

    def to_json(self):
        """Return the palette as JSON text (to save and load later)."""
        return json.dumps(asdict(self), indent=1)

    @classmethod
    def from_json(cls, text):
        """Read a palette saved with `to_json`; check every colour."""
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise PduError(f"not a palette file: {exc}") from exc
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        pal = cls().copy(**known)
        pal.classes = {**_default_classes(), **pal.classes}
        pal.check()
        return pal

    def check(self):
        """Raise PduError naming any colour that is not ``#RRGGBB``."""
        single = {
            k: getattr(self, k)
            for k in ("protein", "background", "selection", "partners",
                      "no_value")
        }
        named = {**single, **{f"class {k}": v for k, v in self.classes.items()}}
        named.update({f"unit {i}": v for i, v in enumerate(self.units)})
        bad = [f"{k} = {v!r}" for k, v in named.items() if not _HEX.match(str(v))]
        if bad:
            raise PduError(
                "colours must be written #RRGGBB: " + ", ".join(bad)
            )
        if not self.units:
            raise PduError("the palette needs at least one unit colour")
        for key, options in (("gradient", GRADIENTS),
                             ("change_gradient", GRADIENTS),
                             ("heatmap", HEATMAPS)):
            if getattr(self, key) not in options:
                raise PduError(
                    f"{key} {getattr(self, key)!r} unknown; choose from "
                    + ", ".join(options)
                )
        return self


PRESETS = {
    "pdukit": Palette(),
    "Okabe-Ito (colour-blind safe)": Palette(
        name="Okabe-Ito",
        classes={"core": "#0072B2", "shared": "#009E73", "port": "#E69F00",
                 "bridge": "#CC79A7", "loose": "#BBBBBB"},
        units=["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9",
               "#D55E00", "#F0E442", "#999999"],
        selection="#D55E00", partners="#000000", gradient="viridis",
    ),
    "Tableau 10": Palette(
        name="Tableau 10",
        classes={"core": "#4E79A7", "shared": "#59A14F", "port": "#F28E2B",
                 "bridge": "#B07AA1", "loose": "#BAB0AC"},
        units=["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F",
               "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC"],
        selection="#E15759",
    ),
    "Pastel": Palette(
        name="Pastel", protein="#F0F0F0",
        classes={"core": "#80B1D3", "shared": "#B3DE69", "port": "#FDB462",
                 "bridge": "#BC80BD", "loose": "#D9D9D9"},
        units=["#8DD3C7", "#FFFFB3", "#BEBADA", "#FB8072", "#80B1D3",
               "#FDB462", "#B3DE69", "#FCCDE5", "#D9D9D9", "#BC80BD"],
        selection="#E41A1C", partners="#4D4D4D", gradient="white-purple",
    ),
    "Muted (print)": Palette(
        name="Muted",
        classes={"core": "#332288", "shared": "#117733", "port": "#DDCC77",
                 "bridge": "#882255", "loose": "#DDDDDD"},
        units=["#332288", "#88CCEE", "#44AA99", "#117733", "#999933",
               "#DDCC77", "#CC6677", "#882255", "#AA4499"],
        selection="#CC6677", gradient="white-blue", heatmap="Greys",
    ),
}
