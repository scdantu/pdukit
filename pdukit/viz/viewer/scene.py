"""StructureScene: a RunView as drawing items, shown in 3Dmol.js or PyMOL.

`build` turns the run, the options and a `Palette` into a list of
`Item` (cartoon colours, spheres, sticks, labels, arrows); `html` writes
them as a 3Dmol.js page and `pml` as a PyMOL script, so the web view and
a PyMOL figure use the same colours.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pdukit.viz.viewer.model import (
    CLASS_ORDER,
    CLASS_TEXT,
    SCORE_MODES,
    ColourMode,
)
from pdukit.viz.viewer.palette import Palette

JS_URL = "https://cdn.jsdelivr.net/npm/3dmol@2.5.3/build/3Dmol-min.js"


@dataclass
class SceneOptions:
    """What the scene shows besides the colouring."""

    mode: ColourMode = ColourMode.CLASSES
    selection: tuple = ()
    partners: tuple = ()
    show_links: bool = False
    side_chains: bool = False
    labels: bool = True
    zoom_to_selection: bool = False
    height: int = 620
    sphere_scale: float = 1.0


@dataclass
class Item:
    """One drawing instruction.

    ``kind`` is cartoon, spheres, sticks, label, arrow or ball.  Residue
    items use ``indices``; arrows use ``start``/``end``, balls ``start``.
    A stick item with ``colour`` empty keeps element colours with the
    selection colour on carbons.
    """

    kind: str
    indices: tuple = ()
    colour: str = ""
    radius: float = 0.0
    text: str = ""
    start: tuple = ()
    end: tuple = ()


def _rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], dtype=float)


def ramp(values, stops, missing, lo=None, hi=None):
    """Map values to hex colours along ``stops``; NaN -> ``missing``.

    Returns (colours, lo, hi) with the range used.
    """
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v)
    if lo is None:
        lo = float(np.nanmin(v)) if ok.any() else 0.0
    if hi is None:
        hi = float(np.nanmax(v)) if ok.any() else 1.0
    span = hi - lo if hi > lo else 1.0
    rgb = [_rgb(s) for s in stops]
    out = []
    for x, good in zip(v, ok):
        if not good:
            out.append(missing)
            continue
        t = min(max((x - lo) / span, 0.0), 1.0) * (len(rgb) - 1)
        k = min(int(t), len(rgb) - 2)
        c = rgb[k] + (rgb[k + 1] - rgb[k]) * (t - k)
        out.append("#%02X%02X%02X" % tuple(int(round(z)) for z in c))
    return out, lo, hi


class StructureScene:
    """Turn one `RunView` into drawing items, then into 3Dmol or PyMOL."""

    def __init__(self, view, options, other=None, js=None, palette=None):
        """Remember the run, options, run B, the 3Dmol.js and the palette.

        ``js`` is None for the CDN, or a local 3Dmol-min.js to inline.
        """
        self.view = view
        self.opt = options
        self.other = other
        self.js = js
        self.pal = palette or Palette()
        self.items = []
        self.legend = []
        self.gradient = None

    # ---- items -----------------------------------------------------------

    def _add(self, kind, indices=(), **kw):
        if kind in ("cartoon", "spheres", "sticks") and not len(indices):
            return
        self.items.append(Item(kind, tuple(int(i) for i in indices), **kw))

    def _cartoon(self, colours):
        groups = {}
        for i, c in enumerate(colours):
            groups.setdefault(c, []).append(i)
        for c, idx in groups.items():
            self._add("cartoon", idx, colour=c)

    def _spheres(self, idx, colour, radius):
        self._add("spheres", idx, colour=colour,
                  radius=round(radius * self.opt.sphere_scale, 3))

    def _classes(self):
        v, pal = self.view, self.pal
        cls = list(v.classes)
        self._cartoon([pal.classes.get(c, pal.protein) for c in cls])
        for name, radius in (("port", 0.75), ("shared", 0.75),
                             ("bridge", 1.0)):
            self._spheres([i for i, c in enumerate(cls) if c == name],
                          pal.classes[name], radius)
        if self.opt.side_chains:
            self._add("sticks", [i for i, c in enumerate(cls)
                                 if c in ("core", "shared")],
                      colour=pal.classes["core"], radius=0.18)
        present = set(cls)
        self.legend = [(pal.classes[c], CLASS_TEXT[c])
                       for c in CLASS_ORDER if c in present]

    def _units(self):
        v, pal = self.view, self.pal
        colours = [pal.protein] * v.n_res
        for i, u in enumerate(v.unit_of):
            if u >= 0:
                colours[i] = pal.unit(u)
        self._cartoon(colours)
        by_unit = {}
        for i in range(v.n_res):
            if v.port_of[i] >= 0:
                by_unit.setdefault(int(v.port_of[i]), []).append(i)
        for u, idx in by_unit.items():
            self._spheres(idx, pal.unit(u), 0.75)
        bridges = [i for i, c in enumerate(v.classes) if c == "bridge"]
        self._spheres(bridges, pal.classes["bridge"], 1.0)
        if self.opt.side_chains:
            for u in v.units:
                self._add("sticks", u["core"], colour=pal.unit(u["id"]),
                          radius=0.18)
        self.legend = [(pal.unit(u["id"]), f"unit {u['id']} "
                        f"({len(u['core'])})") for u in v.units]
        if by_unit:
            self.legend.append(("#888888", "sphere: port of that unit"))
        if bridges:
            self.legend.append((pal.classes["bridge"], "bridge"))
        self.legend.append((pal.protein, "in no unit core"))
        if self.opt.show_links:
            self._links([u["core"] for u in v.units],
                        [u["id"] for u in v.units])

    def _consensus(self):
        v, pal = self.view, self.pal
        colours = [pal.protein] * v.n_res
        for i, g in enumerate(v.consensus_index()):
            if g >= 0:
                colours[i] = pal.unit(g)
        self._cartoon(colours)
        if self.opt.side_chains:
            for g, members in enumerate(v.consensus):
                self._add("sticks", members, colour=pal.unit(g),
                          radius=0.18)
        self.legend = [(pal.unit(g), f"group {g} ({len(m)})")
                       for g, m in enumerate(v.consensus)]
        self.legend.append((pal.protein, "no group (average co-membership "
                            f"< {v.threshold:.0%} or in a core in < half "
                            "the seeds)"))
        if self.opt.show_links:
            self._links(v.consensus, list(range(len(v.consensus))))

    def _scores(self):
        mode, pal = self.opt.mode, self.pal
        vals = self.view.scores(mode, self.other)
        if mode == ColourMode.CHANGE:
            stops = pal.stops(change=True)
            colours, lo, hi = ramp(vals, stops, pal.no_value, lo=0.0)
        elif mode in (ColourMode.STABILITY, ColourMode.ASSIGNED):
            stops = pal.stops()
            colours, lo, hi = ramp(vals, stops, pal.no_value, 0.0, 1.0)
        else:
            stops = pal.stops()
            colours, lo, hi = ramp(vals, stops, pal.no_value)
        self._cartoon(colours)
        self.gradient = (stops, lo, hi, mode.value)
        self.legend = [(pal.no_value, "no value")]

    def _links(self, groups, ids):
        v = self.view
        links = v.links(groups)
        top = max(1e-9, links[0][2]) if links else 1.0
        for a, b, value in links:
            p, q = v.centroid(groups[a]), v.centroid(groups[b])
            d = q - p
            n = float(np.linalg.norm(d)) or 1.0
            self._add("arrow", start=tuple(map(float, p + d * 2.0 / n)),
                      end=tuple(map(float, q - d * 2.0 / n)),
                      radius=round(0.25 + 0.5 * value / top, 3),
                      colour=self.pal.unit(ids[a]))
        for g, members in zip(ids, groups):
            self._add("ball", start=tuple(map(float, v.centroid(members))),
                      radius=1.2, colour=self.pal.unit(g))
        self.legend.append(("#555555", "arrow: strongest third of unit "
                            "links"))

    def _selection(self):
        v, pal = self.view, self.pal
        if self.opt.partners:
            self._spheres(self.opt.partners, pal.partners, 0.55)
            self.legend.append((pal.partners,
                                "strongest partners of the first selected"))
        if not self.opt.selection:
            return
        self._add("sticks", self.opt.selection, radius=0.2)
        self._spheres(self.opt.selection, pal.selection, 1.0)
        self.legend.append((pal.selection, "selected"))
        if self.opt.labels:
            for i in self.opt.selection:
                self._add("label", (i,), text=v.label(i))

    def build(self):
        """Fill ``items`` and ``legend`` from the options; return self."""
        self.items, self.legend, self.gradient = [], [], None
        self._cartoon([self.pal.protein] * self.view.n_res)
        mode = self.opt.mode
        if mode == ColourMode.CLASSES:
            self._classes()
        elif mode == ColourMode.UNITS:
            self._units()
        elif mode == ColourMode.CONSENSUS:
            self._consensus()
        elif mode in SCORE_MODES:
            self._scores()
        self._selection()
        return self

    # ---- 3Dmol.js ----------------------------------------------------------

    def _sel(self, indices, atom=None):
        """3Dmol selections for residue indices, one per chain."""
        by_chain = {}
        for i in sorted(set(indices)):
            num = int(re.match(r"-?\d+", self.view.pdb_resi[i]).group())
            by_chain.setdefault(self.view.chain[i], []).append(num)
        out = []
        for chain, resi in by_chain.items():
            s = {"resi": resi}
            if chain:
                s["chain"] = chain
            if atom:
                s["atom"] = atom
            out.append(s)
        return out

    def _js(self, it):
        v = self.view
        out = []
        if it.kind == "cartoon":
            for s in self._sel(it.indices):
                out.append(f"v.setStyle({json.dumps(s)},"
                           f"{json.dumps({'cartoon': {'color': it.colour}})});")
        elif it.kind == "spheres":
            for s in self._sel(it.indices, atom="CA"):
                style = {"sphere": {"color": it.colour, "radius": it.radius}}
                out.append(f"v.addStyle({json.dumps(s)},"
                           f"{json.dumps(style)});")
        elif it.kind == "sticks":
            stick = {"radius": it.radius}
            if it.colour:
                stick["color"] = it.colour
            else:
                stick["colorscheme"] = {"prop": "elem", "map": {
                    "C": self.pal.selection, "N": "#3050F8",
                    "O": "#FF0D0D", "S": "#FFFF30", "H": "#FFFFFF"}}
            for s in self._sel(it.indices):
                s = dict(s, **{"not": {"atom": ["N", "C", "O"]}})
                out.append(f"v.addStyle({json.dumps(s)},"
                           f"{json.dumps({'stick': stick})});")
        elif it.kind == "label":
            x, y, z = map(float, v.xyz[it.indices[0]])
            label = {"position": {"x": x, "y": y, "z": z}, "fontSize": 12,
                     "fontColor": "black", "backgroundColor": "white",
                     "backgroundOpacity": 0.75, "borderThickness": 0}
            out.append(f"v.addLabel({json.dumps(it.text)},"
                       f"{json.dumps(label)});")
        elif it.kind == "arrow":
            arrow = {"start": dict(zip("xyz", it.start)),
                     "end": dict(zip("xyz", it.end)), "radius": it.radius,
                     "radiusRatio": 2.0, "mid": 0.8, "color": it.colour}
            out.append(f"v.addArrow({json.dumps(arrow)});")
        elif it.kind == "ball":
            ball = {"center": dict(zip("xyz", it.start)),
                    "radius": it.radius, "color": it.colour}
            out.append(f"v.addSphere({json.dumps(ball)});")
        return out

    def _legend_html(self):
        items = "".join(
            f'<div><span class="sw" style="background:{c}"></span>'
            f"{html.escape(t)}</div>"
            for c, t in self.legend
        )
        if self.gradient:
            stops, lo, hi, title = self.gradient
            items = (
                f"<div><b>{html.escape(title)}</b></div>"
                f'<div class="bar" style="background:linear-gradient(to '
                f'right,{",".join(stops)})"></div><div class="ends"><span>'
                f"{lo:.2f}</span><span>{hi:.2f}</span></div>" + items
            )
        return f'<div id="legend">{items}</div>'

    def _script_tag(self):
        if self.js:
            return "<script>" + Path(self.js).read_text() + "</script>"
        return f'<script src="{JS_URL}"></script>'

    def html(self):
        """Return the 3Dmol.js page: view, legend and drawing commands."""
        if not self.items:
            self.build()
        body = "\n".join(c for it in self.items for c in self._js(it))
        focus = (self._sel(self.opt.selection)
                 if self.opt.selection and self.opt.zoom_to_selection
                 else [])
        zoom = (f"v.zoomTo({json.dumps(focus[0])}); v.zoom(0.6);"
                if focus else "v.zoomTo();")
        bg = self.pal.background
        return f"""<!doctype html><html><head><meta charset="utf-8">
{self._script_tag()}
<style>
html,body{{margin:0;padding:0;background:{bg};font-family:Arial,Helvetica,
sans-serif}}
#v{{position:relative;width:100%;height:{self.opt.height}px}}
#legend{{position:absolute;top:8px;left:8px;z-index:10;font-size:12px;
background:rgba(255,255,255,.85);padding:6px 8px;border-radius:4px;
max-width:46%;line-height:1.5}}
.sw{{display:inline-block;width:12px;height:12px;margin-right:6px;
vertical-align:-1px;border:1px solid #999;border-radius:2px}}
.bar{{height:10px;width:160px;border:1px solid #999;margin-top:2px}}
.ends{{display:flex;justify-content:space-between;width:162px;
font-size:11px}}
</style></head><body>
<div id="v">{self._legend_html()}</div>
<script>
const v = $3Dmol.createViewer(document.getElementById("v"),
  {{backgroundColor: "{bg}"}});
v.addModel({json.dumps(self.view.structure_text)}, "pdb");
{body}
{zoom}
v.render();
</script></body></html>"""

    # ---- PyMOL -------------------------------------------------------------

    def _psel(self, indices, obj="prot"):
        by_chain = {}
        for i in sorted(set(indices)):
            by_chain.setdefault(self.view.chain[i], []).append(
                self.view.pdb_resi[i])
        parts = [(f"(chain {c} and " if c else "(") + "resi "
                 + "+".join(r) + ")" for c, r in by_chain.items()]
        return f"{obj} and (" + " or ".join(parts) + ")" if parts else "none"

    def pml(self, obj="prot"):
        """Return a PyMOL script drawing the same scene, same colours.

        It loads the structure from its absolute path; ray-trace with
        ``png file.png, width=2400, height=1800, dpi=300, ray=1``.
        """
        if not self.items:
            self.build()
        names = {}

        def cname(hexcol):
            if hexcol not in names:
                names[hexcol] = f"pdu_c{len(names)}"
            return names[hexcol]

        body = []
        w = body.append
        for it in self.items:
            if it.kind == "cartoon":
                w(f"color {cname(it.colour)}, {self._psel(it.indices, obj)}")
            elif it.kind == "spheres":
                sel = f"({self._psel(it.indices, obj)}) and name CA"
                w(f"show spheres, {sel}")
                w(f"set sphere_scale, {it.radius:.2f}, {sel}")
                w(f"color {cname(it.colour)}, {sel}")
            elif it.kind == "sticks":
                sel = (f"({self._psel(it.indices, obj)}) and not "
                       "name N+C+O")
                w(f"show sticks, {sel}")
                w(f"set stick_radius, {it.radius:.2f}, {sel}")
                col = it.colour or self.pal.selection
                w(f"color {cname(col)}, ({sel}) and elem C")
                w(f"util.cnc ({sel})")
            elif it.kind == "label":
                w(f'label ({self._psel(it.indices, obj)}) and name CA, '
                  f'"{it.text}"')
        cgo = [it for it in self.items if it.kind in ("arrow", "ball")]
        head = [
            f"# PDU viewer scene: {self.view.name}, {self.opt.mode.value}",
            "# Ray-trace: png scene.png, width=2400, height=1800, dpi=300,"
            " ray=1",
            "reinitialize",
            f"load {self.view.structure.resolve()}, {obj}",
            "hide everything",
            f"show cartoon, {obj}",
            "set ray_shadow, 0",
            "set ray_trace_mode, 1",
            "set antialias, 2",
            "set label_size, 14",
            "set label_color, black",
            "set cartoon_transparency, 0",
        ]
        cols = [f"set_color {n}, [{', '.join(f'{x / 255:.4f}' for x in _rgb(h))}]"
                for h, n in names.items()]
        cols.append(f"set_color pdu_bg, [{', '.join(f'{x / 255:.4f}' for x in _rgb(self.pal.background))}]")
        tail = []
        if cgo:
            tail += ["python", "from pymol.cgo import COLOR, CONE, CYLINDER, SPHERE",
                     "from pymol import cmd", "g = []"]
            for it in cgo:
                r, gr, b = (x / 255 for x in _rgb(it.colour))
                c = f"{r:.3f}, {gr:.3f}, {b:.3f}"
                if it.kind == "ball":
                    x, y, z = it.start
                    tail.append(f"g += [COLOR, {c}, SPHERE, {x:.2f}, "
                                f"{y:.2f}, {z:.2f}, {it.radius:.2f}]")
                else:
                    p, q = np.array(it.start), np.array(it.end)
                    h = p + (q - p) * 0.8
                    tail.append(
                        f"g += [CYLINDER, {p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f},"
                        f" {h[0]:.2f}, {h[1]:.2f}, {h[2]:.2f}, {it.radius},"
                        f" {c}, {c}, CONE, {h[0]:.2f}, {h[1]:.2f}, {h[2]:.2f},"
                        f" {q[0]:.2f}, {q[1]:.2f}, {q[2]:.2f},"
                        f" {2 * it.radius}, 0.0, {c}, {c}, 1.0, 0.0]")
            tail += ["cmd.load_cgo(g, 'pdu_links')", "python end"]
        tail += ["bg_color pdu_bg", f"orient {obj}"]
        return "\n".join(head + cols + body + tail) + "\n"
