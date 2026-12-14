"""Streamlit page behind ``pdu view`` (started by ``streamlit run``).

One shared selection links three views: picking residues in the
co-membership map, in the residue table or in the text box shows them
on the structure (sticks, labels) with the partners of the first one.

Arguments (after ``--``): RUN... --pdb FILE [--first-residue N] [--js F]
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from pdukit.errors import PduError
from pdukit.viz.viewer.model import (
    SCORE_MODES,
    ColourMode,
    RunView,
    find_runs,
)
from pdukit.viz.viewer.palette import (
    CLASS_KEYS,
    GRADIENTS,
    HEATMAPS,
    PRESETS,
    Palette,
)
from pdukit.viz.viewer.scene import SceneOptions, StructureScene


def parse_args(argv):
    """Return the viewer's arguments."""
    p = argparse.ArgumentParser(prog="pdu view")
    p.add_argument("runs", nargs="+")
    p.add_argument("--pdb", required=True)
    p.add_argument("--first-residue", type=int, default=None)
    p.add_argument("--js", default=None)
    return p.parse_args(argv)


@st.cache_resource(show_spinner="Reading the run ...")
def load(rundir, pdb, first_residue, threshold):
    """Read one run (cached for the session)."""
    return RunView(rundir, pdb, first_residue, threshold)


def headline(view):
    """Show the run's headline numbers."""
    s = view.summary()
    cols = st.columns(5)
    cols[0].metric("Lag", s["lag"], help="lag time tau")
    cols[1].metric("K", s["K"], help="slow modes per residue")
    if "cores_median" in s:
        cols[2].metric(
            "Cores per seed",
            f"{s['cores_median']:g}",
            help=f"median over {s['seeds']} seeds; range "
            f"{s['cores_min']}-{s['cores_max']}",
        )
        cols[3].metric("Residues in a core", f"{s['in_core']:.0%}")
        cols[4].metric("Partner stability", f"{s['stability']:.2f}",
                       help="median over residues; 1 = same partners in "
                       "every seed")
    else:
        cols[2].metric("Units", s["units"])
        cols[3].caption("single search: no seed ensemble in this run")


def colour_panel(n_units, slot):
    """Draw the colour controls in ``slot``; return the `Palette`."""
    with slot.expander("Colours", expanded=False):
        loaded = None
        up = st.file_uploader("Load a colour scheme (.json)", type="json",
                              key="pal_upload")
        if up is not None:
            try:
                loaded = Palette.from_json(up.getvalue().decode())
            except PduError as exc:
                st.error(str(exc))
        names = list(PRESETS) + (["loaded file"] if loaded else [])
        preset = st.selectbox("Preset", names,
                              index=len(names) - 1 if loaded else 0,
                              key="pal_preset")
        base = loaded if preset == "loaded file" else PRESETS[preset]
        tag = f"{preset}_{st.session_state.get('pal_reset', 0)}"

        def pick(col, label, value, key):
            return col.color_picker(label, value, key=f"{key}_{tag}")

        a, b = st.columns(2)
        protein = pick(a, "Protein", base.protein, "protein")
        background = pick(b, "Background", base.background, "bg")
        st.caption("Residue classes")
        cols = st.columns(3)
        classes = {
            k: pick(cols[i % 3], k, base.classes[k], f"class_{k}")
            for i, k in enumerate(CLASS_KEYS)
        }
        st.caption("Units and consensus groups")
        units = list(base.units)
        n = min(max(n_units, 1), 16)
        while len(units) < n:
            units += list(base.units)
        cols = st.columns(4)
        for k in range(n):
            units[k] = pick(cols[k % 4], str(k), units[k], f"unit{k}")
        a, b = st.columns(2)
        selection = pick(a, "Selected", base.selection, "sel")
        partners = pick(b, "Partners", base.partners, "partners")
        grads = list(GRADIENTS)
        gradient = st.selectbox("Score colours", grads,
                                index=grads.index(base.gradient),
                                key=f"grad_{tag}")
        change = st.selectbox("Change colours", grads,
                              index=grads.index(base.change_gradient),
                              key=f"cgrad_{tag}")
        heat = st.selectbox("Map colours", HEATMAPS,
                            index=HEATMAPS.index(base.heatmap),
                            key=f"heat_{tag}")
        pal = base.copy(
            name=preset, protein=protein, background=background,
            classes=classes, units=units, selection=selection,
            partners=partners, gradient=gradient, change_gradient=change,
            heatmap=heat,
        )
        st.download_button("Save colour scheme (.json)", pal.to_json(),
                           file_name="pdu_colours.json")
        if st.button("Reset colours"):
            st.session_state["pal_reset"] = (
                st.session_state.get("pal_reset", 0) + 1
            )
            st.rerun()
    return pal


def heatmap(view, other, change, key, scale="Blues"):
    """Show the co-membership map; return the residues picked in it."""
    import plotly.graph_objects as go

    m = view.membership
    if m is None:
        st.info("This run has no seed ensemble (run with --ensemble-repeats)")
        return []
    order = view.matrix_order()
    labels = np.array(view.labels())[order]
    C = m.comembership
    if change and other is not None and other.membership is not None:
        Z = (C - other.membership.comembership)[np.ix_(order, order)]
        colours, zmin, zmax = "RdBu_r", -1, 1
        title = f"C(A) - C(B), B = {other.name}"
    else:
        Z = C[np.ix_(order, order)]
        colours, zmin, zmax = scale, 0, 1
        title = "share of seeds in the same core (blank: never both in one)"
    fig = go.Figure(
        go.Heatmap(
            z=Z, x=labels, y=labels, colorscale=colours, zmin=zmin,
            zmax=zmax, hovertemplate="%{y} - %{x}: %{z:.2f}<extra></extra>",
            colorbar={"thickness": 10},
        )
    )
    fig.update_layout(
        title={"text": title, "font": {"size": 12}},
        height=560, margin={"l": 10, "r": 10, "t": 40, "b": 10},
        xaxis={"showticklabels": False}, yaxis={"showticklabels": False,
                                                "autorange": "reversed"},
    )
    event = st.plotly_chart(
        fig, on_select="rerun", selection_mode=("points",), key=key,
        use_container_width=True,
    )
    st.caption("Click a cell to select both residues; residues are ordered "
               "by consensus group.")
    picked = []
    where = {lab: i for i, lab in enumerate(view.labels())}
    for pt in (event.selection.points if event else []) or []:
        for axis in ("x", "y"):
            if pt.get(axis) in where:
                picked.append(where[pt[axis]])
    return picked


def main():
    """Lay out the page."""
    st.set_page_config(page_title="PDU viewer", layout="wide")
    args = parse_args(sys.argv[1:])
    runs = [str(r) for r in find_runs(args.runs)]
    st.session_state.setdefault("round", 0)
    k = st.session_state["round"]

    with st.sidebar:
        st.header("PDU viewer")
        run_a = st.selectbox("Run A", runs, format_func=lambda r: r.split("/")[-1])
        run_b = st.selectbox(
            "Run B (compare)", ["none"] + [r for r in runs if r != run_a],
            format_func=lambda r: r.split("/")[-1],
        )
        threshold = st.slider("Consensus: average co-membership at least",
                              0.3, 0.9, 0.5, 0.05,
                              help="groups are merged while their residues "
                              "share a core in at least this share of the "
                              "seeds on average (average linkage); residues "
                              "in a core in fewer than half the seeds join "
                              "no group")
        modes = [m for m in ColourMode]
        if run_b == "none":
            modes.remove(ColourMode.CHANGE)
        mode = st.radio("Colour by", modes, format_func=lambda m: m.value)
        colour_slot = st.container()
        show_links = st.checkbox("Unit links (arrows)", value=False)
        side_chains = st.checkbox("Side chains of unit cores", value=False)
        labels = st.checkbox("Label selected residues", value=True)
        show_partners = st.checkbox("Partners of the first selected",
                                    value=True,
                                    help="up to 20 residues most often in "
                                    "a core with it (>= 50% of seeds)")
        zoom = st.checkbox("Zoom to selection", value=False)
        sphere_scale = st.slider("Sphere size", 0.4, 2.0, 1.0, 0.1)
        st.divider()
        text = st.text_input("Select residues", key=f"text{k}",
                             placeholder="e.g. 99, 103-107")
        if st.button("Clear selection"):
            st.session_state["round"] = k + 1
            st.rerun()

    view = load(run_a, args.pdb, args.first_residue, threshold)
    other = (
        load(run_b, args.pdb, args.first_residue, threshold)
        if run_b != "none" else None
    )
    palette = colour_panel(
        max(len(view.units), len(view.consensus)), colour_slot
    )
    st.subheader(view.name + (f"  vs  {other.name}" if other else ""))
    headline(view)

    left, right = st.columns([3, 2])
    with right:
        tab_map, tab_res, tab_units = st.tabs(
            ["Co-membership", "Residues", "Units"]
        )
        with tab_map:
            change = other is not None and st.toggle("Show A - B",
                                                       value=False)
            picked = heatmap(view, other, change, key=f"hm{k}",
                             scale=palette.heatmap)
        with tab_res:
            table = view.table()
            if mode in SCORE_MODES:
                table[mode.value] = np.round(view.scores(mode, other), 3)
            ev = st.dataframe(
                table, on_select="rerun", selection_mode="multi-row",
                hide_index=True, key=f"tab{k}", height=520,
            )
            picked += list(ev.selection.rows) if ev else []
            st.download_button("Download table (CSV)",
                               table.to_csv(index=False),
                               file_name=f"{view.name}_residues.csv")
        with tab_units:
            st.dataframe(view.units_table(), hide_index=True)

    selection = sorted(set(view.parse(text)) | set(int(i) for i in picked))
    partners = (
        view.partners(selection[0]) if selection and show_partners else []
    )
    options = SceneOptions(
        mode=mode, selection=tuple(selection), partners=tuple(partners),
        show_links=show_links, side_chains=side_chains, labels=labels,
        zoom_to_selection=zoom, sphere_scale=sphere_scale,
    )
    scene = StructureScene(view, options, other=other, js=args.js,
                           palette=palette)
    page = scene.html()
    with left:
        components.html(page, height=options.height + 10)
        if selection:
            first = view.label(selection[0])
            st.caption(
                f"Selected: {', '.join(view.label(i) for i in selection)}. "
                f"Strongest partners of {first} (same core in >= 50% of "
                "seeds, up to 20): "
                + (", ".join(view.label(j) for j in partners) or "none")
            )
        a, b = st.columns(2)
        a.download_button("Download this 3D view (HTML)", page,
                          file_name=f"{view.name}_{mode.name.lower()}.html")
        b.download_button("Download for PyMOL (.pml, same colours)",
                          scene.pml(),
                          file_name=f"{view.name}_{mode.name.lower()}.pml")


main()
