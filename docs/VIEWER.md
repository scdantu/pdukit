# Interactive viewer (`pdu view`)

Look at a run's units, residue classes and membership scores on the
structure, with the co-membership map and a residue table linked to it.

```bash
pip install 'pdukit[view]'          # streamlit, plotly, pandas
pdu view RUN_DIR [RUN_DIR ...] --pdb protein.pdb
pdu view results/ --pdb syt_c2a.pdb --first-residue 140   # every run in a folder
```

A browser tab opens (http://localhost:8501).  The structure must be the one
the runs were made from (same number of residues).  `--first-residue N`
numbers the residues from N when the file starts at 1.  The 3D view loads
3Dmol.js from a CDN; offline, pass a local copy with `--js 3Dmol-min.js`.

## What it shows

| Colour by | Meaning |
|---|---|
| Residue classes | core, shared (in two cores), port, bridge, not assigned; ports, shared and bridges also as spheres |
| Units (this run) | each unit core in its colour, ports as spheres in their unit's colour, bridges magenta |
| Units (consensus over seeds) | consensus groups by average linkage on 1 - co-membership: residues in a core in at least half the seeds, merged while their average co-membership is at least the slider value (default 0.5), groups of four or more; the same groups as `pdu ensemble` |
| Partner stability over seeds | 1 = same partners in every seed |
| Share of seeds in a core | how often the residue belongs to any core |
| Affinity margin | change in inflow (nu_in) for the best minus the second unit |
| Co-membership change vs run B | per residue, mean absolute difference of co-membership to run B |

The last four need a run made with `--ensemble-repeats` (and the
affinity record); runs without them show "no value".

## Selecting residues

One selection links everything: type residues (`99, 103-107`), click a cell
of the co-membership map (selects both residues) or tick rows in the
residue table.  Selected residues are drawn as sticks with labels; the up
to 20 residues most often in a core with the first one are shown as grey
spheres.  "Unit links" draws arrows between unit centres for the strongest
third of the unit-to-unit couplings (mean rho from one core into the
other).

## Colours

The **Colours** panel (under "Colour by") changes every colour the viewer
uses: protein, background, each residue class, each unit or consensus
group, the selection and its partners, the score and change gradients and
the map colours.

- Presets: pdukit, Okabe-Ito (colour-blind safe), Tableau 10, Pastel,
  Muted (print).  Pick one, then change single colours.
- **Save colour scheme** writes a `.json` file; **Load a colour scheme**
  reads it back, so a figure set keeps the same colours.
- **Reset colours** returns to the preset.
- Sphere size is in the main options.

## Downloads

- Residue table (CSV).
- The current 3D view (HTML, opens in any browser).
- **For PyMOL (.pml, same colours)**: the same scene as a PyMOL script
  (cartoon colours, port/bridge/partner spheres, selected residues as
  sticks with labels, unit arrows).  Open it in PyMOL (`@scene.pml`),
  set the view, then ray-trace:
  `png scene.png, width=2400, height=1800, dpi=300, ray=1`.
