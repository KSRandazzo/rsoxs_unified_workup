# Portable anisotropy summary notebook

Open `notebooks/summarize_anisotropy.ipynb`. Basic browsing/plotting dependencies
are listed in `requirements-browse.txt`; the full processing environment and
PyHyperScattering are not required. All helpers are embedded, so the notebook
can be copied elsewhere with access to the saved results folder.

The chunks are: setup → refresh/filter/catalog → load energies → choose sectors
and calculate → plot. Defaults select the latest `ksr` repeats exports with the
exact `2026apr` scan-set token, including drafts, at 284.8 and 286 eV. Latest is
per scan set, matching `browse_results`; if long scans are also selected they
are retained separately rather than competing with repeats.

The catalog reports saved Mw, wash state, NP diameter and configured centers
for each pair. New schema-10 exports supply fitted medians directly in
`manifest.json` and matching Zarr metadata, independently of notebook outputs.
Older exports fall back to explicit fit-review output in an archive whose
notebook and manifest hashes match the export. Missing medians stay missing.
Configured-without-fit selections are marked as not fitted, never assigned a
fictitious fitted median. No current TOML or CSV is consulted.

Only `scan_products.clean` and `q_cap` at the requested energies are opened.
The two acquisitions' minimum q cap is enforced per energy. Coordinates and
native grids are preserved; no interpolation or averaging over energy/q occurs.
The default nearest-energy tolerance is 0.05 eV; actual selected energies are
printed and a more distant match is rejected.

Enter `CHI_CENTERS_DEG` and `CHI_HALFWIDTHS_DEG` separately for `0/90` and
`45/135`. Wedges wrap periodically and use half-open endpoints. Halfwidths are
limited to `(0, 45]` to avoid overlap with DeLongchamp's orthogonal wedge. Ambiguous
parallel/perpendicular sector centers are rejected.

- Pointwise is the signed mean of pointwise A over the selected wedge only.
- DeLongchamp is the cross ratio of four raw-clean sector means from
  that wedge and its +90-degree companion, with common support between scans.
- PyHyperScattering is the normalized difference of two normalized sector means
  in the selected wedge; its center determines the selected sector.

Pointwise and PyHyperScattering recalculate ring normalization from saved azimuthal bounds
at each energy/q. Legacy exports use their explicitly saved half-ring settings;
missing normalization settings cause an error, not an inferred window.
DeLongchamp requires all four means to be finite and positive. Invalid normalized
difference denominators produce NaN. The input `clean` and saved files are never
modified, and no periodic-fit data enters any estimator.

Each pair has a comparison figure with methods in three rows and energies in
columns. Samples retain their colors; a single legend is placed to the right.
Each sample label lists saved Mw in g/mol and NP diameter in nm. Only explicitly
washed samples get a "washed" suffix; unwashed samples have no wash-state text.
Missing Mw/diameter is labeled "not recorded"; nothing is inferred from a name.
Bare NP controls (explicit `polymer=none` plus a recorded diameter) instead
show `Bare NPs`, their diameter and the existing baked/unbaked preparation note;
they do not have an invented or "not recorded" polymer Mw. Polymer-only
specimens are not assigned an NP diameter. See [sample_presentation.md](sample_presentation.md).

The catalog and legends also use verified post-export metadata revisions.
CSV/TOML edits alone are not retroactive: publish an explicit update through
the browser first, then refresh this notebook's catalog and rerun its summary
plots. See [export_metadata_updates.md](export_metadata_updates.md).
Limits, figure size, line width, theme and legend size are editable in the plot
cell. Refresh/load after creating more exports; nothing updates automatically.

## Final detector-image reviews

The final chunk reconstructs the pair's dark/beamstop/border, saturation and
center masks from saved raw detector images, complete dark stacks and mask
settings. These existing exports contain sufficient inputs even though the
final pixel mask itself was not exported. No current TOML is read, no integration
is run, and no data or workup code is changed.

Before displaying a pair, reconstruction is verified against both original
masked-image fingerprints recorded with DeLongchamp, at its saved overlay energy.
Other selected energies use the same verified recipe with their energy-specific
mask components. Missing metadata or a fingerprint mismatch causes that pair
to be reported/skipped; raw images and approximate masks are never substituted.

Every selected sample/pair gets a figure with polarization rows and energy
columns. Overlays use the summary's recorded native-bin selectors, usable
support and per-energy q cap, not a new sector drawn from input settings.
Pink outlines the selected usable-pixel union for Pointwise, DeLongchamp and
PyHyperScattering; teal outlines the +90-degree companion for DeLongchamp only.
There is no shading or tint over the detector intensities. The intensity colors
match the workup final masked-image review: jet, logarithmic 10–1,000,000 counts
by default, with masked pixels transparent on the dark background.
These are pixel-center/bin projections, not exact CSR pixel-splitting weights.
Untilting is required for this portable NumPy projection, matching these April
exports; tilted geometries are explicitly reported/skipped.

Image color limits, figure size and companion visibility are editable in the
last cell. Images are processed one pair at a time; only a small review report
is retained. Rerun this cell after changing the selected calculation wedges.
