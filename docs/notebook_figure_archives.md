# Figures associated with a saved workup

Run the figure-archive cell after the Zarr save and export-verification cells.
First save `notebooks/workup.ipynb` with its outputs retained (Ctrl+S). Do not
clear outputs until after archiving. No integration, fitting, normalization,
or plotting cells need to be rerun merely to extract their saved PNG outputs.

The destination comes from the current kernel's `save_summary`, not from the
latest folder on disk or a hard-coded sample/run:

```text
results/runs/<export timestamp>/<scan_set_id>/
├── manifest.json
├── workup.zarr/
└── figures/
    ├── dark-frame-histograms__scan-67456.png
    ├── pointwise-anisotropy-energy-map-and-q-traces__<pair-and-mode>.png
    ├── ...
    ├── workup.ipynb
    └── figure_manifest.json
```

`workup.ipynb` is an exact snapshot of the saved notebook. The figure index
records the export timestamp, scan-set ID, source notebook path, source cell
IDs/numbers, and SHA-256 hashes of the original export manifest, notebook, and
each PNG. Relative links to `../manifest.json` and `../workup.zarr` remain
usable if the whole export folder is moved. The original workup manifest and
Zarr store are not modified.

## Descriptive PNG names

Workup plotting functions attach a descriptive name to each notebook PNG
output. Filenames combine that name with the existing figure/axis titles,
which supply scan, polarization, pair, energy, or normalization context where
available. Examples include `dark-hot-pixel-mask-review`,
`beam-center-fit-search-review`, `ring-normalization-review`, and
`chi-averaged-pointwise-anisotropy-maps`. Names are made filename-safe;
long title context is shortened with a hash, and repeated names receive
`--02`, `--03`, etc. Every PNG remains a separate, unchanged image.

The figure index also stores the original descriptive name and full title
context alongside its source cell/output and image hash. This is labeling,
not a new scientific provenance guarantee. Changing plot colors, data, or
configuration is not part of naming a figure.

For a new plot written directly in a notebook cell, replace `plt.show()` with:

```python
from rsoxs_unified_workup.figures import show_named_figure

show_named_figure(fig, "descriptive-plot-name")
```

You can supply `context="pair_0_90; 284.8 eV"` instead of using the plot's
existing titles. The helper preserves the usual inline rendering and
background metadata; it does not install global display hooks. Save the
notebook after displaying figures so their naming metadata is on disk.
Older outputs without names retain `cell_001_output_001.png`-style filenames.
Naming is not retroactive: existing figure archives are never renamed, and
previously saved unnamed notebook outputs keep their legacy filenames.

Safety checks require agreement between the live configuration, the saved
export manifest, and the saved notebook's last successful workup-save output.
An unsaved notebook, changed configuration, different export, malformed PNG,
or incomplete Zarr store stops the archive before any figures are published.
If prompted to save the notebook, press Ctrl+S and rerun only the archive cell,
not the Zarr-save cell. Existing `figures/` archives are never overwritten.

For each new workup, restart the kernel and clear old notebook outputs before
running cells. Only keep plots that belong to the current workup. A raster
image does not reliably identify which inputs produced it: the archive checks
the export link, not the scientific provenance of every individual plot.
Skipping a plotting cell while retaining its output from an earlier workup
would archive that stale output too.

All stored `image/png` outputs are extracted at their existing resolution,
without resizing or recomputing the data. Interactive, HTML-only, SVG-only,
and widget-only outputs are not converted to PNG; they are listed separately
in the figure index and retained in the notebook snapshot. Interactive output
may still need its original software/kernel to work when reopening the copy.

The archive is optional and independent of a successful numerical export.
Its absence does not invalidate the Zarr results. It shares the export's
retention policy: `results/` is excluded from Git, so back up the complete
export folder separately.
