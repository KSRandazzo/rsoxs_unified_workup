# Experimental data-backed figure reports

The `feature/data-backed-figure-reports` experiment keeps the existing scientific
Zarr export and PNG figure archive unchanged. Numerical capture is opt-in outside
the experimental notebook. In this notebook the setup cell enables it with
`CAPTURE_FIGURE_DATA = True`.

## Trying it

Start a fresh kernel and run one workup from the setup cell. Every existing
`show_named_figure` call captures its actual plotted values before display closes
the figure. This includes beam-center cost maps and fit curves; no fits are rerun
by export or by HTML. Ordinary notebook plots still appear normally.

After the scientific save, the new last cell writes:

- `<export>/figure_data/figure_data_manifest.json`: names, context, axes, plot
  source, vector drawing recipes, normalization/colormap metadata and arrays.
- `<export>/figure_data/arrays/*.bin.gz`: lossless, content-addressed numerical
  arrays, including masks, cost grids, observed/fitted line data, mesh geometry,
  and image input values. Repeated arrays are stored once within this archive.
- `<export>/figure_data/workup_sources.ipynb`: source snapshot without outputs.
- `<export>/figure_data/figure_data.py` and `figure_data_viewer.html`: the capture
  and browser-rendering code used by this archive, with recorded hashes.
- `reports/figure_review/<scan_set_id>_data_figures.html`: a self-contained offline report.

The old PNG archive cell is independent and now defaults to `SAVE_PNG_FIGURES = False`
on this experimental branch. Set it to `True` to keep a legacy PNG archive too.
No old PNGs, results, or HTML files are deleted. The new archive refuses to
overwrite an existing `figure_data` directory; rebuild the HTML directly from
that directory rather than creating another scientific save just to rebuild.

```python
figure_data.build_figure_report([save_summary["output_directory"]], DATA_REPORT_PATH)
```

The latest-April-KSR gallery can be regenerated explicitly with:

```bash
python scripts/build_data_figure_report.py
```

It selects the latest export per scan set across all review statuses, then April
2026 KSR samples. Missing archives are reported, not replaced by older versions.
The output is `reports/figure_review/data_backed_fig_review.html`; existing `all_fig_review.html`
and story reports are not changed. Pass `--all-samples` to include other samples.
An explicit `--output` path is still honored. Ordinary figure-review reports live
under `reports/figure_review/`; analysis reports remain directly under `reports/`.

## What is—and is not—saved

This is a hybrid numerical/vector recipe, not a pickled Matplotlib figure. The
browser draws vector paths for text/lines/patches and Canvas layers for numerical
images/meshes or large pixel-mask scatter overlays. Original image/mesh values and
line/scatter arrays are retained independently of drawing coordinates. For images,
the numerical RGBA render buffer is also saved to preserve interpolation, cropping,
log mapping, transparency and mask colors. It is not an intensity array; the
separate original array is the input quantity. Browser viewing requires no Python,
server, external assets, PNG archive, or access to the original results folder.

Names and legends are retained. Browse by figure name or scan set, hover heatmap
cells for values, and download a figure's numerical bundle. There is no automatic
refresh. A recent browser supporting Canvas, SVG foreignObject, and gzip
`DecompressionStream` is required. VS Code previews must allow scripts.

Only named figures produced after capture starts are available. Rerunning the
same plotting cell replaces its earlier snapshots when its kernel supplies a
stable cell identity, or its saved source matches a notebook cell. For frontends
without stable cell metadata, save cell-source edits before running them.
An error during capture blocks the numerical archive; normal notebook display
still proceeds. Correct and rerun the affected cell. Restarting the setup cell
or reloading `figure_data` resets capture, so don't reload that module mid-workup.

The export manifest hash ties the archive to one scientific save. It does **not**
prove every earlier review cell was rerun after a center/configuration change;
the captured arrays show what was actually plotted, not a reconstruction from
the final globals. No data is silently substituted from final results. Run a
complete fresh pass when a fully current review is needed. Existing exports
cannot recover beam-fit diagnostics that were never saved.

Unsupported artist/mesh features fail visibly rather than falling back to PNG.
The initial experiment is not a promise of byte-for-byte PNG equivalence, smaller
storage, arbitrary Matplotlib-object reconstruction, or editable fits. Drawing
recipes/arrays can be reused without Matplotlib; font outlines and vector layout
capture the initial appearance, with minor browser antialiasing differences.
PNG export remains available while coverage and report size are evaluated.

An explicit [metadata revision](export_metadata_updates.md) can update report
descriptors, warnings and recognizable captured sample titles during rebuild,
without changing any archived scientific or figure data. Unmatched titles
retain historical wording; the effective metadata and revision are displayed
above the figure. Existing HTML files are not refreshed automatically.
