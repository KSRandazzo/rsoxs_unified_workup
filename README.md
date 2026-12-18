# RSoXS Unified Workup

A reusable and reproducible workflow for processing RSoXS scans without duplicating notebooks.

The raw data in `../sst1_2026apr` will remain unchanged and will not be stored in this Git repository.

## Current configuration and notebooks

Maintain sample metadata in `config/samples.csv` and scan sets/run IDs in
`config/scan_sets.csv`. Each scan set also needs a processing TOML under
`config/processing/`. Scans, standard polarization pairs, and sectors are
generated in memory; the former linked CSVs are archived in `config/legacy/`
and should not be edited for new workups. See [configuration instructions](docs/compact_configuration.md).

`notebooks/workup.ipynb` performs processing, reviews, and verified Zarr
exports. Configured-center approval without fitting and PNG figure archives
are supported; see [figure archive instructions](docs/notebook_figure_archives.md).

`notebooks/browse_tiled.ipynb` searches the live Tiled beamline scan catalog
using your BNL account. It reads scan metadata only (no detector images),
with editable proposal/cycle/sample filters and a scrollable table.
Use the processing environment for this notebook.

`notebooks/browse_results.ipynb` is an independent, read-only saved-results
reader. It does not require the workup package or processing environment.
Use an environment with `requirements-browse.txt` dependencies. It includes
filters for the beam-centering mask reflection setting saved in each export.
See [portable browser instructions](docs/portable_results_browser.md).

For explicit post-export descriptor/warning corrections, use the optional
preview/confirm cells in the browser. Original scientific exports remain
unchanged; see [metadata updates](docs/export_metadata_updates.md).

The notebook's anisotropy-versus-energy review first averages signed
pointwise anisotropy over chi, optionally takes the absolute value, and
then averages or sums across a chosen q range. User-defined vertical energy
markers aid comparison. See [energy-summary instructions](docs/absolute_pointwise_energy_summary.md).

Saved data and figures live under `results/`, which is excluded from Git.
New exports are drafts; explicit per-export review makes them approved. The
browser currently defaults to all review statuses so drafts are visible;
select `REVIEW_STATUS = "approved"` for approved-only browsing. Historical workflow-development exports
can be segregated under `results_development/` without deletion. See
[results review and development archives](docs/results_review.md).
Both result locations require a separate backup; Git does not store their data.
Committing code/configuration does not back up those exports.

Generated HTML report snapshots live under `reports/`, also excluded from
Git. Ordinary figure galleries go in `reports/figure_review/`; analysis reports
such as `anisotropy_stories.html` and `upenn_summaries.html` stay at the top level.
They do not refresh automatically; retain a separate backup if needed.
