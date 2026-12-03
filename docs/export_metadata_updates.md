# Updating metadata after a workup

Changing `samples.csv` or a TOML does **not** retroactively edit existing exports.
To deliberately revise one saved version, use **Update saved presentation
metadata** in `browse_results.ipynb`, after selecting its exact `EXPORT_ROW`:

1. Edit/save CSV descriptors, or TOML `[workup.warnings]` entries.
2. Enable `PREVIEW_METADATA_UPDATE` and inspect every old/new value.
3. Enable `PUBLISH_METADATA_UPDATE`; type `update` to publish, anything else to cancel.
4. Refresh the catalog/filter cells and explicitly rebuild any HTML reports.

Both switches default to False. No workup rerun, reintegration, refitting or
beamline access is needed. Editing requires the local project/configuration
environment; portable reading of revisions still needs only pandas/stdlib.

## Allowed fields

Sample: `sample_name`, `specimen_description`, `diameter_nm`, `np_vendor`,
`mw_g_mol`, `mn_g_mol`, `pdi`, `polymer`, `wash_state`, and `notes`.
Numeric values must be positive finite numbers or missing. CSV units remain:
diameter in nm, Mw/Mn in g/mol, PDI dimensionless. Unknown CSV columns are not
automatically admitted. Sample IDs and scan/run IDs cannot be relabeled.

Workup: per-polarization warnings only. TOML `status` is local draft/final
bookkeeping and is ignored by metadata updates. A status-only edit produces no
revision; warning or descriptor revisions preserve any historical saved label.
New exports do not use the TOML status to classify results. The original
configuration snapshot still retains the raw TOML for provenance.
The current configuration must load successfully and
refer to the same sample AND run/polarization identities, including shared runs.

No centers, masks, geometry, flux/dark settings, normalization windows, q caps,
sector selections, fit parameters or plotting parameters are copied. The preview
warns if current processing/plotting settings differ from the saved configuration;
it still applies only the allowed descriptors/notes. Changing an analysis or a
selected energy window is not a metadata correction. Existing approval records
are unchanged; revised warnings should still inform scientific judgment.

## Records and integrity

Each confirmation creates a complete, append-only event in
`<exact-export>/metadata_updates/<UTC-timestamp>_<unique-id>.json`. It records
author, optional reason, old/new values, descriptor snapshot, original manifest
SHA256, prior revision SHA256, and source CSV/TOML paths and fingerprints.
These records travel with a copied/relocated export. Correct a mistake by
publishing another event, not editing/deleting an existing one.

New revision records use schema 2, which forbids changes to historical status
fields. Schema-1 histories remain readable and can receive new schema-2 revisions.

The manifest, Zarr data, PNG archives, numerical figure arrays and drawing
recipes remain unchanged. Effective metadata is a copy plus verified revisions,
not a rewritten scientific manifest. Hashes detect accidental changes and broken
chains; they are not digital signatures or access control.

Publication checks for a fresh preview, unchanged export/sources/history, an
exclusive lock and atomic no-overwrite publication. If anything changes, preview
again. Inspect whether another writer is active before removing a stale
`metadata_updates/.metadata.lock`; the updater never removes someone else's lock.

Catalog columns expose `metadata_update_status`, `metadata_revision`,
`metadata_updated_at_utc`, `metadata_updated_by`, `metadata_update_count`, and
`metadata_record`. A corrupt history stays in the catalog as **invalid**, with
original descriptors and a warning: latest-only cannot silently replace it with
an older scientific save. Editing and report rebuilding reject invalid histories.

## Figures and HTML

Summary legends, Mw/chemistry grouping, warnings and report captions use the
effective recorded metadata, never whatever CSV happens to exist at rebuild
time. Report payloads retain the exact revision ID and provenance.

Data-backed reports redraw recognizable sample text in captured SVG titles,
preserving numerical artist data, curves, meshes, clips, masks and axes. Text
stays in its original footprint, shrinking when necessary. Matching uses saved
names/descriptions and an explicitly recognized historical SiNP title spelling;
arbitrary old titles are not guessed. The report shows the effective descriptor
above each figure and records the number of labels redrawn. Unmatched text
retains its captured wording. Original PNGs cannot be relabeled this way; their
review report displays effective metadata above the historical PNGs.

Example rebuild commands from the project directory and processing environment:

```bash
# Latest data-backed figures; --all-samples includes DS and other samples.
python scripts/build_data_figure_report.py --all-samples --output reports/figure_review/data_figures.html

# KSR stories from saved clean data and report controls.
python scripts/build_ksr_reports.py --only stories

# Optional legacy PNG review, if those latest exports have PNG archives.
python scripts/build_ksr_reports.py --only figures
```

Installation/publication does not rebuild reports or write automatic updates.
Updates apply only to the selected saved version, not every export of that
sample or every future workup. There is no automatic batch write.
