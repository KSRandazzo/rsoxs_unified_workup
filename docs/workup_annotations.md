# Workup bookkeeping and scan warnings

Each active processing TOML has an annotation-only section:

```toml
[workup]
status = "draft"  # TOML-only bookkeeping; ignored by exports and metadata updates.

[workup.warnings]
pol0 = ""
pol90 = "Low intensity; incomplete angular coverage above q=0.05"
pol45 = ""
pol135 = ""
```

No scan-number lookup is needed. The configuration resolves each note to its
actual run ID **and polarization**, so two polarizations within the same run
remain distinct. Empty strings, "none", and "n/a" mean no warning; scan records
and exports use the canonical string "none" and an explicit presence flag.
Nonempty notes for absent polarizations, invalid keys, nontext notes, and
unrecognized statuses are rejected before data loading.

All active TOMLs start as draft with empty warnings. Existing scientific
settings and the archived legacy TOML are unchanged. A warning does not exclude
pixels, change a fit, or prevent saving; a final workup can still have warnings.
Absence of a warning means none was entered, not proof that a scan is flawless.

Set draft while experimenting and final when you consider the current workup
complete. This is manual bookkeeping: changing another parameter does **not**
automatically reset final. When revising your analysis, reset the relevant TOMLs
to draft. This status is separate from the existing export `review_status` and
never bypasses beam-center or anisotropy-review guards or approves an export.

The setup cell displays the status and notes. The save cell rereads the TOML,
checks numerical settings, and refreshes annotations without reprocessing
arrays. Annotation-only edits do not invalidate integration, normalization,
fitting, or review tokens. Reusing a final label remains your decision.

Each new export snapshots warning `workup_metadata` in its manifest, including every
logical scan's `scan_id`, `polarization_deg`, `warnings`, and `has_warning`.
Per-scan Zarr dataset attributes carry the individual note;
pair datasets carry both members' warning records. New annotation snapshots use
neutral `workup_status="draft"` and `status_recorded=false` fields only to remain
compatible with earlier schemas; they do not copy or classify the TOML's status.
The original TOML settings
remain in the saved configuration. Old exports are not rewritten or relabeled
when current TOMLs change. Old unannotated exports appear as `not_recorded`,
not final and not a verified absence of warnings.

The catalogs display `scan_warnings` and `has_warnings`. `workup_status`, when
present on an older export, is its historical label, not today's TOML status.
The catalog API retains its historical-status filter for older callers, but
the notebooks no longer offer it as a current-workup filter.

The experimental data-backed HTML report displays historical labels and a visible
warning message on each figure card, read from that figure's saved export.
Warnings are shown as plain text, not HTML. Existing generated HTML files and
other report templates are not rewritten by installation; rebuild the new
data-backed report after saving a workup to include the new metadata.

Post-export metadata updates allow warnings and CSV descriptors, not TOML status.
Changing draft/final alone creates no revision. Existing saved labels and earlier
metadata revision histories are preserved. Status changes are for organizing
your current TOML files only, not for modifying or approving saved results.
