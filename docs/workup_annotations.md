# Workup bookkeeping and scan warnings

Each active processing TOML has an annotation-only section:

```toml
[workup]
status = "draft"  # "draft" or "final"; user bookkeeping, not scientific approval.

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

Each new export snapshots `workup_metadata` in its manifest, including every
logical scan's `scan_id`, `polarization_deg`, `warnings`, and `has_warning`.
Per-scan Zarr dataset attributes carry the individual note and status;
pair datasets carry both members' warning records. The original TOML settings
remain in the saved configuration. Old exports are not rewritten or relabeled
when current TOMLs change. Old unannotated exports appear as `not_recorded`,
not final and not a verified absence of warnings.

The browser and summary catalogs display `workup_status`, `scan_warnings`, and
`has_warnings`. The optional workup-status filter, like review-status filtering,
runs before choosing latest: selecting final can show an older final save even
when there is a newer draft. Without that filter, latest remains the latest save.

The experimental data-backed HTML report displays bookkeeping and a visible
warning message on each figure card, read from that figure's saved export.
Warnings are shown as plain text, not HTML. Existing generated HTML files and
other report templates are not rewritten by installation; rebuild the new
data-backed report after saving a workup to include the new metadata.
