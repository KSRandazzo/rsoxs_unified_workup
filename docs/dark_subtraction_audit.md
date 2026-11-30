# Before-dark images and actual subtraction provenance

The workup now loads with `capture_dark_audit=True`. It performs the installed
SST1RSoXSDB loader's existing numerical operations once per physical run, with
capture hooks for the primary image and the actual nested dark-subtraction
operation. The installed library is not edited on disk or globally, and no
background offset, dark scaling, negative-pixel policy, or anisotropy calculation
is changed by this addition.

Unknown frame-combination/subtraction implementations are refused until the
adapter is reviewed. The loader version and source hash are recorded. The audit
currently supports the workup's `dark_subtract=True`, `corr_mode="none"` path.
It records the pedestal rather than assuming it is zero.

## Meaning of the arrays

- `data`: the existing loaded, dark-subtracted detector image. It is not the
  untouched beamline acquisition. It retains its original numerical values,
  including ordinary negative residuals, before workup masking.
- `data_before_dark`: the actual before-dark operands in the same exported
  detector-image representation. The loader first averages subexposures along
  `dim_0` when applicable, converts to integer, subtracts the selected dark, then
  sums `dim_0`. This array uses that final representation to make the bookkeeping
  identity directly checkable. Individual untouched subexposures are **not**
  additionally archived; input shape, dtype, count and combination policy are
  explicitly recorded.
- `darks`: an independent snapshot of the complete dark stack that actually
  supplied the subtraction. A deliberate later refetch must match this stack.
- `dark_subtraction`: an xarray Dataset of per-image dark selections, timestamps,
  source-frame indices, combination weights, pedestal contributions, and
  reconstruction diagnostics.

The actual `dark_id` selected by the loader is captured. Its current rule is
the last dark in source-array order with a timestamp strictly earlier than the
image. This is **not** replaced with a first-frame assumption or a newly chosen
"closest" dark. The existing separate dark-integration plot still uses the
first dark; the new audit figure displays the actual applied contribution.

## Verification and review

The new notebook section lies after the dark-stack/histogram review and before
static-mask construction. Every frame must satisfy:

```
data_before_dark + pedestal_per_pixel - applied_dark == data
```

The applied dark is constructed from the captured dark-frame index, the saved
stack, and recorded combination weight. It is not defined by subtracting the
two image arrays. Comparisons check the frame identities, exact coordinates,
timestamps, finite/nonfinite support and numerical residuals. Tolerances are
`atol=1e-9`, `rtol=1e-12`, accommodating roundoff without changing image values.
Verification is repeated before an audited export.

The four-panel review shows before-dark image, actual applied dark,
dark-subtracted image, and reconstruction residual. The first two use the same
linear grayscale limits; the latter two use signed diverging colors. Negative
residuals are visible, and no detector/workup mask is applied to these panels.
The display percentile is editable in the cell and does not change saved data.
The figure is archived under the descriptive name
`dark-subtraction-operands-and-reconstruction-review`.

**Passing this test validates bookkeeping only. It does not show that the dark
was physically appropriate, exposure-matched, free of drift, or low-noise.**
The existing negative-pixel masking rule is unchanged and can be investigated
later against these saved before-mask arrays.

## Export layout and metadata

Audited saves use schema 11. Alongside `data`, `darks`, and `final_mask`:

```
pairs/<pair_id>/scans/<scan_id>/data_before_dark
pairs/<pair_id>/scans/<scan_id>/dark_subtraction
```

Within-run polarization stacks append `polarizations/<pol>` to the scan path,
as for the existing detector exports. Each member has its own frame mapping.
No array is aligned or averaged across polarization members during export.
Pandas MultiIndex levels are reset for Zarr without changing frame order.
Dark index 0 is a valid value and is not stored as a missing-value sentinel.

`manifest.json` includes `dark_subtraction_audits`, with the actual per-frame
mapping, energies, reconstruction status and matching provenance. The dataset
attributes retain the same provenance. It includes run UID/ID, detector,
selection rule, image/dark timestamps, loaded exposure metadata, source numeric
representation and loader settings/version/source hash. Relevant small exposure,
readout/gain/temperature/binning/overload fields from primary/dark/baseline
streams are saved with values and coordinates when available. Missing units or
fields are reported as unavailable rather than inferred.

Original event timestamps remain numeric Unix seconds; UTC reference information
is recorded separately to avoid unwanted CF time decoding on Zarr reopening.
The notebook table formats them as UTC dates for inspection.

Legacy records without capture remain schema 10; no before-dark data or
subtraction provenance is invented. Existing saved exports and reports are not
migrated, rewritten, or rebuilt. The new before-dark array adds one full detector
stack to audited exports; applied dark images are reconstructed from the saved
stack/mapping rather than duplicated at every energy.

## Starting a new audited workup

After installing, reopen the notebook from disk and use a fresh kernel, then
run from the scan-loading cell onward (or run normally from the top). Capture
must occur during loading, before masks/integration; an old in-memory `clean`
object cannot supply missing operands. Save into a new export version rather
than replacing earlier results.
