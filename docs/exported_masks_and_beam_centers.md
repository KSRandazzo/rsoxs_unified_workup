# Final detector masks and fitted beam-center medians

Saves with the dark-subtraction audit use schema 11; legacy in-memory records
without that capture retain schema 10. See [dark_subtraction_audit.md](dark_subtraction_audit.md)
for before-dark images and actual applied-dark provenance. No reprocessing, center fitting, mask
reconstruction or figure archiving is performed by these export additions.
Existing exports are not edited or automatically migrated.

## Actual final detector masks

Every scan now includes a Zarr group alongside its original `data` and `darks`:

```
pairs/<pair_id>/scans/<scan_id>/final_mask
```

For a within-run polarization stack, the member-specific path is:

```
pairs/<pair_id>/scans/<scan_id>/polarizations/<polarization>/final_mask
```

The `final_mask` variable is the actual boolean mask from the scan record,
including the static dark/beamstop/border mask, saturation mask and
energy-dependent center mask. `True` means excluded and `False` means usable.
It retains the native frame/energy and detector coordinates, mask identifier,
center-mask settings/summaries and the approved center's pass identifier.
It is not remeshed, rebuilt from the TOML, averaged, or projected from χ/q.
Boolean False is stored as a valid value, not a missing-value sentinel.

The energy coordinate may be attached to `system` rather than being a dimension
itself. Pandas MultiIndexes are reset for Zarr, exactly as for saved raw images;
their levels are retained as coordinates and described in the group attributes.
Frame order is unchanged. Match the corresponding scan/polarization `data`
and `final_mask` groups before applying:

```python
with xr.open_zarr(store, group=data_group, consolidated=True, chunks=None) as raw_ds:
    data = raw_ds['data'].load()
with xr.open_zarr(store, group=mask_group, consolidated=True, chunks=None) as mask_ds:
    mask = mask_ds['final_mask'].load()

data, mask = xr.align(data, mask, join='exact', copy=False)
masked_data_final = data.where(~mask)
```

This reproduces the pre-integration final masked intensity, not the
dark-subtracted or integrated `clean(E, χ, q)` product. The full masked intensity
array is not duplicated in the export. A compact compressed boolean mask is
saved beside the already-exported original intensity array.

## Explicit fitted medians

The manifest has `beam_center_reviews[<pair_id>]`. The same record is stored in
the pair's `scan_products` group attributes as `beam_center_review`:

```json
{
  "selection_method": "fitted_review",
  "used_center": {"x": 473.05, "y": 514.75},
  "fitted_median": {"x": 473.05, "y": 514.80},
  "fit_pass_id": "the-current-fit-pass",
  "selection_pass_id": "the-current-fit-pass",
  "units": "pixel"
}
```

Numbers above are illustrative. The actual median is taken from the current
validated pair of fits, checked against the approved center, mask, pass and
settings. The fitted record also includes its difference from the used center
and the fine-step tolerance. Neither the TOML nor the integration center is
replaced with the fitted median.

For `configured_no_fit`, `fitted_median` and `fit_pass_id` are JSON `null` even
if an older fit happens to remain in the kernel. The used center and selection
pass are still saved. No fit is run during export, and an out-of-date fitted
record is rejected rather than used for a new save.

The summary catalog prefers this explicit metadata and checks manifest/Zarr
agreement. Older exports remain readable through the existing verified
archived-output fallback. Final-mask loading in older summary/HTML reconstruction
helpers is unchanged; the saved mask is now available for direct use by readers.
