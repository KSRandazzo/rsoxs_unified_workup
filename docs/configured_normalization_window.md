# One configurable azimuthal normalization window

Every processing TOML now contains:

```toml
[normalization]
chi_start_degrees = 90
chi_end_degrees = 270
```

The first notebook cell validates and reports these bounds. End minus start
must be 180° or 360°, with finite numeric values. Use increasing, unwrapped
bounds: 270°–450° selects the half-ring crossing 360°; 90°–450° selects all
360°. Other widths, equal/reversed bounds, missing values and booleans fail.

Native angular bins are selected by their centers in a half-open interval
`[start, end)`, modulo 360°. This avoids counting equivalent endpoints twice.
There is no angular interpolation. Each selected finite bin has equal weight.

For every energy and q, the normalization denominator is the mean of the
clean intensity in that window. Both acquisitions use the same fixed window.
The denominator divides the entire chi-resolved map; angles outside the
normalization window are **not** discarded from the anisotropy calculation.
Zero or missing denominators produce NaNs, not invented normalized values.
The uncapped diagnostic receives the same window independently.

Flux-corrected ring-mean intensity uses the same window and its finite-bin
counts after enforcing the recorded q cap. It is not ring-normalized itself.
DeLongchamp still uses clean intensities and its recorded single wedges; its
cross-ratio calculation is unchanged.

New normalization products are `ring_mean`, `ring_valid_chi_count`, and
`ring_normalized`. Downstream results are directly keyed by pair/sector:

```python
chi_averaged_pointwise_results[pair_id]["anisotropy"]
pointwise_anisotropy_results[pair_id]["anisotropy"]
sector_anisotropy_results[sector_id]["anisotropy"]
```

There is no full/half-ring dictionary level or exported `normalization_mode`
dimension in new workups (manifest schema 9). Bounds are recorded in metadata and the manifest's
processing snapshot. Export guards reject stale normalization/intensity and
anisotropy windows. Change the bounds, rerun normalization and affected
downstream calculations, then repeat the review before fitting/exporting.

The browser still opens older two-mode exports and selects the requested old
mode for those files; new files need no mode selection. Old result directories
are not rewritten. The legacy numerical API is retained for old fixtures and
products; the current notebook requires the new bounds and runs only one
normalization. New and old containers must not be mixed in a new workup.

After installing this schema change, reload the notebook from disk and restart
the kernel. Begin a fresh workup rather than reusing old in-memory containers.
