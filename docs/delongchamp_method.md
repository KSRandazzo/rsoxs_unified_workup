# DeLongchamp cross-ratio anisotropy

This implements the equation supplied in the manuscript draft. The label
“DeLongchamp” is the requested notebook method name, not an additional claim
about the equation's literature attribution.

For horizontal/vertical detector-sector means in a 0°/90° acquisition pair:

```text
I = (H_0 + V_0) / 2
z = [log(H_0) + log(V_90) - log(V_0) - log(H_90)] / 4
A = tanh(z)
```

The means are calculated before applying the nonlinear cross ratio. This is
not a mean of pointwise A, a fitted angular waveform, or a cross-pair average.
Summing logarithms avoids forming products that may overflow or underflow.
For ideal matched sector means, positive A corresponds to stronger parallel
scattering, and A equals `(I_parallel-I_perpendicular)/(I_parallel+I_perpendicular)`.

## Inputs and angular support

Use the existing `integration.clean` data and per-energy q caps. The pair
uses the smaller cap of its two members. Its energy, chi and q coordinates
must agree exactly; this method does not interpolate or mix pair grids.
All calculations retain the notebook's Å⁻¹ q units. No specimen-specific
q interval from the draft figure is imposed.

At each energy/q, an H bin contributes only if it is finite in **both**
acquisitions. The same rule applies independently to V. Both acquisitions
therefore use identical H support and identical V support. H and V need not
have equal support counts, and no interpolation between rotated bins occurs.
Every contributing native chi bin receives equal weight within its sector.

A is defined only where all four final means are finite and strictly
positive. Negative finite intensity bins are not discarded before averaging.
Empty support or nonpositive means produce NaN A and z, never a fabricated
zero. Common-support counts and the boolean `eligible` mask are saved.

`CHI_HALF_WIDTH_DEGREES=45` specifies a 90° full angular aperture per wedge.
Only **single lobes** are used. For 0°/90°, H is centered at χ=180° and V at
χ=90°. For 45°/135°, H is the lower-left wedge centered at χ=225° and V is
the upper-left wedge centered at χ=135°. Each image contributes exactly two
wedges; the opposite wedges never contribute to the four means or A.
At halfwidth 45°, the excluded half of each image's χ range has no influence
on this cross ratio. Narrower apertures are allowed; halfwidths above 45° are
rejected because H and V would overlap. Half-open boundaries prevent double
counting exact native-bin boundaries.

The 0°/90° pair uses horizontal and vertical axes. The 45°/135° pair uses the
same construction rotated 45°; H_0/V_0/H_90/V_90 then have pair-relative
polarization labels. Physical polarization angles are also saved. Each pair
is independent; its results are not pooled with another pair.

## Gains and backgrounds

Any positive scalar gain common to H and V in one acquisition cancels from
A. Fixed multiplicative H/V sector factors shared between acquisitions
cancel as well. Full-ring and half-ring scalar normalization therefore do
not require separate copies of this A result, and no extra flux correction
is performed for A. The saved means and I retain their source acquisition
scale; I follows the draft's first-acquisition convention and is not gain
invariant or necessarily an absolute intensity.

Additive backgrounds do not cancel. This method does not introduce water
blank subtraction or alter existing dark/blank/background processing. A
uniform additive background can suppress a real anisotropy.

## Review and saving

The new section follows **Consistency check across methods**. One separate
figure is produced per polarization pair. There are three columns: the two
masked detector images stacked in the left column, A(E,q) spanning both rows
in the middle, and selected-energy A(q) traces spanning both rows on the
right. Each figure has its own symmetric A colorbar controlled by the cell's
VMAX. TOML review energies, including the centering energy,
control markers/traces; nearest measured selections are reported.
Long C/O display windows default to 282–292 / 528–538 eV and are editable.
Zooming does not restrict calculations, traces or exported energies.

`OVERLAY_ENERGY_EV=None` selects the first explicit TOML `plotting.energies_ev`
entry, independently of an automatically added centering review energy.
If the explicit list is empty, the first measured detector energy is used.
Enter a number to override; nearest measured selections are reported and
outside-range requests are rejected before any figure is created.

Cyan denotes H and green denotes V in both acquisitions. Yellow arrows mark the actual field
direction. The displayed images use `masked_data_final` and the integrated
beam center. Detector intensity is logarithmic, without extra normalization;
`DETECTOR_INTENSITY_LIMITS` controls its own colorbar independently of A-map
limits. Nonpositive image pixels are hidden only for logarithmic display,
not removed from the sector-mean calculation.

The calculation records `h_wedge_chi`, `v_wedge_chi` and `common_support`,
the exact native-bin selectors/support used in its means. It also records
selected-energy detector aperture and support masks, projected from those
selectors using upstream pyFAI pixel-center/tilt geometry and the actual
pair q cap. The plot renders these stored arrays, not independently
constructed Wedge patches or separate plotting-sector settings. Outlines
show the recorded aperture and cap; fills further exclude masked detector
pixels and bins without jointly finite integrated support.

This projection shows selected detector regions, not individual CSR
pixel-splitting/interpolation weights. Angular edges follow the native χ-bin
resolution. Changing the overlay energy requires rerunning the method cell
so its masks and q cap stay tied to that calculation. Plotting itself never
re-integrates, refits or regenerates the selections.

Exported group: `pairs/<pair_id>/delongchamp_anisotropy`.

It contains the four means, `intensity`, `log_cross_ratio`, `anisotropy`,
`valid_h_chi_count`, `valid_v_chi_count`, `eligible` and `pair_q_cap`, plus
native χ selectors and the common support used in the actual means. If an
overlay energy is supplied, the four recorded detector aperture/support masks
are included with their physical polarizations, geometry and selected energy.
There is no normalization dimension. All are ordinary xarray/Zarr data with
JSON-safe metadata; no new specialized reader is needed. A still has dimensions
energy/q; support adds chi, and overlay masks add polarization/pix_y/pix_x.

Source data/cap fingerprints and mask/center provenance guard against stale
results. Result fingerprints reject replacing A with a fit or otherwise
editing arrays after calculation. Rerun this cell after reprocessing.
Selection and overlay metadata/masks are also fingerprinted. The new
single-wedge version rejects obsolete pooled results; old exports are not
rewritten or reclassified as single-wedge results.
If the new method is skipped, existing draft exports still work and omit
the additional group. Existing estimator results and saved exports are not
rewritten. Pointwise energy diagnostics and angular fitting remain unchanged.
