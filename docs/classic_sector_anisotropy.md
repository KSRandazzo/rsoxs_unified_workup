# Anisotropy method numbering and classic sector difference

The existing estimators are now Method 1a (chi-mean pointwise A), 1b
(mean sector A), and 1c (global intensity ratio). Their calculations and
historical export variable/group names are unchanged. DeLongchamp is Method 2.

Method 3 implements the classic normalized difference of sector-mean
intensities; it is not a cross ratio and does not call PyHyperScattering.
It reads each acquisition's q-capped `normalization.ring_normalized` map,
whose denominator is the configured TOML azimuthal-window mean at each E/q.
It validates that the cached normalization still matches the clean source.

The single wedges, halfwidth, pair q cap and support come directly from the
Method 2 calculation. Method 3a uses vertical-upper (0/90) or upper-left
(45/135); 3b uses horizontal-left or lower-left. A wedge is parallel in the
acquisition whose polarization axis is aligned with it and perpendicular in
the other acquisition. Assignment uses the existing sector-overlay helper.

For each wedge independently, use jointly finite normalized angular bins
between acquisitions and average only over chi. Then calculate
`A=(I_para-I_perp)/(I_para+I_perp)` on the native energy/q grid. No averaging
over energy or q and no interpolation are performed. Empty support,
nonfinite or zero denominators and nonfinite ratios produce NaN. Finite
negative sector means are not rejected; background effects can produce
values outside [-1,1], which are not clipped scientifically.

Each sector records its intensities, A, counts, eligibility, actual wedge
selector, common support, q cap, source fingerprints and normalization bounds.
Detector overlays project the recorded support, not independently specified
wedges, using the same pyFAI native-bin projection as Method 2. They are not
individual CSR pixel-splitting weights. Reviews show one three-column figure
per pair/sector, with symmetric user-controlled map limits and named figures.

Export groups are `pairs/<pair_id>/classic_sector_anisotropy_3a` and `..._3b`.
Before export the estimator is recalculated and every value, coordinate,
selector and metadata attribute is compared. Method 2 results must also be
present so the wedge provenance can be verified. Existing exports are not
rewritten; the portable browser can inspect the new xarray/Zarr groups.

Review order: Methods 1a–1c, their consistency check, Method 2, Method 3a/3b,
sector consistency, then cross-method consistency for 1a/2/3a. The existing
q-window energy-summary calculation remains a pointwise/DeLongchamp comparison.
Consistency is robustness evidence from shared images, not an independent
experimental measurement or a numerical equality requirement.

Changing only display limits or selected energies does not change A.
Changing normalization, wedges, source images or caps requires recalculation.
Method 2 reruns invalidate Method 3. Exports remain draft by default.
