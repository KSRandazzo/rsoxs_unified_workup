# Review-first workup

Order: geometry/masks -> all-energy processing -> Methods 1a/1b/1c -> Method 1
consistency -> DeLongchamp (Method 2) -> classic sector difference (3a/3b) ->
Method 3 sector consistency -> cross-method comparison (1a/2/3a) ->
robustness/energy selection -> optional angular fitting ->
verified draft export. Energy diagnostics never depend on periodic fits.

## Shared energies and the review loop

`[plotting] energies_ev` in the scan set's TOML is the only saved
interesting-energy list. Early plots can use provisional choices. The
independent `beam_center_fit.fit_energy` is automatically added for plotting
and markers without changing either TOML setting.

After inspecting the energy curves, edit energies_ev, save the TOML, and
rerun the single **Plot energy diagnostics, maps, and A(q) traces** code cell. It keeps the existing
data-derived A-versus-energy diagnostics, then displays one combined figure:
a row per pair, chi-averaged pointwise A(E,q) on the left and selected-energy
A(q) traces on the right. Each row shares its q axis; the map and trace
vertical axes remain separate because they represent energy and anisotropy.
No image, intensity, sector, or global-ratio reviews are regenerated. The
duplicate exploratory code cell has been removed.
Long-carbon map bounds are 282–292 eV; long-oxygen bounds are 528–538 eV.
The map set shares symmetric VMAX colors and one colorbar. Traces use the
nearest measured energy and report any difference from the request. There
is no recalculation, fitting, or saving. The accepted center is unchanged.

**Calculate q-window energy summaries (no plots)** is a separate calculation
cell: it creates the summary arrays and makes no figures. Changing Q_RANGE,
Q_REDUCTION, ABSOLUTE_Q_VALUES or REQUIRE_COMPLETE_Q_RANGE requires rerunning
that inexpensive calculation, then the plotting code cell below it. The
summary q window does not limit the full-q maps and selected-energy traces.
Both energy curves use identical finite angular bins and native q windows:

- Main: reduce_q(abs(mean_chi(A))), or signed chi mean.
- Companion: reduce_q(mean_chi(abs(A))).

The companion avoids angular cancellation, but abs values have a positive
noise contribution. Q-bin coverage is displayed. Partial windows remain
allowed by default; require complete support to blank energies missing any
selected q bin. All-missing windows stay NaN, including sums. Bin sums are
not physical q integrals. Both diagnostics come directly from the original
measured, q-capped pointwise anisotropy, not fitted offset/amplitude/phase.

The same summary calculation now also reduces the already-calculated
DeLongchamp A(E,q), using the **same** Q_RANGE, Q_REDUCTION,
ABSOLUTE_Q_VALUES and REQUIRE_COMPLETE_Q_RANGE. It uses its measured
cross-ratio A, not pointwise A or a fit; there is no ring normalization.
Each pair's energy diagnostics have pointwise in the left column and
DeLongchamp in the right, with separate primary/companion/coverage rows.
DeLongchamp has no chi-resolved companion, so that panel is explanatory
text. All axes have independent scales. Coverage may differ because the
methods have different angular support and validity criteria. Rerun the
summary calculation if either source is recalculated; otherwise the plot
cell rejects the stale source identity. Skipping DeLongchamp remains allowed
and is clearly labeled as not calculated in its review column.

Physical processing changes invalidate review-only refreshes. Rerun the
affected calculations and downstream results. Review energies and fit-slice
requests are excluded from the numerical snapshot. Missing CSV metadata is
handled without false stale-setting errors.

## Combined cells and map color controls

The intensity and anisotropy processing cells keep calculation, diagnostics,
and their review plots together. Each rereads the scan-set configuration
once; anisotropy cells check it against the processed settings before using
stored products. The independent mean/count checks remain enabled.

Every data-derived anisotropy-map cell exposes a `VMAX` setting at its top.
The lower color limit is always `-VMAX`; use a positive finite number.
These are display controls only: out-of-range values saturate the colors,
but the arrays, NaNs, calculations, and exports are unchanged. Multiple A
maps in a single figure use one shared colorbar. Intensity, intensity
difference, angular-fit phase, fit-error, and coverage panels are different
quantities and retain their own appropriate scales.

The plot-only energy-review cell has its own `VMAX`, applying to the A
maps it redraws. This permits color/energy review without reprocessing.
Rerunning a combined calculation cell still recomputes its product. After
rebuilding pointwise A, rerun the dependent chi average, global ratio, and
energy summary before using them; notebook variables are not updated
automatically. The pointwise cell also clears the in-memory angular-map
result and anisotropy-review confirmation, not any saved export.

## Robustness and fitting

The **Method 2: DeLongchamp single-wedge cross ratio** section follows the
Method 1 consistency check. Method 3 then compares the two wedges independently
using normalized differences. The final 1a/2/3a comparison immediately precedes
the q-window energy summaries. DeLongchamp is
included unchanged in the configured-window selected-energy A(q) comparison and
one map overview: ring normalization applies only to
the other three methods. It averages H/V intensities on common
support between acquisitions, then calculates the manuscript's log cross
ratio and tanh. It uses `integration.clean`, not normalization or fit maps.
The cell exposes chi halfwidth (up to 45°), symmetric map VMAX,
and display-only carbon/oxygen energy bounds. Its masked detector H/V wedge
overlays, map and selected-energy traces share one three-column figure per
pair. The images default
to the first explicit TOML plotting energy, with an optional cell override;
their log intensity limits are separate from the shared A-map colorbar.
Only the single H/V lobes at 180°/90° (0°/90° pair) or 225°/135° (45°/135°
pair) contribute. Opposite lobes are excluded. Recorded native selectors,
common support and actual q-capped detector masks drive both the calculation
and overlay displays; the plot never constructs independent wedges.
The four means,
I, z, eligibility, common-support counts and q cap are retained for export.
See [DeLongchamp method](delongchamp_method.md) for the formula and conventions.

This estimator does not replace the pointwise A-versus-energy summaries or
angular-fit inputs. Those remain based on measured pointwise A. Acquisition
gains cancel in cross-ratio A, not in the saved means or I; additive
backgrounds still matter. Rerunning integration clears the old cross-ratio
result, and source fingerprints reject stale or substituted results at export.

Three-estimator reviews precede fitting. Both normalizations and individual
pairs stay separate. Compare feature locations and coverage, not exact
equality. These estimators share processing assumptions; agreement is not
independent validation against common processing artifacts.

Type REVIEWED at the checkpoint after inspecting the data. This authorizes
fitting for the current review settings/source, not export approval. Changing
the energies, q range or pointwise source invalidates the checkpoint.

Every configured interesting energy receives a combined 90-degree sinusoid
and triangle review, using the same measured bins and q_value/q_bins.
Requested and selected energies are reported. A centering energy is fitted
here only if it is also in energies_ev. Ineligible caps/windows or missing
angular data are explicitly reported NOT FITTED, never extrapolated.
The redundant sinusoid-only figure is removed. Old scalar angular-fit
energy_ev remains unchanged for standalone callers, but does not select
the notebook's new multi-energy reviews.

Full parameter maps remain sinusoidal, not triangle maps. Set
RUN_ANGULAR_MAPS=False to skip expensive map fitting. Every successful
selected sinusoid is cross-checked against the full map. ENERGY_RANGE_EV
changes plotting only, with horizontal energy markers because energy is
vertical. Carbon fit-map zoom defaults to 282–290 eV and oxygen to
528–538 eV. The combined energy-selection review uses 282–292 eV for
carbon and 528–538 eV for oxygen. These are display bounds, not changes to
the processing TOML or fitted data. Display changes do not require refitting maps.

## Saving and safety

Existing Zarr groups are unchanged. A calculated DeLongchamp result adds
`pairs/<pair_id>/delongchamp_anisotropy`, on each pair's native energy/q grid.
Skipping that new calculation omits this group without blocking draft export.
Method 3 adds `pairs/<pair_id>/classic_sector_anisotropy_3a` and `..._3b`.
These use the normalized inputs and actual wedges recorded by Method 2;
source/selection/value checks reject stale results before export. See
[Classic sector anisotropy](classic_sector_anisotropy.md) for the formula,
polarization assignments, separate-sector figures and consistency sequence.
The two energy summaries and selected
waveform comparisons remain notebook review results, not new Zarr groups;
their measured source is already exported and the figure archive retains
their PNGs. Full sinusoidal maps are exported as before when calculated.
Skip fitting cells to export a draft without maps. The map variable starts
as None and is invalidated before refitting, so a failed rerun cannot reuse
an old map. Export approval remains a separate explicit step.

Before committing the notebook template, retain any wanted figure archives
and clear saved execution outputs. The merge-cleanup installer backs up
both complete notebooks under `results/notebook_checkpoints/` before clearing
their outputs. Source cells and their order are preserved except for the
explicit energy-window correction above. Scientific exports, figure archives,
CSV files and all TOML parameter values are unchanged by that cleanup.
