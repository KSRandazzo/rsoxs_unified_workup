# Review-first workup

Order: geometry/masks -> all-energy processing -> all three anisotropy
estimators -> robustness/energy selection -> optional angular fitting ->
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

Existing Zarr groups are unchanged. The two energy summaries and selected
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
