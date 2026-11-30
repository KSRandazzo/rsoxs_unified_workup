# Chi-averaged pointwise anisotropy versus energy

The current notebook review starts from the q-capped pointwise anisotropy
maps, separately for each polarization pair using the configured normalization window. It does
not rerun integration, normalization, or angular fitting.

Its calculation order is:

1. Average finite signed A(E, chi, q) over chi to obtain A_chi_mean(E, q).
2. Select the native q bins in the inclusive `Q_RANGE`.
3. Optionally take abs(A_chi_mean), controlled by `ABSOLUTE_Q_VALUES`.
4. Average or sum over finite q bins using `Q_REDUCTION`, giving a curve in E.

```text
A_chi_mean(E, q) = mean_chi(A(E, chi, q))
B(E, q) = abs(A_chi_mean(E, q))  # if ABSOLUTE_Q_VALUES = True
curve(E) = mean_q(B(E, q)) or sum_q(B(E, q))
```

Signed angular values can cancel before the absolute value is taken. This
is deliberately different from averaging abs(A) over chi.

Set `Q_RANGE`, `Q_REDUCTION = "mean"` or `"sum"`, and
`ABSOLUTE_Q_VALUES` in the calculation cell. One normalization window is
calculated; result dictionaries are keyed directly by pair. The shared TOML
`[plotting] energies_ev` list supplies dotted vertical energy markers;
the centering energy is automatically included for plotting.
Change calculation options and rerun the calculation and plot cells;
changing only energy markers requires rerunning just the plot cell.

Each contributing chi bin has equal weight within q, and each contributing
q bin has equal weight in the q mean. Missing/invalid points are ignored;
an entirely missing q window stays NaN, not zero. The existing q cap and
angular masks remain applied, and no missing arcs are filled or smoothed.
Pairs retain their own q grids. Partial q windows are allowed, so changing
coverage can affect comparisons across energies.

For N contributing q bins, sum = N * mean. They rank energies identically
when N is constant; the mean is less sensitive to window width and bin
count. A bin sum is not a physical integral over q. Absolute values also
have a positive noise contribution.

These notebook review curves remain in memory and are not automatically
included in Zarr exports. Their displayed plots can be included in a
notebook figure archive using the existing workflow.

## DeLongchamp comparison in the energy diagnostics

`summarize_energy_diagnostics` supplies one shared set of q options to the
pointwise summary and the already-calculated DeLongchamp A(E,q). DeLongchamp
uses `reduce_q(abs(A))`, or signed A when `ABSOLUTE_Q_VALUES=False`; it does
not use chi-averaged pointwise A or a fit as its source. Both methods must
have the same native energy/q grids within a pair and requested q window.
No cross-pair interpolation is performed. Their actual contributing q-bin
counts can differ because of angular support and DeLongchamp's positive
wedge-mean validity requirement.

The review has pointwise on the left and DeLongchamp on the right. Its three
rows are the primary curve, the pointwise magnitude companion, and coverage.
DeLongchamp has no chi-resolved companion, so its middle panel says so rather
than repeating a curve. Every curve has independent axes/scales. The plot
rejects summaries with mismatched q settings. If the optional DeLongchamp
method was skipped, its column clearly says it was not calculated.

The notebook passes its existing long-scan display window to these energy
diagnostics too: 282–292 eV for carbon and 528–538 eV for oxygen. Edit
`EXPLORATORY_ENERGY_RANGES_EV` in the plotting cell to adjust those bounds.
Non-long scans retain the full energy view. Display selection is applied
to all curves and coverage plots, with independent y scales based on the
visible energies. It does not alter the full-energy summary arrays, q
settings, or exported results. Empty windows are explicitly labeled.

The energy-selection plotting cell also makes a separate DeLongchamp
A(E,q) map and selected-energy A(q) trace figure from `delongchamp_results`.
It uses the same energies, long-scan display windows and symmetric VMAX as
the pointwise figure. Each figure has its own map-only shared colorbar.
DeLongchamp is not chi averaged or ring normalized again. Native pair grids
and missing data are preserved; no fitting or recalculation is triggered.
If the optional method was skipped, the additional figure is skipped too.

## Separate magnitude diagnostic retained in the code

`summarize_absolute_pointwise_anisotropy` and
`plot_absolute_pointwise_energy_review` implement an alternative diagnostic
developed earlier: abs(A) is taken BEFORE the chi mean, complete q-window
support is required by default, and the plot uses a horizontal reference.
Their tests cover that distinct definition. The current notebook review
does NOT call those functions; they should not be mistaken for the
calculation and vertical-marker plot described above. The review-first
notebook also shows a companion chi-mean abs(A) curve from the same
pointwise source, using identical finite bins and q windows, with explicit
q-window coverage. See `review_first_workflow.md` for the updated workflow.
