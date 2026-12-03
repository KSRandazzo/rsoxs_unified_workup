# April KSR HTML reviews

Generate the two offline snapshots from the latest completed results with:

```bash
cd /homes/ksr2/rsoxs_workup/rsoxs_unified_workup
conda activate rsoxs_2026_apr_bcfit
python scripts/build_ksr_reports.py
```

Only `reports/figure_review/all_fig_review.html` and `reports/anisotropy_stories.html` are
published. Results, masks, configurations and notebooks are not written by
the generator. Rebuilding replaces these generated reports atomically.
There are no servers, polling loops, remote scripts, telemetry or automatic
updates. Files can be opened in a current browser or local HTML preview. They
contain their own preview images and data; no CDN or other files are needed
for normal browsing. Optional original-PNG links need the original shared path.
The figure-review subfolder keeps per-scan galleries separate from analysis
reports. `--output` selects the report root: figure review goes in its
`figure_review/` child and stories go directly in that root.

## All figure review

Selects `ksr` samples with the exact `2026apr` scan-set token and the latest
completed save per scan set, including drafts, for all scan types. It reads
only that export's immutable PNG archive, verifying its manifest, notebook
and each PNG fingerprint. Missing latest-export archives are reported; older
exports are never substituted.

Browse the same named figure across samples, or all figures from a single
sample. Names are grouped after replacing sample-specific scan-set IDs;
repeated names retain their ordered occurrence number. Figures retain archived
context so polarization/energy variants can be distinguished. Compact JPEG
previews are display copies, not new scientific calculations. Original PNGs
are kept unchanged and accessible through the details link. Images load lazily.

## Anisotropy stories

Latest April KSR carbon repeats are used at 284.8 and 286 eV (maximum nearest
energy difference 0.05 eV, matching the summary). Absent samples are skipped.
Missing clean/normalization data are reported rather than guessed.

* MW: ksr220, ksr221, ksr219, ksr219alt, ksr217, ksr216, ksr215.
* Washing: ksr233, ksr234, ksr232, ksr219, ksr219alt, ksr221, ksr217, ksr213 (bare NP control).
* Chemistry: ksr224, ksr228, ksr219, ksr219alt.

MW and Washing are ordered largest to smallest saved Mw. Washing groups have
at most 5% relative Mw span; exact current matches share colors, solid lines
are unwashed and dashed lines washed. Unknown Mw/wash status is not inferred.
Chemistry highlights the saved polymer field. Legends include Mw/NP diameter;
unwashed labels omit wash text. Checkboxes persist when switching stories.

Controls select method, polarization pair and energy, and independently retain
χ center/halfwidth for each pair. q/A display limits can also be changed.
Recalculations occur entirely in the HTML from losslessly serialized float64
`clean` and saved per-energy pair q caps/normalization bounds. No averaging
over q/energy, absolute values, interpolation, periodic fits or new integration
is involved. Selections are half-open native χ bins; halfwidth is in (0,45]
and ambiguous parallel/perpendicular centers are rejected.

Pointwise averages valid pointwise normalized differences only over the
selected wedge. PyHyperScattering takes the normalized difference of the two
normalized sector means on common finite angular support. DeLongchamp uses
four finite-positive raw-clean sector means (selected plus its +90° companion)
on common support. Invalid denominators/values remain gaps.

For any selected trace, inspect both diffraction images for its pair/energy.
The Review sample selector also offers All included samples. It displays both
images for every checked sample in the current story, method, energy and
polarization pair, grouped under sample labels. The All choice persists when
controls change. Unchecked samples and other pairs/energies are not added.
Unavailable verified images are labeled, never replaced by raw approximations.
Single-sample review remains the initial view to avoid loading all canvases
unnecessarily. Clicking a trace still switches to that individual sample.
Final masks are rebuilt using the summary notebook's saved-input reconstruction
and must match both original DeLongchamp masked-image fingerprints at the saved
reference energy. Other energies use the verified recipe with their own masks.
No raw/approximate fallback is shown. Intensity colors match the workup final
image review (jet, log 10–1,000,000 counts). Pink outlines the selected usable
native-bin support for the current method; teal is DeLongchamp's companion only.
Pixel-center/bin projections retain masks and q cap but are not exact CSR
pixel-splitting weights. Tilted geometry is explicitly unsupported/skipped.

JavaScript numerical parity is checked against Python on real and synthetic
inputs, including wraparound wedges, both pairs, q caps and invalid bins.
The report requires a modern browser with gzip DecompressionStream support.

### Story legends and fringe measurements

MW labels prominently show Mw; Washing labels show matched Mw and washed
status, while Chemistry highlights polymer type. Mw uses a log-spaced gradient
from purple (small) to yellow (large). Duplicate-Mw samples have different line
styles, and washed samples use dashed traces.

The sample legend is a vertical stack to the left of A versus q. The default
A display limits are -0.06 to 0.02. The adjacent comparison uses Mw for MW and
Washing, but polymer names as categorical coordinates for Chemistry. Samples
with the same chemistry are slightly offset horizontally for visibility only.
ksr213 is explicitly labeled Bare NPs and occupies a separate control slot in
the Washing comparison, not a fictitious coordinate on the polymer Mw scale.

The shared fringe q window initially has no bounds. Height is the native-sample
`max(A) - min(A)` within that window. Two additional comparison modes compute
`fringe max - reference mean` and `fringe min - reference mean`, using a separate
editable reference q window. The reference mean gives every native q bin equal
weight; it is not a q-integral, interpolation, or smoothed/fitted baseline.
Signed differences are retained, so minimum-minus-reference can be negative.
All measurements follow the current story, method, energy, pair, wedge and
checkboxes. There is no automatic fringe numbering or trend fit. Invalid bins,
incomplete windows beyond the saved grid/q cap, and unresolved/edge extrema are
flagged. Reference modes require only the chosen extremum to be interior;
max-minus-min requires both. Reference windows can contain one or more bins.
Markers identify selected extrema, and colored dashed segments show each
sample's reference mean on the traces. Display limits do not restrict any
measurement. No source A arrays or saved exports are modified.

Thicker detector outlines follow the selected native-bin angular aperture and
q cap, without painting masked pixels. Thin internal outlines retain actual
pixel-level masking and method-specific usable support. The geometry map is
not a replacement input for the anisotropy calculation.

To regenerate just this report, without rebuilding the figure browser:

```bash
python scripts/build_ksr_reports.py --only stories
```

Generated reports are readable by other users with shared-directory access;
they remain static snapshots without polling or automatic updates.
