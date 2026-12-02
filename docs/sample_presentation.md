# Sample labels and bare controls

Sample descriptions come from `config/samples.csv`, not from numerical
processing settings. Titles describe only recorded properties, using generic
`NPs` rather than assuming silica or calling every specimen a nanocomposite.
For example:

- Polymer/NP specimen: `NPs (D=50 nm), PS (Mw=259 kDa), unwashed`.
- Bare control: `Bare NPs (D=50 nm), baked`.
- Polymer-only specimen: `PS (Mw=259 kDa)`; no invented NP diameter.
- Missing descriptors: the sample name/ID remains usable.

An explicit `polymer=none` with a positive NP diameter means bare NPs for
presentation. Blank/`N/A`/NaN polymer metadata means unknown, **not** bare.
The existing `notes=bare_baked` or `bare_unbaked` values add the corresponding
preparation label for bare controls only. No new CSV columns are required.
Missing optional values are omitted from titles, rather than printed as NaN.
The nanoparticle vendor is not used to infer its chemical composition.

An optional `specimen_description` column in `samples.csv` provides a general
description for blends, surface treatments or other specimens. It supplies
the descriptive part of figure titles; recorded numerical quantities are
still appended. Existing KSR rows leave it blank and retain their labels.
DS_EB1 rows describe a nanocomposite with a PS/PMMA blend and SiNPs. DS_EB2
rows additionally specify chlorotrimethylsilane-passivated SiNPs. Polymer is
recorded as `PS/PMMA blend`; Mw, Mn, PDI, NP diameter and blend ratio are not
invented. This text and all sample metadata are included in future manifests.

Current CSV/TOML edits are not retroactive metadata updates to saved exports.
Do not edit saved manifests or figure indexes directly: their fingerprints
protect the relationship between numerical results and figure recipes.
Explicit post-export metadata updates preserve that original record and publish
revisions separately; see [export_metadata_updates.md](export_metadata_updates.md).
Historical captured titles are not automatically editable text; recognizable
sample labels are redrawn only during a report rebuild.

The portable catalog exposes saved notes as `sample_notes`. Summary legends
omit polymer Mw for bare controls and retain NP diameter and explicit baked/
unbaked information. HTML story labels recognize bare controls from their
saved metadata, not a hard-coded sample ID. No story membership or calculations
change. Figure names remain descriptive and unchanged.

Saved manifests already preserve the full sample row, including Mw, Mn, PDI,
diameter, vendor, polymer, wash state and notes. Those fields remain unmodified;
no numeric value is removed or invented for bare samples. Catalog descriptions
can be rebuilt from older manifests without rewriting those exports. Historical
PNG titles and captured data-backed SVG archives remain immutable snapshots;
data-backed reports can redraw recognized sample labels from an explicit metadata
revision. Generated reports need an explicit rebuild to show those changes.

The static-mask review draws the configured beamstop boundary in cyan. Only
the outline color changes; mask pixels, beamstop vertices and calculations do
not change. Plots format scan metadata when called, so cached old description
strings do not force nanocomposite wording into newly drawn figures. For CSV
descriptor edits themselves, start a fresh workup to load the new sample row.
