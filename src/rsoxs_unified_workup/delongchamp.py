"""Data-derived two-polarization sector cross ratio from the supplied draft."""

import hashlib
import json

import numpy as np
import xarray as xr

from rsoxs_unified_workup.config import get_mask_pairs, scan_identity


METHOD = "delongchamp_cross_ratio"
MEAN_VARIABLES = ("H_0", "V_0", "H_90", "V_90")
RESULT_VARIABLES = (*MEAN_VARIABLES, "intensity", "log_cross_ratio", "anisotropy",
                    "valid_h_chi_count", "valid_v_chi_count", "eligible", "pair_q_cap",
                    "h_wedge_chi", "v_wedge_chi", "common_support")
OVERLAY_VARIABLES = ("detector_h_aperture", "detector_v_aperture",
                     "detector_h_selection", "detector_v_selection")
SELECTION_VERSION = "single_wedges_v2"


def _sector_masks(chi, reference, halfwidth):
    """Half-open apertures prevent double-counting exact sector boundaries."""
    # H is the single left/parallel-axis lobe, not the opposite right lobe.
    # V is the single upper/perpendicular-axis lobe.
    relative_h = (np.asarray(chi) - (reference + 180) + 180) % 360 - 180
    relative_v = (np.asarray(chi) - (reference + 90) + 180) % 360 - 180
    horizontal = (relative_h >= -halfwidth) & (relative_h < halfwidth)
    vertical = (relative_v >= -halfwidth) & (relative_v < halfwidth)
    if (horizontal & vertical).any():
        raise ValueError("DeLongchamp H and V apertures overlap")
    return horizontal, vertical


def _pair_sources(configuration, scans, pair_id):
    pairs = get_mask_pairs(configuration)
    if pair_id not in pairs:
        raise ValueError(f"Unknown DeLongchamp pair {pair_id!r}")
    pair = tuple(sorted(pairs[pair_id], key=lambda pol: float(pol) % 180))
    arrays, caps, provenance = [], [], []
    for pol in pair:
        record = scans[pol]
        scan_id, recorded_pol = scan_identity(record)
        if float(recorded_pol) != float(pol):
            raise ValueError("DeLongchamp scan keys and polarization metadata disagree")
        integration = record.get("integration", {})
        values = integration.get("clean")
        cap = integration.get("q_cap")
        if not isinstance(values, xr.DataArray) or set(values.dims) != {"energy", "chi", "q"}:
            raise ValueError("DeLongchamp requires integration.clean with energy, chi and q dimensions, not fit or normalized maps")
        if not np.issubdtype(values.dtype, np.number) or np.issubdtype(values.dtype, np.complexfloating):
            raise ValueError("DeLongchamp clean intensities must be real numeric data")
        values = values.transpose("energy", "chi", "q").reset_coords(drop=True).astype(float, copy=False)
        for dim in values.dims:
            coordinate = np.asarray(values[dim].values, dtype=float)
            if not coordinate.size or not np.isfinite(coordinate).all() or np.unique(coordinate).size != coordinate.size:
                raise ValueError(f"DeLongchamp {pair_id}: {dim} coordinates must be nonempty, finite and unique")
        if not isinstance(cap, xr.DataArray) or cap.dims != ("energy",):
            raise ValueError("DeLongchamp requires the per-energy integration q_cap")
        cap = cap.reset_coords(drop=True).astype(float, copy=False)
        if not np.array_equal(cap.energy.values, values.energy.values) or not np.isfinite(cap.values).all() or (cap.values < 0).any():
            raise ValueError("DeLongchamp q caps must be finite, nonnegative and on the source energy grid")
        arrays.append(values)
        caps.append(cap)
        provenance.append({
            "scan_id": int(scan_id), "polarization_deg": float(pol),
            **{key: integration.get(key) for key in (
                "mask_pair_id", "mask_id", "beam_center_pass_id", "beam_center_x", "beam_center_y",
            )},
        })
    try:
        first, second = xr.align(*arrays, join="exact", copy=False)
        first_cap, second_cap = xr.align(*caps, join="exact", copy=False)
    except ValueError as error:
        raise ValueError(f"DeLongchamp {pair_id}: both acquisitions must have identical native energy, chi and q grids; no interpolation is performed") from error
    pair_cap = xr.apply_ufunc(np.minimum, first_cap, second_cap)
    return pair, first, second, pair_cap, provenance


def _fingerprint(values):
    """Hash the existing data buffer; do not make an additional bytes copy."""
    array = np.ascontiguousarray(values.values)
    digest = hashlib.sha256()
    digest.update(str((array.shape, array.dtype.str)).encode())
    digest.update(memoryview(array).cast("B"))
    for dim in values.dims:
        coordinate = np.ascontiguousarray(values[dim].values, dtype=float)
        digest.update(dim.encode())
        digest.update(memoryview(coordinate).cast("B"))
    return digest.hexdigest()


def _source_fingerprints(first, second, cap):
    return {"first_clean": _fingerprint(first), "second_clean": _fingerprint(second),
            "pair_q_cap": _fingerprint(cap)}


def _selection_metadata_hash(result):
    keys = ("selection_version", "h_chi_center_degrees", "v_chi_center_degrees",
            "chi_halfwidth_degrees", "combine_opposite_sectors", "h_wedge_label", "v_wedge_label",
            "source_provenance", "overlay_energy_ev", "overlay_requested_energy_ev", "overlay_q_cap",
            "overlay_geometry", "overlay_input_fingerprints", "overlay_projection")
    payload = {key: result.attrs[key] for key in keys if key in result.attrs}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate_recorded_selection(result):
    """Reject obsolete pooled results or altered selection/overlay artifacts."""
    if (result.attrs.get("aggregation_method") != METHOD
            or result.attrs.get("selection_version") != SELECTION_VERSION
            or result.attrs.get("combine_opposite_sectors") is not False):
        raise ValueError("DeLongchamp requires the new single-wedge calculation; rerun its cell")
    if result.attrs.get("selection_metadata_sha256") != _selection_metadata_hash(result):
        raise ValueError("DeLongchamp recorded wedge geometry changed; recalculate")
    names = ("h_wedge_chi", "v_wedge_chi")
    if "overlay_energy_ev" in result.attrs:
        names += OVERLAY_VARIABLES
    for name in names:
        if (name not in result or result[name].dtype != bool
                or _fingerprint(result[name]) != result.attrs["result_fingerprints"].get(name)):
            raise ValueError("DeLongchamp recorded selection mask changed; recalculate")


def _detector_frame_and_geometry(record, source, selected_energy):
    """Read one processed frame and the geometry used by the upstream integrator."""
    scan_id, pol = scan_identity(record)
    integration = record.get("integration", {})
    if (int(scan_id) != source["scan_id"] or float(pol) != source["polarization_deg"]
            or any(integration.get(key) != source.get(key) for key in (
                "mask_pair_id", "mask_id", "beam_center_pass_id", "beam_center_x", "beam_center_y"))):
        raise ValueError("DeLongchamp detector source/center changed; recalculate")
    data = record.get("masked_data_final")
    if data is None or not {"pix_y", "pix_x"}.issubset(data.dims) or "energy" not in data.coords:
        raise ValueError("DeLongchamp detector overlays require masked_data_final")
    if data.energy.ndim != 1:
        raise ValueError("DeLongchamp detector energy must be one dimensional")
    energies = np.asarray(data.energy.values, dtype=float)
    if not energies.size or not np.isfinite(energies).all() or np.unique(energies).size != energies.size:
        raise ValueError("DeLongchamp invalid detector energy grid")
    indices = np.flatnonzero(np.isclose(energies, selected_energy, rtol=0, atol=1e-6))
    if indices.size != 1:
        raise ValueError("DeLongchamp selected integrated energy is missing from the detector stack")
    frame = data.isel({data.energy.dims[0]: int(indices[0])})
    if set(frame.dims) != {"pix_y", "pix_x"}:
        raise ValueError("DeLongchamp detector selection must leave only pix_y and pix_x")
    frame = frame.transpose("pix_y", "pix_x").reset_coords(drop=True)
    # Pixel labels for the overlay are positional, as in upstream integration.
    frame = frame.assign_coords(pix_y=np.arange(frame.sizes["pix_y"]), pix_x=np.arange(frame.sizes["pix_x"]))
    center_x, center_y = float(integration["beam_center_x"]), float(integration["beam_center_y"])
    mask = record.get("final_mask")
    if mask is not None:
        center = mask.attrs.get("beam_center", {})
        if (center.get("x"), center.get("y")) != (center_x, center_y):
            raise ValueError("DeLongchamp final mask and integrated center disagree")
    attrs = record["data"].attrs
    pixel1 = float(attrs.get("pixel1", record["pixel_size"]))
    pixel2 = float(attrs.get("pixel2", pixel1))
    geometry = {
        "dist": float(attrs.get("dist", float(record["sdd"]) / 1000)),
        "pixel1": pixel1, "pixel2": pixel2,
        "poni1": center_y * pixel1, "poni2": center_x * pixel2,
        **{key: float(attrs.get(key, 0)) for key in ("rot1", "rot2", "rot3")},
        "beam_center_x": center_x, "beam_center_y": center_y,
    }
    if (not np.isfinite(list(geometry.values())).all()
            or min(geometry["dist"], pixel1, pixel2) <= 0):
        raise ValueError("DeLongchamp detector geometry must be finite with positive distance/pixel sizes")
    return frame, geometry


def _pixel_q_chi(shape, geometry, energy_ev):
    """Use pyFAI's pixel-center/tilt convention, exactly as intensity integration."""
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator

    integrator = AzimuthalIntegrator(
        **{key: geometry[key] for key in ("dist", "poni1", "poni2", "rot1", "rot2", "rot3", "pixel1", "pixel2")},
        wavelength=1.239842e-6 / float(energy_ev),
    )
    return integrator.qArray(shape) / 10, np.rad2deg(integrator.chiArray(shape))


def _native_bin_indices(chi, q, pixel_chi, pixel_q):
    """Project recorded native-bin selectors, not independently specified wedges."""
    wrapped = np.asarray(chi, dtype=float) % 360
    order = np.argsort(wrapped)
    sorted_chi = wrapped[order]
    angles = np.asarray(pixel_chi) % 360
    right = np.searchsorted(sorted_chi, angles) % sorted_chi.size
    left = (right - 1) % sorted_chi.size
    distance_right = abs((angles - sorted_chi[right] + 180) % 360 - 180)
    distance_left = abs((angles - sorted_chi[left] + 180) % 360 - 180)
    chi_indices = order[np.where(distance_left <= distance_right, left, right)]
    q = np.asarray(q, dtype=float)
    q_order = np.argsort(q)
    sorted_q = q[q_order]
    if sorted_q.size < 2:
        raise ValueError("DeLongchamp detector projection requires at least two native q bins")
    right = np.clip(np.searchsorted(sorted_q, pixel_q), 0, sorted_q.size - 1)
    left = np.maximum(right - 1, 0)
    q_indices = q_order[np.where(abs(pixel_q - sorted_q[left]) <= abs(pixel_q - sorted_q[right]), left, right)]
    lower = sorted_q[0] - (sorted_q[1] - sorted_q[0]) / 2
    upper = sorted_q[-1] + (sorted_q[-1] - sorted_q[-2]) / 2
    return chi_indices, q_indices, (pixel_q >= lower) & (pixel_q < upper)


def _record_detector_overlays(result, scans, requested_energy):
    """Build and store actual calculation-selection overlays once, during calculation."""
    if isinstance(requested_energy, (bool, np.bool_)):
        raise ValueError("DeLongchamp overlay energy must be a positive finite number")
    requested = float(requested_energy)
    energies = np.asarray(result.energy.values, dtype=float)
    if not np.isfinite(requested) or requested <= 0 or not energies.min() <= requested <= energies.max():
        raise ValueError("DeLongchamp overlay energy is outside the integrated energy range")
    index = int(np.argmin(abs(energies - requested)))
    selected = float(energies[index])
    cap = float(result.pair_q_cap.isel(energy=index).item())
    support = result.common_support.isel(energy=index).transpose("chi", "q").values
    masks = {name: [] for name in OVERLAY_VARIABLES}
    geometries, inputs, shapes, pols = [], [], [], []
    for source in result.attrs["source_provenance"]:
        pol = source["polarization_deg"]
        if pol not in scans:
            raise ValueError(f"DeLongchamp missing {pol:g}° detector image")
        frame, geometry = _detector_frame_and_geometry(scans[pol], source, selected)
        pixel_q, pixel_chi = _pixel_q_chi(frame.shape, geometry, selected)
        chi_index, q_index, within_grid = _native_bin_indices(result.chi.values, result.q.values, pixel_chi, pixel_q)
        within_cap = within_grid & (pixel_q <= cap)
        available = support[chi_index, q_index] & np.isfinite(frame.values)
        h = result.h_wedge_chi.values[chi_index] & within_cap
        v = result.v_wedge_chi.values[chi_index] & within_cap
        for name, values in zip(OVERLAY_VARIABLES, (h, v, h & available, v & available)):
            masks[name].append(values)
        geometries.append(geometry)
        inputs.append(_fingerprint(frame))
        shapes.append(frame.shape)
        pols.append(float(pol))
    if shapes[0] != shapes[1]:
        raise ValueError("DeLongchamp paired detector overlay shapes must agree")
    coordinates = {"polarization": pols, "pix_y": np.arange(shapes[0][0]), "pix_x": np.arange(shapes[0][1])}
    for name in OVERLAY_VARIABLES:
        result[name] = xr.DataArray(np.stack(masks[name]), dims=("polarization", "pix_y", "pix_x"), coords=coordinates)
        result[name].attrs["description"] = (
            "Recorded native-wedge projection within the actual pair q cap"
            if name.endswith("aperture") else "Recorded aperture intersected with joint integrated-bin support and finite detector pixels"
        )
    result.attrs.update({
        "overlay_requested_energy_ev": requested, "overlay_energy_ev": selected, "overlay_q_cap": cap,
        "overlay_geometry": geometries, "overlay_input_fingerprints": inputs,
        "overlay_projection": "nearest native chi/q bin centers on pyFAI detector coordinates; includes pair q cap, common support and detector masks; not CSR pixel-splitting weights",
    })


def _validate_overlay_sources(result, scans):
    for index, source in enumerate(result.attrs["source_provenance"]):
        pol = source["polarization_deg"]
        if pol not in scans:
            raise ValueError(f"DeLongchamp missing {pol:g}° detector image")
        frame, geometry = _detector_frame_and_geometry(scans[pol], source, result.attrs["overlay_energy_ev"])
        if (geometry != result.attrs["overlay_geometry"][index]
                or _fingerprint(frame) != result.attrs["overlay_input_fingerprints"][index]):
            raise ValueError("DeLongchamp detector image/geometry changed; rerun the calculation cell")


def calculate_delongchamp_anisotropy(
    configuration, scans, *, chi_halfwidth=45.0, overlay_energy_ev=None,
):
    """Mean sector intensities first, then A=tanh(log cross ratio / 4).

    H/V share identical finite chi bins between acquisitions at each E,q.
    H and V can have different coverage; their support is matched between
    acquisitions, not interpolated or forced to share rotated angular bins.
    Only H centered at reference+180 and V centered at reference+90 enter
    the means. Opposite lobes never contribute. Recorded selectors are the
    actual mean masks and the source of optional detector overlay masks.
    """
    if isinstance(chi_halfwidth, (bool, np.bool_)):
        raise ValueError("DeLongchamp chi_halfwidth must be a finite number in (0, 45]")
    halfwidth = float(chi_halfwidth)
    if not np.isfinite(halfwidth) or not 0 < halfwidth <= 45:
        raise ValueError("DeLongchamp chi_halfwidth must be a finite number in (0, 45]; wider wedges overlap")
    pairs = get_mask_pairs(configuration)
    if set(scans) != {pol for pair in pairs.values() for pol in pair}:
        raise ValueError("DeLongchamp loaded scans do not match the configured pairs")
    results = {}
    for pair_id in pairs:
        pair, first, second, cap, provenance = _pair_sources(configuration, scans, pair_id)
        reference = float(pair[0]) % 180
        h_mask, v_mask = _sector_masks(first.chi.values, reference, halfwidth)
        if not h_mask.any() or not v_mask.any():
            raise ValueError("DeLongchamp needs available chi bins in both selected wedges")
        h_selection = xr.DataArray(h_mask, dims="chi", coords={"chi": first.chi})
        v_selection = xr.DataArray(v_mask, dims="chi", coords={"chi": first.chi})
        # Do not even inspect excluded angular intensities for finite support.
        selection = dict(chi=np.flatnonzero(h_mask | v_mask))
        selected_first, selected_second = first.isel(selection), second.isel(selection)
        selected_support = (np.isfinite(selected_first) & np.isfinite(selected_second)
                            & (first.q <= cap))
        common = selected_support.reindex(chi=first.chi, fill_value=False).transpose("energy", "chi", "q")

        def means_and_count(mask):
            selection = dict(chi=np.flatnonzero(mask))
            available = common.isel(selection)
            return (first.isel(selection).where(available).mean("chi", skipna=True),
                    second.isel(selection).where(available).mean("chi", skipna=True),
                    available.sum("chi").astype(np.int64))

        h0, h90, h_count = means_and_count(h_mask)
        v0, v90, v_count = means_and_count(v_mask)
        eligible = (h_count > 0) & (v_count > 0)
        for values in (h0, v0, h90, v90):
            eligible = eligible & np.isfinite(values) & (values > 0)
        # Sum logs instead of multiplying/dividing means: no product overflow
        # or underflow, and the manuscript's factor of 1/4 is retained.
        z = 0.25 * (np.log(h0.where(eligible)) + np.log(v90.where(eligible))
                    - np.log(v0.where(eligible)) - np.log(h90.where(eligible)))
        result = xr.Dataset({
            "H_0": h0, "V_0": v0, "H_90": h90, "V_90": v90,
            "intensity": (h0 + v0) / 2,
            "log_cross_ratio": z, "anisotropy": np.tanh(z),
            "valid_h_chi_count": h_count, "valid_v_chi_count": v_count,
            "eligible": eligible, "pair_q_cap": cap,
            "h_wedge_chi": h_selection, "v_wedge_chi": v_selection,
            "common_support": common,
        }, attrs={
            "aggregation_method": METHOD, "source_product": "integration.clean",
            "normalization_mode": "none", "q_cap_applied": True,
            "polarization_pair_id": pair_id,
            "reference_polarization_deg": float(pair[0]),
            "orthogonal_polarization_deg": float(pair[1]),
            "selection_version": SELECTION_VERSION,
            "h_chi_center_degrees": (reference + 180) % 360,
            "v_chi_center_degrees": (reference + 90) % 360,
            "chi_halfwidth_degrees": halfwidth,
            "combine_opposite_sectors": False,
            "h_wedge_label": "Horizontal-left" if reference == 0 else "Lower-left",
            "v_wedge_label": "Vertical-upper" if reference == 0 else "Upper-left",
            "selected_h_chi_bin_count": int(h_mask.sum()),
            "selected_v_chi_bin_count": int(v_mask.sum()),
            "angular_weighting": "equal weight per jointly finite native chi bin within each detector-axis sector",
            "support_policy": "identical H support between acquisitions; identical V support between acquisitions, separately at each energy and q",
            "validity_policy": "all four sector means finite and strictly positive",
            "anisotropy_formula": "tanh((log(H_0)+log(V_90)-log(V_0)-log(H_90))/4)",
            "intensity_formula": "(H_0+V_0)/2; first acquisition only; not gain invariant",
            "sign_convention": "positive for stronger scattering parallel to the reference electric-field axis",
            "variable_polarization_labels": "0 and 90 are relative to the reference polarization; 45/135 uses axes rotated by 45 degrees",
            "source_provenance": provenance,
            "source_fingerprints": _source_fingerprints(first, second, cap),
            "background_policy": "uses the existing processed clean data; this method performs no additional blank/background subtraction",
        })
        result["common_support"].attrs["description"] = "Actual jointly finite in-cap support used in the means; excluded chi bins are always false"
        for name in ("h_wedge_chi", "v_wedge_chi"):
            result[name].attrs["description"] = "Actual single-wedge native chi selector used in the calculation"
        for name in MEAN_VARIABLES:
            result[name].attrs["description"] = f"{name}: sector mean on common acquisition support; labels are pair-relative"
        result["anisotropy"].attrs.update({"units": "dimensionless", "aggregation_method": METHOD})
        result["log_cross_ratio"].attrs["description"] = "z = one quarter of the log cross ratio; A = tanh(z)"
        result["intensity"].attrs["description"] = "Manuscript I=(H_0+V_0)/2; keeps the first acquisition's intensity scale"
        for name in ("valid_h_chi_count", "valid_v_chi_count"):
            result[name].attrs["description"] = "Jointly finite chi bins used in this axis's means for both acquisitions"
        result["eligible"].attrs["description"] = "All four sector means finite and positive on nonempty common support"
        result["pair_q_cap"].attrs["units"] = "angstrom^-1"
        if overlay_energy_ev is not None:
            _record_detector_overlays(result, scans, overlay_energy_ev)
        result.attrs["selection_metadata_sha256"] = _selection_metadata_hash(result)
        result.attrs["result_fingerprints"] = {name: _fingerprint(result[name]) for name in result.data_vars}
        results[pair_id] = result
    return results


def validate_delongchamp_result(result, configuration, scans, pair_id):
    """Guard exports against a different scan, source data, cap, or method."""
    if not isinstance(result, xr.Dataset) or not {"energy", "q", "chi"}.issubset(result.dims):
        raise ValueError("DeLongchamp export requires an energy/q Dataset")
    expected_variables = set(RESULT_VARIABLES)
    if "overlay_energy_ev" in result.attrs:
        expected_variables.update(OVERLAY_VARIABLES)
    if set(result.data_vars) != expected_variables or result.attrs.get("aggregation_method") != METHOD:
        raise ValueError("DeLongchamp result has missing variables or the wrong estimator")
    if result.attrs.get("source_product") != "integration.clean" or result.attrs.get("q_cap_applied") is not True:
        raise ValueError("DeLongchamp export must use q-capped clean data, not fit maps")
    if result.attrs.get("normalization_mode") != "none":
        raise ValueError("DeLongchamp cross-ratio results do not have normalization variants")
    pair, first, second, cap, provenance = _pair_sources(configuration, scans, pair_id)
    validate_recorded_selection(result)
    for dim in ("energy", "q", "chi"):
        if not np.array_equal(result[dim].values, first[dim].values):
            raise ValueError(f"DeLongchamp {pair_id}: {dim} coordinates changed; recalculate this method")
    expected = {
        "polarization_pair_id": pair_id,
        "reference_polarization_deg": float(pair[0]),
        "orthogonal_polarization_deg": float(pair[1]),
        "source_provenance": provenance,
        "source_fingerprints": _source_fingerprints(first, second, cap),
    }
    if any(result.attrs.get(key) != value for key, value in expected.items()):
        raise ValueError("DeLongchamp source data/provenance changed; rerun its calculation cell before exporting")
    if not np.array_equal(result["pair_q_cap"].values, cap.values):
        raise ValueError("DeLongchamp q cap changed; rerun its calculation cell")
    for name in ("valid_h_chi_count", "valid_v_chi_count"):
        if not np.issubdtype(result[name].dtype, np.integer) or bool((result[name] < 0).any()):
            raise ValueError("DeLongchamp support counts must be nonnegative integers")
    if result["eligible"].dtype != bool:
        raise ValueError("DeLongchamp eligibility must be a boolean mask")
    if "overlay_energy_ev" in result.attrs:
        _validate_overlay_sources(result, scans)
    fingerprints = {name: _fingerprint(result[name]) for name in result.data_vars}
    if result.attrs.get("result_fingerprints") != fingerprints:
        raise ValueError("DeLongchamp result values changed; rerun the calculation rather than substituting fit data")
    return result.copy(deep=False)
