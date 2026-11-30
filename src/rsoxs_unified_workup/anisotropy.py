from rsoxs_unified_workup.ring_window import single_window_api, modes as ring_modes, active as window_active
import numpy as np
import xarray as xr

from rsoxs_unified_workup.config import pair_scan_records, scan_identity

from rsoxs_unified_workup.normalization import (
    select_chi_region,
)


NORMALIZATION_MODES = {
    "full_ring": "full_ring_normalized",
    "half_ring": "half_ring_normalized",
}


def _polarization_value(value):
    """Return integer-valued polarizations as integers."""
    value = float(value)

    if value.is_integer():
        return int(value)

    return value


def axial_angle_distance(angle_1, angle_2):
    """Return the smallest separation between unoriented axes."""
    return abs(
        ((float(angle_1) - float(angle_2) + 90) % 180)
        - 90
    )


def pair_polarizations(configuration, pair_record):
    """Resolve pair members consistently for separate and mixed runs."""
    return tuple(scan_identity(record)[1] for record in pair_scan_records(configuration, pair_record))


def assign_parallel_perpendicular(
    sector_center,
    polarization_1,
    polarization_2,
):
    """Assign pair members relative to one sector direction."""
    distance_1 = axial_angle_distance(
        sector_center,
        polarization_1,
    )
    distance_2 = axial_angle_distance(
        sector_center,
        polarization_2,
    )

    if np.isclose(distance_1, distance_2):
        raise ValueError(
            f"Sector center {sector_center}° is equally "
            f"aligned with polarizations {polarization_1}° "
            f"and {polarization_2}°"
        )

    if distance_1 < distance_2:
        return polarization_1, polarization_2

    return polarization_2, polarization_1


def calculate_sector_anisotropy(
    scans,
    normalization_key,
    sector,
    parallel_polarization,
    perpendicular_polarization,
):
    """Calculate anisotropy for one normalization and sector."""
    parallel_slice = select_chi_region(
        scans[parallel_polarization]["normalization"][normalization_key],
        center_degrees=sector["chi_center_deg"],
        halfwidth_degrees=sector[
            "chi_halfwidth_deg"
        ],
    )
    perpendicular_slice = select_chi_region(
        scans[perpendicular_polarization]["normalization"][normalization_key],
        center_degrees=sector["chi_center_deg"],
        halfwidth_degrees=sector[
            "chi_halfwidth_deg"
        ],
    )

    parallel_intensity = parallel_slice.mean(
        "chi",
        skipna=True,
    )
    perpendicular_intensity = (
        perpendicular_slice.mean(
            "chi",
            skipna=True,
        )
    )
    denominator = (
        parallel_intensity
        + perpendicular_intensity
    )
    anisotropy = (
        parallel_intensity
        - perpendicular_intensity
    ) / denominator.where(denominator != 0)
    anisotropy.name = "anisotropy"

    return {
        "parallel_polarization": parallel_polarization,
        "perpendicular_polarization": (
            perpendicular_polarization
        ),
        "parallel_slice": parallel_slice,
        "perpendicular_slice": perpendicular_slice,
        "parallel_intensity": parallel_intensity,
        "perpendicular_intensity": (
            perpendicular_intensity
        ),
        "anisotropy": anisotropy,
    }


@single_window_api()
def calculate_sector_anisotropies(
    configuration,
    scans,
):
    """Calculate every configured sector for both normalizations."""
    pairs_by_id = {
        pair["pair_id"]: pair
        for pair in configuration["polarization_pairs"]
    }
    results = {
        mode: {}
        for mode in ring_modes()
    }

    for sector in configuration["anisotropy_sectors"]:
        pair_id = sector["pair_id"]

        if pair_id not in pairs_by_id:
            raise ValueError(
                f"Sector {sector['sector_id']!r} refers "
                f"to unknown pair {pair_id!r}"
            )

        polarization_1, polarization_2 = (
            pair_polarizations(
                configuration,
                pairs_by_id[pair_id],
            )
        )
        parallel, perpendicular = (
            assign_parallel_perpendicular(
                sector_center=sector["chi_center_deg"],
                polarization_1=polarization_1,
                polarization_2=polarization_2,
            )
        )

        for mode, normalization_key in ((mode, "ring_normalized" if mode == "ring" else NORMALIZATION_MODES[mode]) for mode in ring_modes()):
            calculation = calculate_sector_anisotropy(
                scans=scans,
                normalization_key=normalization_key,
                sector=sector,
                parallel_polarization=parallel,
                perpendicular_polarization=perpendicular,
            )
            results[mode][sector["sector_id"]] = {
                **sector,
                **calculation,
            }

    return results


def _relative_chi_slice(data, center_degrees):
    """Express a sector's chi coordinates relative to its center."""
    relative_chi = (
        (
            data["chi"].values
            - float(center_degrees)
            + 180
        )
        % 360
    ) - 180

    return (
        data.assign_coords(chi=relative_chi)
        .sortby("chi")
        .rename({"chi": "relative_chi"})
    )


def aggregate_one_mode(sector_results):
    """Calculate all three aggregate anisotropy methods."""
    if not sector_results:
        raise ValueError("No sector results were supplied")

    sector_ids = list(sector_results)
    reference = sector_results[sector_ids[0]]

    reference_chi = _relative_chi_slice(
        reference["parallel_slice"],
        reference["chi_center_deg"],
    )["relative_chi"]

    parallel_slices = []
    perpendicular_slices = []
    sector_anisotropies = []

    for sector_id in sector_ids:
        sector = sector_results[sector_id]

        parallel = _relative_chi_slice(
            sector["parallel_slice"],
            sector["chi_center_deg"],
        ).interp(relative_chi=reference_chi)

        perpendicular = _relative_chi_slice(
            sector["perpendicular_slice"],
            sector["chi_center_deg"],
        ).interp(relative_chi=reference_chi)

        parallel_slices.append(parallel)
        perpendicular_slices.append(perpendicular)
        sector_anisotropies.append(
            sector["anisotropy"]
        )

    sector_coordinate = xr.IndexVariable(
        "sector",
        sector_ids,
    )
    parallel_stack = xr.concat(
        parallel_slices,
        dim=sector_coordinate,
    )
    perpendicular_stack = xr.concat(
        perpendicular_slices,
        dim=sector_coordinate,
    )
    anisotropy_stack = xr.concat(
        sector_anisotropies,
        dim=sector_coordinate,
    )

    pooled_parallel = parallel_stack.mean(
        "sector",
        skipna=True,
    ).mean(
        "relative_chi",
        skipna=True,
    )
    pooled_perpendicular = perpendicular_stack.mean(
        "sector",
        skipna=True,
    ).mean(
        "relative_chi",
        skipna=True,
    )
    pooled_denominator = (
        pooled_parallel + pooled_perpendicular
    )
    method_1 = (
        pooled_parallel - pooled_perpendicular
    ) / pooled_denominator.where(
        pooled_denominator != 0
    )

    pointwise_denominator = (
        parallel_stack + perpendicular_stack
    )
    pointwise_anisotropy = (
        parallel_stack - perpendicular_stack
    ) / pointwise_denominator.where(
        pointwise_denominator != 0
    )
    method_2 = pointwise_anisotropy.mean(
        ("sector", "relative_chi"),
        skipna=True,
    )

    method_3 = anisotropy_stack.mean(
        "sector",
        skipna=True,
    )

    method_1.name = "anisotropy_method_1"
    method_2.name = "anisotropy_method_2"
    method_3.name = "anisotropy_method_3"

    return {
        "method_1_global_intensity_ratio": method_1,
        "method_2_pointwise_anisotropy": method_2,
        "method_3_sector_anisotropy_mean": method_3,
        "parallel_stack": parallel_stack,
        "perpendicular_stack": perpendicular_stack,
        "pointwise_anisotropy": pointwise_anisotropy,
        "sector_anisotropy_stack": anisotropy_stack,
    }


@single_window_api('sector_anisotropy_results')
def aggregate_anisotropy(sector_anisotropy_results):
    """Calculate all aggregation methods for every mode."""
    return {
        mode: aggregate_one_mode(sector_results)
        for mode, sector_results
        in sector_anisotropy_results.items()
    }


@single_window_api()
def build_pointwise_anisotropy_maps(configuration, scans):
    """Build stitched pointwise maps from q-capped normalization."""
    pairs_by_id = {
        pair["pair_id"]: pair
        for pair in configuration["polarization_pairs"]
    }
    sectors_by_pair = {}

    for sector in configuration["anisotropy_sectors"]:
        sectors_by_pair.setdefault(
            sector["pair_id"], []
        ).append(sector)

    all_results = {
        mode: {}
        for mode in ring_modes()
    }

    def sector_patch(polarization, normalization_key, sector):
        normalization = scans[polarization].get("normalization", {})

        if normalization_key not in normalization:
            raise ValueError(
                "Q-capped normalization is missing. "
                "Rerun normalization for every scan first."
            )

        return select_chi_region(
            normalization[normalization_key],
            center_degrees=sector["chi_center_deg"],
            halfwidth_degrees=sector["chi_halfwidth_deg"],
        ).transpose("energy", "chi", "q")

    for pair_id, sectors in sectors_by_pair.items():
        if pair_id not in pairs_by_id:
            raise ValueError(
                f"Unknown polarization pair {pair_id!r}"
            )

        polarization_1, polarization_2 = pair_polarizations(
            configuration,
            pairs_by_id[pair_id],
        )
        sectors = sorted(
            sectors,
            key=lambda sector: float(sector["chi_center_deg"]),
        )

        for mode, normalization_key in ((mode, "ring_normalized" if mode == "ring" else NORMALIZATION_MODES[mode]) for mode in ring_modes()):
            parallel_patches = []
            perpendicular_patches = []

            for sector in sectors:
                parallel_pol, perpendicular_pol = (
                    assign_parallel_perpendicular(
                        sector["chi_center_deg"],
                        polarization_1,
                        polarization_2,
                    )
                )
                parallel_patches.append(
                    sector_patch(
                        parallel_pol,
                        normalization_key,
                        sector,
                    )
                )
                perpendicular_patches.append(
                    sector_patch(
                        perpendicular_pol,
                        normalization_key,
                        sector,
                    )
                )

            parallel = xr.concat(
                parallel_patches,
                dim="chi",
                join="exact",
            ).sortby("chi")
            perpendicular = xr.concat(
                perpendicular_patches,
                dim="chi",
                join="exact",
            ).sortby("chi")

            parallel, perpendicular = xr.align(
                parallel,
                perpendicular,
                join="exact",
                copy=False,
            )

            chi_values = parallel["chi"].values
            if len(np.unique(chi_values)) != len(chi_values):
                raise ValueError(
                    f"Overlapping sectors produced duplicate "
                    f"chi coordinates for pair {pair_id!r}"
                )

            difference = parallel - perpendicular
            denominator = parallel + perpendicular
            pointwise_anisotropy = (
                difference / denominator.where(denominator != 0)
            )

            parallel.name = "parallel_intensity"
            perpendicular.name = "perpendicular_intensity"
            difference.name = "intensity_difference"
            pointwise_anisotropy.name = "pointwise_anisotropy"

            for array in (
                parallel,
                perpendicular,
                difference,
                pointwise_anisotropy,
            ):
                array.attrs = {
                    **array.attrs,
                    "source_product": "clean",
                    "q_cap_applied": True,
                    **({key: configuration["processing"]["normalization"][key] for key in
                       ("chi_start_degrees", "chi_end_degrees")} if window_active() else {}),
                }

            all_results[mode][pair_id] = {
                "parallel": parallel,
                "perpendicular": perpendicular,
                "difference": difference,
                "anisotropy": pointwise_anisotropy,
                "sector_ids": [
                    sector["sector_id"]
                    for sector in sectors
                ],
            }

    return all_results


@single_window_api('pointwise_results')
def average_pointwise_anisotropy(pointwise_results):
    """Average pointwise anisotropy over chi, separately for each pair."""
    averaged_results = {}

    for mode, pair_results in pointwise_results.items():
        averaged_results[mode] = {}

        for pair_id, result in pair_results.items():
            values = result["anisotropy"]

            if set(values.dims) != {"energy", "chi", "q"}:
                raise ValueError(
                    f"{mode}/{pair_id}: expected energy, chi, and q dimensions"
                )
            if values.attrs.get("q_cap_applied") is not True:
                raise ValueError(
                    f"{mode}/{pair_id}: rerun q-capped pointwise anisotropy first"
                )

            values = values.transpose("energy", "chi", "q")
            mean = values.mean("chi", skipna=True, keep_attrs=True)
            count = values.count("chi")
            mean.name = "chi_averaged_pointwise_anisotropy"
            count.name = "valid_chi_count"

            mean.attrs = {
                **mean.attrs,
                "aggregation_method": "mean_pointwise_anisotropy",
                "averaged_dimension": "chi",
                "angular_weighting": "equal weight per non-NaN chi bin",
            }
            count.attrs = {
                "description": "Number of non-NaN pointwise anisotropy bins used in the chi mean",
            }

            averaged_results[mode][pair_id] = {
                "anisotropy": mean,
                "valid_chi_count": count,
            }

    return averaged_results


@single_window_api('sector_anisotropy_results')
def average_sector_anisotropy(sector_anisotropy_results):
    """Average sector anisotropies, separately for each pair and mode."""
    averaged_results = {}

    for mode, sector_results in sector_anisotropy_results.items():
        sectors_by_pair = {}

        for sector_id, sector in sector_results.items():
            if set(sector["anisotropy"].dims) != {"energy", "q"}:
                raise ValueError(
                    f"{mode}/{sector_id}: expected energy and q dimensions"
                )
            sectors_by_pair.setdefault(
                sector["pair_id"], [],
            ).append((sector_id, sector))

        averaged_results[mode] = {}

        for pair_id, sectors in sectors_by_pair.items():
            stack = xr.concat(
                [
                    sector["anisotropy"].transpose("energy", "q")
                    for _, sector in sectors
                ],
                dim=xr.IndexVariable(
                    "sector", [sector_id for sector_id, _ in sectors],
                ),
                join="exact",
                coords="minimal",
                compat="equals",
            ).transpose("energy", "sector", "q")
            stack = stack.assign_coords(
                sector_label=(
                    "sector", [sector["label"] for _, sector in sectors],
                ),
            )
            stack.name = "sector_anisotropy"

            mean = stack.mean("sector", skipna=True, keep_attrs=True)
            count = stack.count("sector")
            mean.name = "sector_averaged_anisotropy"
            count.name = "valid_sector_count"
            mean.attrs = {
                **mean.attrs,
                "aggregation_method": "mean_sector_anisotropy",
                "averaged_dimension": "sector",
                "sector_weighting": "equal weight per non-NaN sector",
            }
            count.attrs = {
                "description": "Number of non-NaN sector anisotropies used in the sector mean",
            }

            averaged_results[mode][pair_id] = {
                "sector_anisotropy": stack,
                "anisotropy": mean,
                "valid_sector_count": count,
            }

    return averaged_results


@single_window_api('pointwise_results')
def calculate_global_intensity_ratio(pointwise_results):
    """Pool stitched intensities over chi, then calculate anisotropy."""
    global_results = {}

    for mode, pair_results in pointwise_results.items():
        global_results[mode] = {}

        for pair_id, result in pair_results.items():
            parallel = result["parallel"]
            perpendicular = result["perpendicular"]

            for values in (parallel, perpendicular):
                if set(values.dims) != {"energy", "chi", "q"}:
                    raise ValueError(
                        f"{mode}/{pair_id}: expected energy, chi, and q dimensions"
                    )
                if values.attrs.get("q_cap_applied") is not True:
                    raise ValueError(
                        f"{mode}/{pair_id}: rerun q-capped pointwise maps first"
                    )

            parallel, perpendicular = xr.align(
                parallel.transpose("energy", "chi", "q"),
                perpendicular.transpose("energy", "chi", "q"),
                join="exact", copy=False,
            )
            valid = np.isfinite(parallel) & np.isfinite(perpendicular)
            count = valid.sum("chi")

            parallel_mean = parallel.where(valid).mean(
                "chi", skipna=True, keep_attrs=True,
            )
            perpendicular_mean = perpendicular.where(valid).mean(
                "chi", skipna=True, keep_attrs=True,
            )
            denominator = parallel_mean + perpendicular_mean
            anisotropy = (
                (parallel_mean - perpendicular_mean)
                / denominator.where(denominator != 0)
            )

            parallel_mean.name = "global_parallel_intensity"
            perpendicular_mean.name = "global_perpendicular_intensity"
            anisotropy.name = "global_intensity_ratio_anisotropy"
            count.name = "valid_chi_count"

            metadata = {
                "aggregation_method": "global_intensity_ratio",
                "normalization_mode": mode,
                "averaged_dimension": "chi",
                "angular_weighting": "equal weight per jointly finite chi bin",
                "source_product": "clean",
                "q_cap_applied": True,
            }
            for values in (parallel_mean, perpendicular_mean, anisotropy):
                values.attrs = {**values.attrs, **metadata}
            count.attrs = {
                "description": "Number of chi bins with finite parallel and perpendicular intensities",
            }

            global_results[mode][pair_id] = {
                "parallel_intensity": parallel_mean,
                "perpendicular_intensity": perpendicular_mean,
                "anisotropy": anisotropy,
                "valid_chi_count": count,
            }

    return global_results


@single_window_api('pointwise_results')
def summarize_pointwise_energy(
    pointwise_results, q_range, *, q_reduction="mean",
    absolute_q_values=True, require_complete_q_range=False,
):
    """Two data-derived energy diagnostics, never using periodic fit results.

    Main curve: reduce_q(abs(mean_chi(A))) (or signed chi mean).
    Companion: reduce_q(mean_chi(abs(A))). Both use identical finite bins
    and native q windows. All-missing windows remain NaN, including sums.
    """
    if q_reduction not in ("mean", "sum"):
        raise ValueError("q_reduction must be 'mean' or 'sum'")
    if not isinstance(absolute_q_values, (bool, np.bool_)) or not isinstance(require_complete_q_range, (bool, np.bool_)):
        raise ValueError("absolute_q_values and require_complete_q_range must be boolean")
    if (
        not isinstance(q_range, (tuple, list, np.ndarray)) or np.ndim(q_range) != 1
        or len(q_range) != 2 or not np.isfinite(q_range).all()
        or not 0 <= q_range[0] <= q_range[1]
    ):
        raise ValueError("q_range must satisfy 0 <= lower <= upper")
    result = {}
    for mode, pairs in pointwise_results.items():
        result[mode] = {}
        for pair_id, source in pairs.items():
            values = source["anisotropy"]
            if set(values.dims) != {"energy", "chi", "q"} or values.attrs.get("q_cap_applied") is not True:
                raise ValueError("Use measured q-capped pointwise anisotropy with energy, chi, q dimensions, not fit maps")
            values = values.transpose("energy", "chi", "q")
            q = values.q.values
            if not q.size or not np.isfinite(q).all() or not np.all(np.diff(q) > 0):
                raise ValueError("Native q coordinates must be finite and strictly increasing")
            if q_range[1] > float(q.max()) + 1e-12:
                raise ValueError(f"{pair_id}: available q grid is {q.min():g}–{q.max():g} Å⁻¹")
            window = values.isel(q=np.flatnonzero((q >= q_range[0]) & (q <= q_range[1])))
            if not window.sizes["q"]:
                raise ValueError(f"{pair_id}: no native q bins in {q_range}")
            finite = window.where(np.isfinite(window))
            chi_mean = finite.mean("chi", skipna=True)
            magnitude_mean = abs(finite).mean("chi", skipna=True)
            count = np.isfinite(window).sum("chi")
            q_count = (count > 0).sum("q")
            complete = q_count == window.sizes["q"]
            def reduce_q(array):
                reduced = (array.mean("q", skipna=True) if q_reduction == "mean"
                           else array.sum("q", skipna=True, min_count=1))
                return reduced.where(complete) if require_complete_q_range else reduced
            main = abs(chi_mean) if absolute_q_values else chi_mean
            dataset = xr.Dataset({
                "chi_mean_anisotropy": chi_mean,
                "mean_abs_pointwise_anisotropy": magnitude_mean,
                "q_reduced_chi_mean": reduce_q(main),
                "q_reduced_mean_abs": reduce_q(magnitude_mean),
                "valid_chi_count": count, "valid_q_count": q_count,
                "q_window_complete": complete,
            })
            dataset.attrs = {
                "source_product": "pointwise_anisotropy.anisotropy", "q_cap_applied": True,
                "periodic_fit_used": False, "q_range_requested": list(q_range),
                "q_range_selected": [float(window.q.min()), float(window.q.max())],
                "selected_q_bin_count": window.sizes["q"], "q_reduction": q_reduction,
                "absolute_q_values": bool(absolute_q_values),
                "require_complete_q_range": bool(require_complete_q_range),
            }
            result[mode][pair_id] = dataset
    return result


@single_window_api('pointwise_results')
def summarize_energy_diagnostics(
    pointwise_results, delongchamp_results, q_range, *, q_reduction="mean",
    absolute_q_values=True, require_complete_q_range=False,
):
    """Summarize measured pointwise and DeLongchamp A with ONE set of q options.

    Pointwise keeps its signed-chi-mean and mean-absolute companions.
    DeLongchamp already has energy/q dimensions, so only reduce its A over q;
    never invent a chi-resolved companion or reconstruct A from fitted curves.
    Native grids match within each pair; different pairs remain independent.
    None means the optional DeLongchamp method was not calculated.
    """
    pointwise = summarize_pointwise_energy(
        pointwise_results, q_range, q_reduction=q_reduction,
        absolute_q_values=absolute_q_values,
        require_complete_q_range=require_complete_q_range,
    )
    if delongchamp_results is None:
        return {"pointwise": pointwise, "delongchamp": None}

    from rsoxs_unified_workup.delongchamp import METHOD, SELECTION_VERSION

    cross_ratio = {}
    for pair_id, source in delongchamp_results.items():
        if (
            source.attrs.get("aggregation_method") != METHOD
            or source.attrs.get("source_product") != "integration.clean"
            or source.attrs.get("selection_version") != SELECTION_VERSION
            or source.attrs.get("q_cap_applied") is not True
        ):
            raise ValueError("Use measured single-wedge DeLongchamp results, not fitted or pointwise maps")
        values = source["anisotropy"]
        if set(values.dims) != {"energy", "q"}:
            raise ValueError("DeLongchamp A must have energy and q dimensions only")
        values = values.transpose("energy", "q")
        q = np.asarray(values.q.values, dtype=float)
        energy = np.asarray(values.energy.values, dtype=float)
        if not q.size or not np.isfinite(q).all() or not np.all(np.diff(q) > 0):
            raise ValueError("Native q coordinates must be finite and strictly increasing")
        if not energy.size or not np.isfinite(energy).all() or np.unique(energy).size != energy.size:
            raise ValueError("DeLongchamp energy coordinates must be finite and unique")
        if q_range[1] > float(q.max()) + 1e-12:
            raise ValueError(f"{pair_id}: available q grid is {q.min():g}–{q.max():g} Å⁻¹")
        cap, eligible = source["pair_q_cap"], source["eligible"]
        if cap.dims != ("energy",) or set(eligible.dims) != {"energy", "q"} or eligible.dtype != bool:
            raise ValueError("DeLongchamp requires its recorded q cap and boolean eligibility")
        if not np.isfinite(cap.values).all() or (cap.values < 0).any():
            raise ValueError("DeLongchamp q caps must be finite and nonnegative")
        try:
            values, eligible, cap = xr.align(values, eligible, cap, join="exact", copy=False)
        except ValueError as error:
            raise ValueError("DeLongchamp A, eligibility and q cap grids must match exactly") from error
        window = values.where(eligible & (values.q <= cap)).isel(
            q=np.flatnonzero((q >= q_range[0]) & (q <= q_range[1])))
        if not window.sizes["q"]:
            raise ValueError(f"{pair_id}: no native q bins in {q_range}")
        window = window.where(np.isfinite(window))
        count = np.isfinite(window).sum("q")
        complete = count == window.sizes["q"]
        main = abs(window) if absolute_q_values else window
        reduced = (main.mean("q", skipna=True) if q_reduction == "mean"
                   else main.sum("q", skipna=True, min_count=1))
        if require_complete_q_range:
            reduced = reduced.where(complete)
        cross_ratio[pair_id] = xr.Dataset({
            "anisotropy": window, "q_reduced_anisotropy": reduced,
            "valid_q_count": count, "q_window_complete": complete,
        }, attrs={
            "source_product": "delongchamp_anisotropy.anisotropy",
            "source_input": "integration.clean", "q_cap_applied": True,
            "periodic_fit_used": False, "normalization_mode": "none",
            "chi_resolved_companion_available": False,
            "q_range_requested": list(q_range),
            "q_range_selected": [float(window.q.min()), float(window.q.max())],
            "selected_q_bin_count": window.sizes["q"], "q_reduction": q_reduction,
            "absolute_q_values": bool(absolute_q_values),
            "require_complete_q_range": bool(require_complete_q_range),
        })

    for pairs in pointwise.values():
        if set(pairs) != set(cross_ratio):
            raise ValueError("Pointwise and DeLongchamp summaries require matching polarization pairs")
        for pair_id, summary in pairs.items():
            other = cross_ratio[pair_id]
            if not all(np.array_equal(summary[dim], other[dim]) for dim in ("energy", "q")):
                raise ValueError(f"{pair_id}: both methods must use the same native energy/q grid; no interpolation")
    return {"pointwise": pointwise, "delongchamp": cross_ratio}


@single_window_api('pointwise_results')
def summarize_absolute_pointwise_anisotropy(
    pointwise_results,
    q_range,
    *,
    require_complete_q_range=True,
):
    """Summarize |A(E, chi, q)| versus energy on each pair's native q grid.

    Take abs before the chi mean, then calculate both the sum and mean over
    the selected q bins. This gives each contributing chi bin equal weight
    within a q bin and each q bin equal weight in the subsequent q mean.
    NaN/inf values are excluded, never replaced with zero. By default every
    selected q bin must have angular support at an energy, preventing an
    energy-dependent q cap from silently shortening the requested window.
    Existing detector/beamstop masks still permit incomplete chi coverage.
    """
    try:
        bounds = np.asarray(q_range, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("q_range must contain two finite bounds in Å⁻¹") from error
    if bounds.shape != (2,) or not np.isfinite(bounds).all():
        raise ValueError("q_range must contain two finite bounds in Å⁻¹")
    lower, upper = bounds.tolist()
    if lower < 0 or upper < lower:
        raise ValueError("q_range must satisfy 0 <= lower <= upper")
    if not isinstance(require_complete_q_range, bool):
        raise ValueError("require_complete_q_range must be True or False")
    if not pointwise_results:
        raise ValueError("No pointwise anisotropy results supplied")

    summaries = {}
    for mode, pair_results in pointwise_results.items():
        if not pair_results:
            raise ValueError(f"{mode}: no polarization-pair results supplied")
        summaries[mode] = {}
        for pair_id, result in pair_results.items():
            values = result["anisotropy"]
            if not isinstance(values, xr.DataArray) or set(values.dims) != {"energy", "chi", "q"}:
                raise ValueError(f"{mode}/{pair_id}: expected energy, chi, and q dimensions")
            if values.attrs.get("q_cap_applied") is not True:
                raise ValueError(f"{mode}/{pair_id}: rerun q-capped pointwise anisotropy first")
            values = values.transpose("energy", "chi", "q")
            for coordinate in ("energy", "chi", "q"):
                grid = np.asarray(values[coordinate].values, dtype=float)
                if not grid.size or not np.isfinite(grid).all() or len(np.unique(grid)) != len(grid):
                    raise ValueError(f"{mode}/{pair_id}: {coordinate} coordinates must be nonempty, finite, and unique")
            native_q = values.q.values
            if np.any(np.diff(native_q) <= 0):
                raise ValueError(f"{mode}/{pair_id}: q coordinates must increase strictly")
            if upper > float(native_q[-1]) + 1e-12:
                raise ValueError(
                    f"{mode}/{pair_id}: requested q upper bound {upper:g} Å⁻¹ "
                    f"exceeds the available q-grid range {native_q[0]:g} to {native_q[-1]:g} Å⁻¹"
                )
            selected = values.isel(q=np.flatnonzero((native_q >= lower) & (native_q <= upper)))
            if not selected.sizes["q"]:
                raise ValueError(
                    f"{mode}/{pair_id}: no q bins within {lower:g} to {upper:g} Å⁻¹; "
                    f"available q-grid range is {native_q[0]:g} to {native_q[-1]:g} Å⁻¹"
                )
            finite = np.isfinite(selected)
            absolute = abs(selected.where(finite))
            chi_mean = absolute.mean("chi", skipna=True)
            chi_count = finite.sum("chi")
            q_count = np.isfinite(chi_mean).sum("q")
            point_count = finite.sum(("chi", "q"))
            eligible = q_count > 0
            if require_complete_q_range:
                eligible = eligible & (q_count == selected.sizes["q"])
            total = chi_mean.sum("q", skipna=True, min_count=1).where(eligible)
            mean = chi_mean.mean("q", skipna=True).where(eligible)
            dataset = xr.Dataset({
                "sum_abs_anisotropy": total,
                "mean_abs_anisotropy": mean,
                "chi_mean_abs_anisotropy": chi_mean,
                "valid_chi_count": chi_count,
                "valid_q_count": q_count,
                "valid_point_count": point_count,
                "eligible": eligible,
            })
            dataset.attrs = {
                "polarization_pair_id": pair_id,
                "normalization_mode": mode,
                "source_product": values.attrs.get("source_product", "clean"),
                "q_cap_applied": True,
                "q_range_requested": [lower, upper],
                "q_range_selected": [float(selected.q.values[0]), float(selected.q.values[-1])],
                "selected_q_bin_count": selected.sizes["q"],
                "source_chi_bin_count": selected.sizes["chi"],
                "require_complete_q_range": require_complete_q_range,
                "aggregation_order": "abs pointwise A, mean over finite chi bins at each q, then sum or mean over q",
                "weighting": "equal finite chi-bin weights within q; equal q-bin weights",
                "interpretation": "Magnitude summary, not signed anisotropy or a physical q integral; noise contributes positively",
            }
            for key in ("sum_abs_anisotropy", "mean_abs_anisotropy", "chi_mean_abs_anisotropy"):
                dataset[key].attrs = {
                    "q_cap_applied": True,
                    "absolute_value_before_averaging": True,
                    "units": "dimensionless",
                }
            dataset["sum_abs_anisotropy"].attrs["description"] = "Sum over q of the chi mean of absolute pointwise A"
            dataset["mean_abs_anisotropy"].attrs["description"] = "Mean over q of the chi mean of absolute pointwise A"
            dataset["valid_q_count"].attrs["description"] = "Selected q bins with at least one finite angular point"
            dataset["valid_point_count"].attrs["description"] = "Finite pointwise bins across the selected chi and q coordinates"
            dataset["valid_chi_count"].attrs["description"] = "Finite angular bins at each energy and selected q"
            dataset["eligible"].attrs["description"] = "Energy is eligible under the selected q-support policy"
            summaries[mode][pair_id] = dataset
    return summaries
