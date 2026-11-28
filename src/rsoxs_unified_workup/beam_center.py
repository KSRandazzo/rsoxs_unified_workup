import numpy as np
import PyHyperScattering as phs
import xarray as xr
from joblib import Parallel, delayed, parallel_backend
from scipy.optimize import curve_fit
from tqdm.auto import tqdm
from copy import deepcopy
from datetime import datetime, timezone
from uuid import uuid4
from rsoxs_unified_workup.config import (
    get_beam_center,
    get_beam_centers,
    validate_requested_energies,
)
from rsoxs_unified_workup.masks import _validate_mask_pairs


def wrap_chi(values):
    """Wrap angles into the interval [-180, 180)."""
    return ((np.asarray(values) + 180) % 360) - 180


def get_chi_slice(data, chi_center, chi_halfwidth):
    """Select a chi interval, including intervals crossing ±180°."""
    chi_values = data["chi"].values
    chi_min = wrap_chi(chi_center - chi_halfwidth)
    chi_max = wrap_chi(chi_center + chi_halfwidth)
    wrapped_values = wrap_chi(chi_values)

    if chi_min <= chi_max:
        selected = (
            (wrapped_values >= chi_min)
            & (wrapped_values <= chi_max)
        )
    else:
        selected = (
            (wrapped_values >= chi_min)
            | (wrapped_values <= chi_max)
        )

    return data.sel(chi=selected)


def azimuth_centers(polarization):
    """Return the four chi regions used for one polarization."""
    polarization = float(polarization) % 180

    if np.isclose(polarization, 0) or np.isclose(
        polarization,
        90,
    ):
        return [90, 180, -90, 0]

    if np.isclose(polarization, 45) or np.isclose(
        polarization,
        135,
    ):
        return [45, 135, -45, -135]

    raise ValueError(
        "Beam-center fitting currently supports polarizations "
        "0°, 45°, 90°, and 135°"
    )


def gaussian(x, amplitude, center, sigma, offset):
    """Evaluate a Gaussian peak plus a constant offset."""
    return (
        amplitude
        * np.exp(-((x - center) ** 2) / (2 * sigma**2))
        + offset
    )


def fit_peak(q, intensity, q_target, q_window_halfwidth):
    """Fit a Gaussian peak near the configured q target."""
    q = np.asarray(q)
    intensity = np.asarray(intensity)

    selected = (
        (q > q_target - q_window_halfwidth)
        & (q < q_target + q_window_halfwidth)
        & np.isfinite(q)
        & np.isfinite(intensity)
    )
    q_fit = q[selected]
    intensity_fit = intensity[selected]

    if len(q_fit) < 5:
        return np.nan, (q_fit, intensity_fit), None

    initial_parameters = [
        intensity_fit.max() - intensity_fit.min(),
        q_fit[np.argmax(intensity_fit)],
        (q_fit.max() - q_fit.min()) / 10,
        intensity_fit.min(),
    ]

    try:
        fitted_parameters, _ = curve_fit(
            gaussian,
            q_fit,
            intensity_fit,
            p0=initial_parameters,
        )
    except (RuntimeError, ValueError):
        return np.nan, (q_fit, intensity_fit), None

    fitted_center = float(fitted_parameters[1])
    q_smooth = np.linspace(q_fit.min(), q_fit.max(), 300)
    intensity_smooth = gaussian(q_smooth, *fitted_parameters)

    return (
        fitted_center,
        (q_fit, intensity_fit),
        (q_smooth, intensity_smooth),
    )


def locate_peak_q(
    clean_data,
    polarization,
    chi_halfwidth,
    energy_value,
    q_target,
    q_window_halfwidth,
):
    """Locate the fitted q peak in four azimuthal regions."""
    if energy_value == "all":
        selected_data = clean_data.mean("energy")
    else:
        selected_data = clean_data.sel(
            energy=energy_value,
            method="nearest",
        )

    intensity_curves = {}
    fit_curves = {}
    peaks = {}

    for center in azimuth_centers(polarization):
        intensity_vs_q = get_chi_slice(
            selected_data,
            center,
            chi_halfwidth,
        ).mean("chi")

        q_values = intensity_vs_q["q"].values
        intensity_values = intensity_vs_q.values
        peak_q, fit_data, fit_curve = fit_peak(
            q_values,
            intensity_values,
            q_target,
            q_window_halfwidth,
        )

        if fit_curve is None:
            q_smooth = None
            intensity_smooth = None
        else:
            q_smooth, intensity_smooth = fit_curve

        intensity_curves[center] = {
            "q": q_values,
            "intensity": intensity_values,
        }
        fit_curves[center] = {
            "q_fit": fit_data[0],
            "intensity_fit": fit_data[1],
            "q_smooth": q_smooth,
            "intensity_smooth": intensity_smooth,
        }
        peaks[center] = peak_q

    return selected_data, intensity_curves, fit_curves, peaks


def prepare_fit_inputs(data, final_mask, energy_value):
    """Select one energy and its matching 2D integrator mask."""
    loaded_data = data.unstack("system").transpose(
        "pix_y",
        "pix_x",
        "energy",
    )
    loaded_mask = final_mask.unstack("system").transpose(
        "pix_y",
        "pix_x",
        "energy",
    )

    energy_values = loaded_data["energy"].values
    energy_index = int(
        np.argmin(np.abs(energy_values - energy_value))
    )
    actual_energy = float(energy_values[energy_index])

    selected_data = loaded_data.isel(
        energy=slice(energy_index, energy_index + 1)
    )
    selected_mask = loaded_mask.isel(
        energy=energy_index
    ).transpose("pix_y", "pix_x")

    expected_shape = (
        selected_data.sizes["pix_y"],
        selected_data.sizes["pix_x"],
    )
    if selected_mask.shape != expected_shape:
        raise ValueError(
            f"Integrator mask shape {selected_mask.shape} "
            f"does not match image shape {expected_shape}"
        )

    return selected_data, selected_mask, actual_energy


def reflect_integrated_mask(masked_pixels, reflection_mode):
    """Reflect mask exclusions using the existing nearest-bin rule."""
    if reflection_mode in (None, "none"):
        return masked_pixels

    chi_shifts = {
        "twofold": [180],
        "fourfold": [0, 90, 180, -90],
        "eightfold": [
            0,
            45,
            90,
            135,
            180,
            -45,
            -90,
            -135,
        ],
    }
    if reflection_mode not in chi_shifts:
        raise ValueError(
            f"Unknown reflection mode: {reflection_mode!r}"
        )

    mask_2d = masked_pixels.any(dim="energy")
    chi_values = mask_2d["chi"].values
    q_values = mask_2d["q"].values
    masked_chi_indexes, masked_q_indexes = np.where(
        mask_2d.values
    )

    reflected_values = np.zeros_like(
        mask_2d.values,
        dtype=bool,
    )

    if masked_chi_indexes.size:
        nearest_q_indexes = np.argmin(
            np.abs(
                q_values[:, np.newaxis]
                - q_values[np.newaxis, :]
            ),
            axis=0,
        )

        for shift in chi_shifts[reflection_mode]:
            shifted_chi = wrap_chi(chi_values + shift)
            nearest_chi_indexes = np.argmin(
                np.abs(
                    chi_values[:, np.newaxis]
                    - shifted_chi[np.newaxis, :]
                ),
                axis=0,
            )

            reflected_values[
                nearest_chi_indexes[masked_chi_indexes],
                nearest_q_indexes[masked_q_indexes],
            ] = True

    full_mask_2d = mask_2d.copy(
        data=mask_2d.values | reflected_values
    )
    return full_mask_2d.broadcast_like(
        masked_pixels
    ).transpose(*masked_pixels.dims)

    return full_mask


def integrate_single_energy(integrator, data):
    """Integrate one energy without a one-item progress bar."""
    if data.sizes.get("energy") != 1:
        raise ValueError(
            "Expected exactly one energy for beam-center fitting"
        )

    energy_value = float(data["energy"].values[0])
    image = data.isel(energy=0)
    integrated = integrator.integrateImageStack(image)

    if "energy" not in integrated.dims:
        integrated = integrated.expand_dims(
            energy=[energy_value]
        )

    return integrated.transpose("energy", "chi", "q")


def integrate_at_center(
    selected_data,
    selected_mask,
    beam_center_x,
    beam_center_y,
    postmask_threshold,
    reflection_mode,
    apply_postmask,
):
    """Integrate one energy using one candidate beam center."""
    beam_center_x = float(beam_center_x)
    beam_center_y = float(beam_center_y)

    mask_values = np.asarray(
        selected_mask.values,
        dtype=bool,
    )

    integrator = phs.integrate.PFEnergySeriesIntegrator(
        geomethod="template_xr",
        template_xr=selected_data,
        integration_method="csr",
        maskmethod="numpy",
        mask=mask_values,
    )
    integrator.ni_beamcenter_x = beam_center_x
    integrator.ni_beamcenter_y = beam_center_y
    integrator.mask = mask_values

    remeshed = integrate_single_energy(
        integrator,
        selected_data,
    )

    if not apply_postmask:
        return {
            "remeshed": remeshed,
            "clean": remeshed,
            "remeshed_mask": None,
            "remeshed_ones": None,
            "source_fraction": None,
            "postmask": None,
            "symmetry_mask": None,
            "symmetry_clean": remeshed,
        }

    eligible_values = np.broadcast_to(
        (~mask_values)[..., np.newaxis],
        selected_data.shape,
    ).copy()
    eligible_data = xr.DataArray(
        eligible_values,
        dims=selected_data.dims,
        coords={
            dimension: selected_data.coords[dimension]
            for dimension in selected_data.dims
        },
    )

    integrator.mask = np.zeros_like(
        mask_values,
        dtype=bool,
    )
    remeshed_mask = integrate_single_energy(
        integrator,
        eligible_data,
    )

    ones_input = xr.ones_like(
        selected_data,
        dtype=float,
    )
    remeshed_ones = integrate_single_energy(
        integrator,
        ones_input,
    )

    source_fraction = remeshed_mask / remeshed_ones
    postmask = (
        (source_fraction < postmask_threshold)
        | source_fraction.isnull()
    )
    ordered_postmask = postmask.transpose(
        *remeshed.dims
    )
    if ordered_postmask.shape != remeshed.shape:
        raise ValueError(
            "Postmask shape does not match remeshed data"
        )

    clean = remeshed.copy()
    clean.values[ordered_postmask.values] = np.nan

    symmetry_mask = reflect_integrated_mask(
        postmask,
        reflection_mode,
    )
    ordered_symmetry_mask = symmetry_mask.transpose(
        *remeshed.dims
    )
    if ordered_symmetry_mask.shape != remeshed.shape:
        raise ValueError(
            "Symmetry-mask shape does not match remeshed data"
        )

    symmetry_clean = remeshed.copy()
    symmetry_clean.values[
        ordered_symmetry_mask.values
    ] = np.nan

    return {
        "remeshed": remeshed,
        "clean": clean,
        "remeshed_mask": remeshed_mask,
        "remeshed_ones": remeshed_ones,
        "source_fraction": source_fraction,
        "postmask": postmask,
        "symmetry_mask": symmetry_mask,
        "symmetry_clean": symmetry_clean,
    }


def beam_center_cost(
    selected_data,
    selected_mask,
    polarization,
    beam_center_x,
    beam_center_y,
    fit_config,
):
    """Measure disagreement among the four fitted q peaks."""
    integration = integrate_at_center(
        selected_data=selected_data,
        selected_mask=selected_mask,
        beam_center_x=beam_center_x,
        beam_center_y=beam_center_y,
        postmask_threshold=fit_config[
            "postmask_threshold"
        ],
        reflection_mode=fit_config["reflection_mode"],
        apply_postmask=fit_config["apply_postmask"],
    )

    _, _, _, peaks = locate_peak_q(
        clean_data=integration["symmetry_clean"],
        polarization=polarization,
        chi_halfwidth=fit_config[
            "chi_half_width_degrees"
        ],
        energy_value="all",
        q_target=fit_config["q_target"],
        q_window_halfwidth=fit_config["q_window_halfwidth"],
    )

    peak_values = np.asarray(
        list(peaks.values()),
        dtype=float,
    )

    if (
        peak_values.size != 4
        or not np.all(np.isfinite(peak_values))
    ):
        return np.nan

    return float(np.var(peak_values))


def search_values(center, radius, step):
    """Create an inclusive, stable search axis."""
    if radius < 0:
        raise ValueError("Search radius cannot be negative")
    if step <= 0:
        raise ValueError("Search step must be positive")

    values = np.arange(
        center - radius,
        center + radius + step / 2,
        step,
    )
    return np.round(values, 6)


def evaluate_cost_grid(
    selected_data,
    selected_mask,
    polarization,
    x_values,
    y_values,
    fit_config,
    n_jobs,
    progress_description,
):
    """Evaluate every candidate center with one overall progress bar."""
    total_candidates = len(x_values) * len(y_values)

    tasks = (
        delayed(beam_center_cost)(
            selected_data=selected_data,
            selected_mask=selected_mask,
            polarization=polarization,
            beam_center_x=x_value,
            beam_center_y=y_value,
            fit_config=fit_config,
        )
        for y_value in y_values
        for x_value in x_values
    )

    costs = []

    with parallel_backend("threading"):
        cost_iterator = Parallel(
            n_jobs=n_jobs,
            return_as="generator",
        )(tasks)

        with tqdm(
            total=total_candidates,
            desc=progress_description,
            unit="center",
        ) as progress:
            for cost in cost_iterator:
                costs.append(cost)
                progress.update(1)

    return xr.DataArray(
        np.asarray(costs).reshape(
            len(y_values),
            len(x_values),
        ),
        coords={
            "y": y_values,
            "x": x_values,
        },
        dims=("y", "x"),
        name="beam_center_cost",
    )


def best_grid_point(cost_grid):
    """Return the lowest finite-cost point in a search grid."""
    values = np.asarray(cost_grid.values)

    if not np.any(np.isfinite(values)):
        raise ValueError(
            "No finite beam-center costs were produced"
        )

    flat_index = int(np.nanargmin(values))
    y_index, x_index = np.unravel_index(
        flat_index,
        values.shape,
    )

    return {
        "x": float(cost_grid["x"].values[x_index]),
        "y": float(cost_grid["y"].values[y_index]),
        "cost": float(values[y_index, x_index]),
    }


def _scan_pair_id(scan_record, final_mask):
    """Read and validate the pair identity carried by a scan's mask."""
    pair_id = final_mask.attrs.get("mask_pair_id")
    pair = final_mask.attrs.get("mask_pair_polarizations")

    if (
        not isinstance(pair_id, str)
        or not pair_id
        or not isinstance(pair, (list, tuple))
        or final_mask.attrs.get("mask_union_scope") != "polarization_pair"
    ):
        raise ValueError(
            "The final mask has no valid polarization-pair metadata. "
            "Rebuild the pairwise masks before fitting."
        )

    try:
        polarization = float(scan_record["polarization_deg"])
        members = tuple(float(value) for value in pair)
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError("Invalid polarization-pair metadata") from error

    if (
        len(members) != 2
        or not np.all(np.isfinite(members))
        or not np.isfinite(polarization)
        or polarization not in members
    ):
        raise ValueError(
            "The scan's polarization does not match its final-mask pair"
        )

    _validate_mask_pairs(members, {pair_id: members})
    return pair_id


def _fit_history_entry(
    result,
    processing,
    median_suggestion,
    pass_id,
    started_at_utc,
):
    """Capture a compact record of one fit and its actual mask."""
    mask = result["selected_mask"]
    actual_energy = float(result["actual_fit_energy"])

    if float(mask["energy"].item()) != actual_energy:
        raise ValueError("Fit data and mask energies do not match")

    settings = mask.attrs.get("center_mask_settings")
    summaries = mask.attrs.get("center_mask_summaries")

    if settings is None or summaries is None:
        raise ValueError(
            "Center-mask metadata is missing. "
            "Rebuild the center and final masks before fitting."
        )

    matching = [
        summary
        for summary in summaries
        if float(summary["energy"]) == actual_energy
    ]

    if len(matching) != 1:
        raise ValueError(
            "Expected one center-mask summary for the fit energy"
        )

    return deepcopy({
        "pass_id": pass_id,
        "started_at_utc": started_at_utc,
        "scan_id": int(result["scan_id"]),
        "polarization_deg": float(result["polarization_deg"]),
        "actual_fit_energy": actual_energy,
        "beam_center": mask.attrs["beam_center"],
        "mask_pair_id": mask.attrs["mask_pair_id"],
        "mask_pair_polarizations": mask.attrs["mask_pair_polarizations"],
        "mask_id": mask.attrs["mask_id"],
        "fit_settings": processing["beam_center_fit"],
        "center_mask_settings": settings,
        "center_mask_summary": matching[0],
        "coarse_best": result["coarse_best"],
        "fine_best": result["fine_best"],
        "median_center_suggestion": median_suggestion,
    })


def fit_scan_beam_center(
    scan_record,
    final_mask,
    polarization,
    processing,
):
    """Fit one polarization using coarse and fine searches."""
    fit_config = processing["beam_center_fit"]

    validate_requested_energies(
        scan_record=scan_record,
        energy_values=scan_record["data"].energy.values,
        requested_energies=[fit_config["fit_energy"]],
        setting_name="beam_center_fit.fit_energy",
    )

    pair_id = _scan_pair_id(scan_record, final_mask)
    center = get_beam_center(processing, pair_id)

    if final_mask.attrs.get("beam_center") != center:
        raise ValueError(
            "The final mask uses a different beam center. "
            "Rebuild the center and final masks before fitting."
        )

    if final_mask.attrs.get("center_mask_settings") != processing["center_mask"]:
        raise ValueError(
            "Center-mask settings have changed. "
            "Rebuild the center and final masks before fitting."
        )

    n_jobs = int(
        processing.get("runtime", {}).get(
            "beam_center_jobs",
            1,
        )
    )

    selected_data, selected_mask, actual_energy = (
        prepare_fit_inputs(
            data=scan_record["data"],
            final_mask=final_mask,
            energy_value=fit_config["fit_energy"],
        )
    )

    coarse_x = search_values(
        center["x"],
        fit_config["coarse_search_radius"],
        fit_config["coarse_step"],
    )
    coarse_y = search_values(
        center["y"],
        fit_config["coarse_search_radius"],
        fit_config["coarse_step"],
    )

    print(
        f"Scan {scan_record['scan_id']}, "
        f"polarization={polarization}°: "
        f"starting coarse search at "
        f"{actual_energy:g} eV"
    )
    coarse_grid = evaluate_cost_grid(
        selected_data=selected_data,
        selected_mask=selected_mask,
        polarization=polarization,
        x_values=coarse_x,
        y_values=coarse_y,
        fit_config=fit_config,
        n_jobs=n_jobs,
        progress_description=(
            f"Scan {scan_record['scan_id']} coarse"
        ),
    )
    coarse_best = best_grid_point(coarse_grid)

    fine_x = search_values(
        coarse_best["x"],
        fit_config["fine_search_radius"],
        fit_config["fine_step"],
    )
    fine_y = search_values(
        coarse_best["y"],
        fit_config["fine_search_radius"],
        fit_config["fine_step"],
    )

    print(
        f"Scan {scan_record['scan_id']}: "
        f"coarse center=({coarse_best['x']}, "
        f"{coarse_best['y']}); starting fine search"
    )
    fine_grid = evaluate_cost_grid(
        selected_data=selected_data,
        selected_mask=selected_mask,
        polarization=polarization,
        x_values=fine_x,
        y_values=fine_y,
        fit_config=fit_config,
        n_jobs=n_jobs,
        progress_description=(
            f"Scan {scan_record['scan_id']} fine"
        ),
    )
    fine_best = best_grid_point(fine_grid)

    final_integration = integrate_at_center(
        selected_data=selected_data,
        selected_mask=selected_mask,
        beam_center_x=fine_best["x"],
        beam_center_y=fine_best["y"],
        postmask_threshold=fit_config[
            "postmask_threshold"
        ],
        reflection_mode=fit_config["reflection_mode"],
        apply_postmask=fit_config["apply_postmask"],
    )
    (
        selected_remesh,
        intensity_curves,
        fit_curves,
        peaks,
    ) = locate_peak_q(
        clean_data=final_integration["symmetry_clean"],
        polarization=polarization,
        chi_halfwidth=fit_config[
            "chi_half_width_degrees"
        ],
        energy_value="all",
        q_target=fit_config["q_target"],
        q_window_halfwidth=fit_config["q_window_halfwidth"],
    )

    print(
        f"Scan {scan_record['scan_id']}: "
        f"fine center=({fine_best['x']}, "
        f"{fine_best['y']})"
    )

    return {
        "scan_id": int(scan_record["scan_id"]),
        "polarization_deg": polarization,
        "actual_fit_energy": actual_energy,
        "fit_settings": deepcopy(fit_config),
        "selected_data": selected_data,
        "selected_mask": selected_mask,
        "coarse_grid": coarse_grid,
        "coarse_best": coarse_best,
        "fine_grid": fine_grid,
        "fine_best": fine_best,
        "integration": final_integration,
        "selected_remesh": selected_remesh,
        "intensity_curves": intensity_curves,
        "fit_curves": fit_curves,
        "peaks": peaks,
    }


def _validated_scan_pairs(scans, processing, mask_pairs):
    """Require scan masks to match the configured pairs and centers."""
    _validate_mask_pairs(scans, mask_pairs)
    centers = get_beam_centers(processing, mask_pairs)

    for pair_id, pair in mask_pairs.items():
        for polarization in pair:
            record = scans[polarization]

            if float(record["polarization_deg"]) != float(polarization):
                raise ValueError(
                    "A scan record's polarization does not match its dictionary key"
                )

            mask = record.get("final_mask")
            if mask is None:
                raise ValueError(f"Scan {record['scan_id']} has no final mask")

            if (
                _scan_pair_id(record, mask) != pair_id
                or set(mask.attrs["mask_pair_polarizations"]) != set(pair)
            ):
                raise ValueError(
                    f"Scan {record['scan_id']} has a mask from a different pair. "
                    "Rebuild the pairwise masks."
                )

            if mask.attrs.get("beam_center") != centers[pair_id]:
                raise ValueError(
                    f"The configured center for pair {pair_id!r} has changed. "
                    "Rebuild the center and final masks before fitting."
                )

            for key in ("mask_id", "center_mask_settings", "center_mask_summaries"):
                if key not in mask.attrs:
                    raise ValueError(
                        "Center-mask metadata is missing. "
                        "Rebuild the center and final masks before fitting."
                    )

            if mask.attrs["center_mask_settings"] != processing["center_mask"]:
                raise ValueError(
                    "Center-mask settings have changed. "
                    "Rebuild the center and final masks before fitting."
                )

    return centers


def fit_scan_set_beam_centers(scans, processing, mask_pairs):
    """Fit all scans, storing individual fits and pair-specific medians."""
    if not scans:
        raise ValueError("No scans were supplied for beam-center fitting")

    processing_snapshot = deepcopy(processing)
    pairs_snapshot = deepcopy(mask_pairs)

    # Check every scan before starting any candidate-center search.
    fit_energy = processing_snapshot["beam_center_fit"]["fit_energy"]

    for scan_record in scans.values():
        validate_requested_energies(
            scan_record=scan_record,
            energy_values=scan_record["data"].energy.values,
            requested_energies=[fit_energy],
            setting_name="beam_center_fit.fit_energy",
        )

    _validated_scan_pairs(scans, processing_snapshot, pairs_snapshot)

    pass_id = uuid4().hex
    started_at_utc = datetime.now(timezone.utc).isoformat()
    histories = {}

    for polarization, scan_record in scans.items():
        previous_fit = scan_record.get("beam_center_fit", {})
        if not isinstance(previous_fit, dict):
            raise ValueError("beam_center_fit must be a dictionary")

        history = previous_fit.get("history", [])
        if not isinstance(history, list):
            raise ValueError("Beam-center history must be a list")

        histories[polarization] = deepcopy(history)

    pending_results = {}
    for polarization, scan_record in scans.items():
        pending_results[polarization] = fit_scan_beam_center(
            scan_record=scan_record,
            final_mask=scan_record["final_mask"],
            polarization=polarization,
            processing=processing_snapshot,
        )

    median_suggestions = {}
    for pair_id, pair in pairs_snapshot.items():
        fitted = np.asarray([
            [
                pending_results[polarization]["fine_best"]["x"],
                pending_results[polarization]["fine_best"]["y"],
            ]
            for polarization in pair
        ], dtype=float)

        if not np.all(np.isfinite(fitted)):
            raise ValueError(f"Fitted centers for pair {pair_id!r} must be finite")

        median_values = np.median(fitted, axis=0)
        median_suggestions[pair_id] = {
            "x": float(median_values[0]),
            "y": float(median_values[1]),
        }

        for polarization in pair:
            result = pending_results[polarization]
            histories[polarization].append(
                _fit_history_entry(
                    result=result,
                    processing=processing_snapshot,
                    median_suggestion=median_suggestions[pair_id],
                    pass_id=pass_id,
                    started_at_utc=started_at_utc,
                )
            )
            result["history"] = histories[polarization]

    # Update scan records only after the whole pass succeeds.
    for polarization, result in pending_results.items():
        scans[polarization].pop("beam_center_approval", None)
        scans[polarization]["beam_center_fit"] = result

    return median_suggestions


def _current_center_fit(scan_record, processing):
    """Require a completed fit matching this scan's pair, mask and settings."""
    try:
        mask = scan_record["final_mask"]
        entry = scan_record["beam_center_fit"]["history"][-1]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError(
            "Run beam-center fitting before reviewing or integrating."
        ) from error

    if not isinstance(entry, dict):
        raise ValueError("The recorded fit is invalid. Refit first.")

    pair_id = _scan_pair_id(scan_record, mask)
    center = get_beam_center(processing, pair_id)

    if (
        entry.get("scan_id") != int(scan_record["scan_id"])
        or entry.get("polarization_deg") != float(scan_record["polarization_deg"])
    ):
        raise ValueError("The recorded fit belongs to a different scan")

    if (
        entry.get("mask_pair_id") != pair_id
        or entry.get("mask_pair_polarizations")
        != mask.attrs["mask_pair_polarizations"]
    ):
        raise ValueError(
            "The polarization pair has changed since fitting. Refit first."
        )

    if (
        not entry.get("mask_id")
        or entry["mask_id"] != mask.attrs.get("mask_id")
    ):
        raise ValueError("The final mask has changed since fitting. Refit first.")

    if (
        entry.get("beam_center") != center
        or mask.attrs.get("beam_center") != center
    ):
        raise ValueError(
            f"The configured center for pair {pair_id!r} has changed. "
            "Rebuild the masks and refit."
        )


    recorded_fit_settings = deepcopy(entry.get("fit_settings", {}))
    if "q_window_width" in recorded_fit_settings:
        recorded_fit_settings["q_window_halfwidth"] = (
            recorded_fit_settings.pop("q_window_width")
        )

    if recorded_fit_settings != processing["beam_center_fit"]:
        raise ValueError("Fitting settings have changed. Refit first.")

    if (
        entry.get("center_mask_settings") != processing["center_mask"]
        or mask.attrs.get("center_mask_settings") != processing["center_mask"]
    ):
        raise ValueError(
            "Center-mask settings have changed. "
            "Rebuild the masks and refit."
        )

    if not entry.get("pass_id"):
        raise ValueError("The recorded fit has no pass identifier. Refit first.")

    return entry


def check_beam_center_consistency(scans, processing, mask_pairs):
    """Compare each pair's fitted median with its configured mask center."""
    centers = _validated_scan_pairs(scans, processing, mask_pairs)
    tolerance = float(processing["beam_center_fit"]["fine_step"])

    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("fine_step must be positive and finite")

    reviews = {}
    for pair_id, pair in mask_pairs.items():
        entries = [
            _current_center_fit(scans[polarization], processing)
            for polarization in pair
        ]

        if len({entry["pass_id"] for entry in entries}) != 1:
            raise ValueError(
                f"The scans in pair {pair_id!r} were not fitted in the same pass. "
                "Refit before reviewing."
            )

        fitted = np.asarray([
            [entry["fine_best"]["x"], entry["fine_best"]["y"]]
            for entry in entries
        ], dtype=float)

        if not np.all(np.isfinite(fitted)):
            raise ValueError(f"Fitted centers for pair {pair_id!r} must be finite")

        median_values = np.median(fitted, axis=0)
        median = {
            "x": float(median_values[0]),
            "y": float(median_values[1]),
        }
        center = centers[pair_id]
        difference = {
            axis: median[axis] - center[axis]
            for axis in ("x", "y")
        }

        reviews[pair_id] = {
            "pair_id": pair_id,
            "polarizations": list(pair),
            "center": deepcopy(center),
            "median": median,
            "difference": difference,
            "tolerance": tolerance,
            "within_tolerance": (
                max(abs(value) for value in difference.values())
                <= tolerance + 1e-9
            ),
            "pass_id": entries[0]["pass_id"],
        }

    return reviews


def approve_beam_center(
    scans,
    processing,
    mask_pairs,
    *,
    pair_id,
    approve=False,
):
    """Approve one pair's configured center after reviewing its fits."""
    if approve is not True:
        raise ValueError(
            "Review this pair's fits, then explicitly approve its center."
        )

    if pair_id not in mask_pairs:
        raise ValueError(f"Unknown polarization pair: {pair_id!r}")

    review = check_beam_center_consistency(
        scans,
        processing,
        mask_pairs,
    )[pair_id]

    if not review["within_tolerance"]:
        raise ValueError(
            f"The fitted median for pair {pair_id!r} does not match its center. "
            f"Update [beam_centers.{pair_id}], rebuild the masks, and refit."
        )

    approvals = {}
    for polarization in mask_pairs[pair_id]:
        entry = _current_center_fit(scans[polarization], processing)
        approvals[polarization] = {
            "selection_method": "fitted_review",
            "center": deepcopy(review["center"]),
            "mask_pair_id": pair_id,
            "mask_pair_polarizations": deepcopy(
                entry["mask_pair_polarizations"]
            ),
            "pass_id": entry["pass_id"],
            "mask_id": entry["mask_id"],
        }

    for polarization, approval in approvals.items():
        scans[polarization]["beam_center_approval"] = approval

    return deepcopy(review["center"])


def approve_configured_beam_centers(
    scans,
    processing,
    mask_pairs,
    *,
    approve=False,
):
    """Explicitly use each TOML center without creating a fictitious fit."""
    if approve is not True:
        raise ValueError(
            "Explicitly approve using the configured centers without fitting."
        )

    settings = deepcopy(processing)
    centers = _validated_scan_pairs(scans, settings, mask_pairs)
    pass_id = uuid4().hex
    approved_at = datetime.now(timezone.utc).isoformat()
    pending = {}

    for pair_id, pair in mask_pairs.items():
        for polarization in pair:
            record = scans[polarization]
            mask = record["final_mask"]
            if not mask.attrs.get("mask_id"):
                raise ValueError("The final mask needs a nonempty mask_id.")
            pending[polarization] = {
                "selection_method": "configured_no_fit",
                "center": deepcopy(centers[pair_id]),
                "scan_id": int(record["scan_id"]),
                "polarization_deg": float(record["polarization_deg"]),
                "mask_pair_id": pair_id,
                "mask_pair_polarizations": deepcopy(
                    mask.attrs["mask_pair_polarizations"]
                ),
                "mask_id": mask.attrs["mask_id"],
                "center_mask_settings": deepcopy(settings["center_mask"]),
                "pass_id": pass_id,
                "approved_at_utc": approved_at,
            }

    # A failed validation must not leave only part of the set approved.
    for polarization, approval in pending.items():
        scans[polarization]["beam_center_approval"] = approval
    return deepcopy(centers)


def configured_centers_selected(scans, processing, mask_pairs):
    """Return whether every scan has a current configured-without-fit selection.

    This is a read-only skip check: it never creates or renews an approval.
    Mixed selections and stale selections fail instead of silently skipping.
    """
    if not scans:
        raise ValueError("No scans were supplied for the center-selection check")

    selected = []
    for record in scans.values():
        approval = record.get("beam_center_approval")
        selected.append(
            isinstance(approval, dict)
            and approval.get("selection_method") == "configured_no_fit"
        )

    if not any(selected):
        return False
    if not all(selected):
        raise ValueError(
            "Only part of the scan set has configured centers selected. "
            "Rerun the configured-center selection cell for the whole set, "
            "or rebuild the final masks before fitting."
        )

    _validated_scan_pairs(scans, processing, mask_pairs)
    for record in scans.values():
        get_approved_beam_center(record, processing)
    return True


def _approved_configured_center(scan_record, processing, approval):
    """Reject manual approvals when the scan, pair, center or mask changed."""
    mask = scan_record.get("final_mask")
    if mask is None:
        raise ValueError("Rebuild the final masks before approving a TOML center.")
    pair_id = _scan_pair_id(scan_record, mask)
    center = get_beam_center(processing, pair_id)
    expected = {
        "center": center,
        "scan_id": int(scan_record["scan_id"]),
        "polarization_deg": float(scan_record["polarization_deg"]),
        "mask_pair_id": pair_id,
        "mask_pair_polarizations": mask.attrs["mask_pair_polarizations"],
        "mask_id": mask.attrs.get("mask_id"),
        "center_mask_settings": processing["center_mask"],
    }
    if (
        any(approval.get(key) != value for key, value in expected.items())
        or not approval.get("pass_id")
        or not mask.attrs.get("mask_id")
        or mask.attrs.get("beam_center") != center
        or mask.attrs.get("center_mask_settings") != processing["center_mask"]
    ):
        raise ValueError(
            "The configured-center approval is stale. Rebuild masks if the "
            "center or mask settings changed, then approve the TOML center "
            "again and recompute downstream results."
        )
    return deepcopy(center)


def get_approved_beam_center(scan_record, processing):
    """Require current pair-specific approval before integration."""
    approval = scan_record.get("beam_center_approval")
    if (
        isinstance(approval, dict)
        and approval.get("selection_method") == "configured_no_fit"
    ):
        return _approved_configured_center(scan_record, processing, approval)

    entry = _current_center_fit(scan_record, processing)
    center = get_beam_center(processing, entry["mask_pair_id"])

    if (
        not isinstance(approval, dict)
        or approval.get("center") != center
        or approval.get("mask_pair_id") != entry["mask_pair_id"]
        or approval.get("mask_pair_polarizations")
        != entry["mask_pair_polarizations"]
        or approval.get("pass_id") != entry["pass_id"]
        or approval.get("mask_id") != entry["mask_id"]
    ):
        raise ValueError(
            "This pair's center has not been approved for the current fit "
            "and mask. Review the fits and run the pair approval cell first."
        )

    return deepcopy(center)
