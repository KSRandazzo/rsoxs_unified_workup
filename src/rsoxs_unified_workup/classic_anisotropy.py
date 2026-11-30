"""Classic sector-mean normalized difference, not a cross ratio or fit."""

import numpy as np
import xarray as xr

from . import delongchamp
from .anisotropy import assign_parallel_perpendicular
from .ring_window import validate_window, select_window

METHOD = "classic_normalized_sector_difference"


def sector_difference(parallel, perpendicular, selection, support=None):
    """Mean over chi only, preserving energy (or E) and q coordinates."""
    for array in (parallel, perpendicular):
        if not isinstance(array, xr.DataArray) or "chi" not in array.dims or "q" not in array.dims:
            raise ValueError("Sector inputs require chi, q, and energy/E dimensions")
        if len(array.dims) != 3 or not ({"energy", "E"} & set(array.dims)):
            raise ValueError("Sector inputs require exactly energy/E, chi and q")
        if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
            raise ValueError("Sector inputs must be real numeric intensities")
    parallel, perpendicular = xr.align(parallel, perpendicular, join="exact", copy=False)
    if not isinstance(selection, xr.DataArray) or selection.dims != ("chi",) or selection.dtype != bool:
        raise ValueError("Use a recorded boolean chi selector")
    xr.align(parallel, selection, join="exact", copy=False)
    if not bool(selection.any()):
        raise ValueError("The selected wedge has no native chi bins")
    indices = np.flatnonzero(selection.values)
    p, s = parallel.isel(chi=indices), perpendicular.isel(chi=indices)
    valid = np.isfinite(p) & np.isfinite(s)
    if support is not None:
        xr.align(parallel, support, join="exact", copy=False)
        valid = valid & support.isel(chi=indices)
    p_mean = p.where(valid).mean("chi", skipna=True)
    s_mean = s.where(valid).mean("chi", skipna=True)
    count = valid.sum("chi").astype(np.int64)
    denominator = p_mean + s_mean
    numerator = p_mean - s_mean
    eligible = (count > 0) & np.isfinite(denominator) & (denominator != 0) & np.isfinite(numerator)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        a = (numerator / denominator.where(eligible)).where(eligible)
    a = a.where(np.isfinite(a))
    energy_dim = "energy" if "energy" in a.dims else "E"
    return xr.Dataset({"parallel_intensity": p_mean, "perpendicular_intensity": s_mean,
                       "anisotropy": a, "valid_chi_count": count, "eligible": np.isfinite(a)}).transpose(energy_dim, "q")


def _normalized_sources(configuration, scans, pair_id):
    start, end = validate_window(configuration["processing"])
    pair, first, second, cap, provenance = delongchamp._pair_sources(configuration, scans, pair_id)
    normalized = []
    for pol, clean in zip(pair, (first, second)):
        record = scans[pol].get("normalization", {})
        if (record.get("chi_start_degrees"), record.get("chi_end_degrees")) != (start, end):
            raise ValueError("Method 3 normalization window is stale; rerun normalization")
        array = record.get("ring_normalized")
        if not isinstance(array, xr.DataArray) or set(array.dims) != set(clean.dims):
            raise ValueError("Method 3 requires normalization.ring_normalized")
        array = array.transpose("energy", "chi", "q").reset_coords(drop=True)
        xr.align(array, clean, join="exact", copy=False)
        mean = select_window(clean, configuration["processing"]).where(np.isfinite(select_window(clean, configuration["processing"]))).mean("chi", skipna=True)
        # Validate one energy at a time: do not trust stale or substituted maps.
        for index in range(clean.sizes["energy"]):
            expected = clean.isel(energy=index) / mean.isel(energy=index).where(np.isfinite(mean.isel(energy=index)) & (mean.isel(energy=index) != 0))
            np.testing.assert_allclose(array.isel(energy=index), expected, equal_nan=True, rtol=1e-12, atol=1e-12,
                                       err_msg="Method 3 normalized source no longer matches clean and configured ring mean")
        normalized.append(array)
    return pair, normalized, cap, provenance


def calculate_classic_anisotropy(configuration, scans, selections):
    """Use exactly Method 2's recorded single wedges and common native support."""
    from .config import get_mask_pairs
    if not isinstance(selections, dict) or set(selections) != set(get_mask_pairs(configuration)):
        raise ValueError("Calculate Method 2 selections for every pair before Method 3")
    results = {}
    for pair_id, selection in selections.items():
        delongchamp.validate_delongchamp_result(selection, configuration, scans, pair_id)
        pair, arrays, cap, provenance = _normalized_sources(configuration, scans, pair_id)
        common = selection.common_support & np.isfinite(arrays[0]) & np.isfinite(arrays[1])
        sectors = {}
        for sector_id, axis in (("3a", "v"), ("3b", "h")):
            center = selection.attrs[f"{axis}_chi_center_degrees"]
            parallel_pol, perpendicular_pol = assign_parallel_perpendicular(center, *pair)
            p, s = arrays[pair.index(parallel_pol)], arrays[pair.index(perpendicular_pol)]
            result = sector_difference(p, s, selection[f"{axis}_wedge_chi"], common)
            result["wedge_chi"] = selection[f"{axis}_wedge_chi"].copy(deep=True)
            result["common_support"] = common.where(result.wedge_chi, False).transpose("energy", "chi", "q")
            result["pair_q_cap"] = cap.copy(deep=True)
            result.attrs.update({
                "aggregation_method": METHOD, "method_id": sector_id, "polarization_pair_id": pair_id,
                "source_product": "normalization.ring_normalized", "q_cap_applied": True,
                "parallel_polarization": float(parallel_pol), "perpendicular_polarization": float(perpendicular_pol),
                "chi_center_degrees": float(center), "chi_halfwidth_degrees": selection.attrs["chi_halfwidth_degrees"],
                "sector_label": selection.attrs[f"{axis}_wedge_label"],
                "chi_start_degrees": float(configuration["processing"]["normalization"]["chi_start_degrees"]),
                "chi_end_degrees": float(configuration["processing"]["normalization"]["chi_end_degrees"]),
                "source_provenance": provenance,
                "source_fingerprints": {str(pol): delongchamp._fingerprint(array) for pol, array in zip(pair, arrays)},
                "selection_fingerprints": selection.attrs["result_fingerprints"],
                "formula": "(mean_chi(I_para)-mean_chi(I_perp))/(mean_chi(I_para)+mean_chi(I_perp))",
                "support_policy": "jointly finite normalized bins in the recorded Method 2 wedge, within pair q cap",
                "sign_convention": "positive for stronger scattering parallel to the electric field",
            })
            if "overlay_energy_ev" in selection.attrs:
                carrier = selection.copy(deep=False)
                carrier.attrs = dict(selection.attrs)
                carrier["common_support"] = result.common_support
                # Project the actual support used above, not a new geometric wedge.
                delongchamp._record_detector_overlays(carrier, scans, selection.attrs["overlay_requested_energy_ev"])
                result["detector_aperture"] = carrier[f"detector_{axis}_aperture"].copy(deep=True)
                result["detector_selection"] = carrier[f"detector_{axis}_selection"].copy(deep=True)
                result.attrs.update({key: value for key, value in carrier.attrs.items() if key.startswith("overlay_")})
            result.attrs["result_fingerprints"] = {name: delongchamp._fingerprint(value) for name, value in result.data_vars.items()}
            sectors[sector_id] = result
        results[pair_id] = sectors
    return results


def validate_classic_results(results, configuration, scans, selections):
    """Recalculate and compare every value/selector/provenance before export."""
    expected = calculate_classic_anisotropy(configuration, scans, selections)
    if not isinstance(results, dict) or set(results) != set(expected):
        raise ValueError("Method 3 pair results are incomplete")
    for pair_id, sectors in expected.items():
        if set(results[pair_id]) != set(sectors):
            raise ValueError("Both Method 3 sectors must be present")
        for sector, dataset in sectors.items():
            xr.testing.assert_identical(results[pair_id][sector], dataset)
    return results


def plot_classic_review(results, scans, *, anisotropy_limit=.15, energy_markers_ev=(), energy_range_ev=None,
                        detector_intensity_limits=(1e1, 1e6)):
    """Separate three-column figure per pair and sector; actual recorded overlays."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    from .figures import show_named_figure
    from .plotting import symmetric_anisotropy_limits
    vmin, vmax = symmetric_anisotropy_limits(anisotropy_limit)
    if not 0 < detector_intensity_limits[0] < detector_intensity_limits[1]:
        raise ValueError("Detector limits must be positive and increasing")
    for pair_id, sectors in results.items():
        for sector_id, result in sectors.items():
            if "detector_selection" not in result:
                raise ValueError("Recalculate Method 2/3 with an overlay energy")
            if result.attrs["result_fingerprints"] != {n: delongchamp._fingerprint(v) for n, v in result.data_vars.items()}:
                raise ValueError("Method 3 result/overlay changed; recalculate")
            delongchamp._validate_overlay_sources(result, scans)
            values = result.anisotropy.sortby("energy")
            with plt.style.context("dark_background"):
                fig = plt.figure(figsize=(21, 5.5), constrained_layout=True)
                grid = fig.add_gridspec(2, 3, width_ratios=(.65, 1.3, 1.3))
                detector_axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])]
                map_ax, trace_ax = fig.add_subplot(grid[:, 1]), fig.add_subplot(grid[:, 2])
                for ax, provenance in zip(detector_axes, result.attrs["source_provenance"]):
                    pol = provenance["polarization_deg"]
                    frame, geometry = delongchamp._detector_frame_and_geometry(scans[pol], provenance, result.attrs["overlay_energy_ev"])
                    pixels = frame.values
                    height, width = pixels.shape
                    extent = (-.5, width-.5, -.5, height-.5)
                    ax.imshow(np.ma.masked_where(~np.isfinite(pixels) | (pixels <= 0), pixels), origin="lower", extent=extent,
                              cmap="gray", norm=LogNorm(*detector_intensity_limits), interpolation="nearest")
                    parallel = pol == result.attrs["parallel_polarization"]
                    color = "magenta" if parallel else "cyan"
                    mask = result.detector_selection.sel(polarization=pol).values
                    aperture = result.detector_aperture.sel(polarization=pol).values
                    from matplotlib.colors import to_rgba
                    rgba = np.empty((*mask.shape, 4)); rgba[:] = to_rgba(color); rgba[..., 3] = .28 * mask
                    ax.imshow(rgba, origin="lower", extent=extent, interpolation="nearest")
                    if aperture.any() and not aperture.all():
                        ax.contour(aperture, levels=[.5], colors=[color], linewidths=.8)
                    x, y = geometry["beam_center_x"], geometry["beam_center_y"]
                    angle = np.deg2rad(pol); length = .15 * min(height, width)
                    ax.annotate("", xy=(x+length*np.cos(angle), y+length*np.sin(angle)), xytext=(x,y),
                                arrowprops=dict(arrowstyle="->", color="yellow", lw=1.5))
                    ax.set(title=f"pol={pol:g}°; {result.attrs['overlay_energy_ev']:g} eV", xlabel="Pixel x", ylabel="Pixel y")
                    ax.legend(handles=[Patch(facecolor=color, alpha=.4, label="Parallel" if parallel else "Perpendicular"),
                                       Line2D([],[],color="yellow",label=f"$E$ pol={pol:g}°")], loc="lower right", fontsize=7)
                image = map_ax.pcolormesh(values.q, values.energy, np.ma.masked_invalid(values.values),
                                         shading="auto", cmap="coolwarm", vmin=vmin, vmax=vmax)
                for energy in energy_markers_ev:
                    if not float(values.energy.min()) <= energy <= float(values.energy.max()):
                        raise ValueError("Selected energy is outside Method 3 data")
                    if energy_range_ev is None or energy_range_ev[0] <= energy <= energy_range_ev[1]:
                        map_ax.axhline(energy, color="white", linestyle=":", lw=1)
                    trace = values.sel(energy=energy, method="nearest")
                    trace_ax.plot(trace.q, trace, label=f"{float(trace.energy):g} eV")
                if energy_range_ev is not None:
                    map_ax.set_ylim(*energy_range_ev)
                map_ax.set(xlabel="q (Å⁻¹)", ylabel="Energy (eV)", title=f"Method {sector_id}: A(E,q)")
                trace_ax.set(xlabel="q (Å⁻¹)", ylabel="A", title="Selected-energy A(q)")
                trace_ax.axhline(0,color="gray",linestyle=":")
                if energy_markers_ev:
                    trace_ax.legend(fontsize=8)
                fig.colorbar(image, ax=map_ax, label=f"Method {sector_id} A", shrink=.85)
                fig.suptitle(f"Classic normalized difference — {pair_id} — {result.attrs['sector_label']}")
                show_named_figure(fig, f"classic-method-{sector_id}-{pair_id}-review")
                plt.close(fig)


def plot_consistency(methods, *, energy_markers_ev=(), anisotropy_limit=.15, energy_range_ev=None, name="method-consistency"):
    """Plot independent native maps and selected-energy traces; never interpolate."""
    import matplotlib.pyplot as plt
    from .figures import show_named_figure
    from .plotting import symmetric_anisotropy_limits
    vmin, vmax = symmetric_anisotropy_limits(anisotropy_limit)
    pair_ids = set.intersection(*(set(pairs) for _, pairs in methods))
    if not pair_ids:
        raise ValueError("No common polarization pairs for consistency review")
    for pair_id in sorted(pair_ids):
        with plt.style.context("dark_background"):
            fig, axes = plt.subplots(2, len(methods), figsize=(7*len(methods), 9), squeeze=False, constrained_layout=True)
            # Share only trace y axes; heatmap y axes remain energy axes.
            for trace_axis in axes[1, 1:]:
                trace_axis.sharey(axes[1, 0])
            for column, (label, pairs) in enumerate(methods):
                value = pairs[pair_id]
                value = value["anisotropy"] if isinstance(value, (dict, xr.Dataset)) else value
                value = value.transpose("energy", "q").sortby("energy")
                image = axes[0,column].pcolormesh(value.q, value.energy, np.ma.masked_invalid(value.values),
                                                shading="auto", cmap="coolwarm", vmin=vmin, vmax=vmax)
                for energy in energy_markers_ev:
                    if not float(value.energy.min()) <= energy <= float(value.energy.max()):
                        raise ValueError(f"{label}: requested energy outside measured grid")
                    if energy_range_ev is None or energy_range_ev[0] <= energy <= energy_range_ev[1]:
                        axes[0,column].axhline(energy, color="white", linestyle=":", lw=1)
                    trace = value.sel(energy=energy, method="nearest")
                    axes[1,column].plot(trace.q, trace, label=f"{float(trace.energy):g} eV")
                if energy_range_ev is not None:
                    axes[0,column].set_ylim(*energy_range_ev)
                axes[0,column].set(title=label, xlabel="q (Å⁻¹)", ylabel="Energy (eV)")
                axes[1,column].set(xlabel="q (Å⁻¹)", ylabel="A", title=f"{label}: selected-energy traces")
                axes[1,column].axhline(0,color="gray",linestyle=":")
                if energy_markers_ev:
                    axes[1,column].legend(fontsize=8)
            fig.colorbar(image, ax=list(axes[0]), label="A", shrink=.85)
            fig.suptitle(f"{name}: {pair_id} — compare feature locations and signs, not exact equality")
            show_named_figure(fig, f"{name}-{pair_id}")
            plt.close(fig)
