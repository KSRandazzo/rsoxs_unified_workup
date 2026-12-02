from rsoxs_unified_workup.ring_window import single_window_api, modes as ring_modes, active as window_active
import matplotlib.pyplot as plt
from rsoxs_unified_workup.figures import show_named_figure
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle, Patch, Wedge
import matplotlib.ticker as mticker
from rsoxs_unified_workup.catalog import sample_description, sample_display_name
from rsoxs_unified_workup.config import (
    validate_requested_energies,
    pair_scan_records,
    scan_identity,
    get_review_energies,
)


def review_energy_indices(scan_record, processing, energy_values, *, report_selection=True):
    """Select review frames; optional quiet reporting never skips validation."""
    if not isinstance(report_selection, (bool, np.bool_)):
        raise ValueError("report_selection must be boolean")
    available = np.asarray(energy_values, dtype=float)

    if (
        available.ndim != 1
        or available.size == 0
        or not np.all(np.isfinite(available))
    ):
        raise ValueError(
            "Available energies must be a nonempty, finite 1D array"
        )

    plotting = processing.get("plotting", {})

    if "energy_indices" in plotting:
        raise ValueError(
            "Replace plotting.energy_indices with plotting.energies_ev"
        )

    if plotting.get("energies_ev") is None and scan_record["scan_type"] == "repeats":
        return list(range(available.size))
    requested = get_review_energies(processing)

    if not requested:
        if scan_record["scan_type"] == "repeats":
            return list(range(available.size))

        raise ValueError(
            "Specify [plotting] energies_ev for "
            f"scan_type={scan_record['scan_type']!r}"
        )

    if not isinstance(requested, list) or not requested:
        raise ValueError(
            "plotting.energies_ev must be a nonempty list"
        )

    if any(
        isinstance(energy, bool)
        or not isinstance(energy, (int, float))
        or not np.isfinite(energy)
        or energy <= 0
        for energy in requested
    ):
        raise ValueError(
            "Requested energies must be positive, finite numbers in eV"
        )

    validate_requested_energies(
        scan_record=scan_record,
        energy_values=available,
        requested_energies=requested,
        setting_name="plotting.energies_ev",
    )

    indices = []

    for energy in requested:
        index = int(np.argmin(np.abs(available - energy)))

        if report_selection:
            polarization = scan_record.get("polarization_deg")
            polarization_label = (
                f", polarization={polarization:g}°" if polarization is not None else ""
            )
            print(
                f"Scan {scan_record['scan_id']}{polarization_label}: "
                f"requested {energy:g} eV "
                f"-> selected {available[index]:g} eV"
            )

        if index not in indices:
            indices.append(index)

    return indices


def plot_raw_frames(
    scans,
    processing,
    vmin=1e2,
    vmax=1e6,
    cmap="jet",
):
    """Plot selected raw detector frames for every polarization."""
    with plt.style.context("dark_background"):
        for polarization, scan_data in scans.items():
            data = scan_data["data"]
            energy_values = data.energy.values
            energy_indices = review_energy_indices(
                scan_record=scan_data,
                processing=processing,
                energy_values=energy_values,
            )
            frame_count = len(energy_indices)

            fig, axes = plt.subplots(
                1,
                frame_count,
                figsize=(7.5 * frame_count, 8),
                constrained_layout=True,
            )
            axes = np.atleast_1d(axes).flatten()

            for axis, index in zip(axes, energy_indices):
                image = axis.imshow(
                    data.isel(system=index).values,
                    norm=LogNorm(vmin=vmin, vmax=vmax),
                    cmap=cmap,
                    origin="lower",
                )
                axis.set_title(
                    f"Energy = {energy_values[index]:g} eV"
                )
                axis.axis("off")

            fig.colorbar(
                image,
                ax=axes,
                shrink=0.75,
                label="Intensity",
            )
            fig.suptitle(
                f"Selected energy frames for Scan "
                f"{scan_data['scan_id']}: "
                f"{sample_display_name(scan_data)}\n"
                f"{sample_description(scan_data)}, polarization={scan_data['polarization_deg']:g}°",
                fontsize=16,
            )

            show_named_figure(fig, "raw-detector-frame-review")
            plt.close(fig)


def plot_dark_histograms(
    scans,
    upper_percentile,
    bins=200,
):
    """Plot full and upper-tail-trimmed dark histograms."""
    if not 0 < upper_percentile <= 100:
        raise ValueError(
            "upper_percentile must be between 0 and 100"
        )

    cutoffs = {}

    for polarization, scan_data in scans.items():
        if "darks" not in scan_data:
            raise ValueError(
                f"Dark frames have not been loaded for "
                f"polarization {polarization}°"
            )

        values = scan_data["darks"].values.ravel()
        values = values[np.isfinite(values)]

        if values.size == 0:
            raise ValueError(
                f"No finite dark values for "
                f"polarization {polarization}°"
            )

        lower_bound = np.min(values)
        cutoff = float(np.percentile(values, upper_percentile))
        cutoffs[polarization] = cutoff

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(15, 4),
            constrained_layout=True,
        )

        axes[0].hist(values, bins=bins)
        axes[0].axvline(
            cutoff,
            color="red",
            linestyle="--",
            label=f"{upper_percentile:g}th percentile",
        )
        axes[0].set_title("Full intensity range")
        axes[0].set_xlabel("Dark intensity")
        axes[0].set_ylabel("Pixel count")
        axes[0].legend()

        axes[1].hist(
            values,
            range=(lower_bound, cutoff),
            bins=bins,
        )
        axes[1].set_title(
            f"Intensity through the "
            f"{upper_percentile:g}th percentile"
        )
        axes[1].set_xlabel("Dark intensity")
        axes[1].set_ylabel("Pixel count")

        fig.suptitle(
            f"Dark histogram for Scan "
            f"{scan_data['scan_id']}\n"
            f"{sample_display_name(scan_data)}: "
            f"{sample_description(scan_data)}, polarization={scan_data['polarization_deg']:g}°\n"
            f"Candidate cutoff={cutoff:.2f}; "
            f"upper {100 - upper_percentile:g}% excluded"
        )

        show_named_figure(fig, "dark-frame-histograms")
        plt.close(fig)

    return cutoffs


def plot_dark_masks(scans, dark_masks):
    """Plot the spatial locations of masked dark pixels."""
    polarization_count = len(scans)
    column_count = 2
    row_count = int(np.ceil(polarization_count / column_count))

    fig, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(12, 6 * row_count),
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes).flatten()

    for axis, (polarization, scan_data) in zip(
        axes,
        scans.items(),
    ):
        mask = dark_masks[polarization]
        y_positions, x_positions = np.where(mask.values)

        axis.scatter(
            x_positions,
            y_positions,
            s=3,
            color="cyan",
        )
        axis.set_xlim(0, mask.sizes["pix_x"])
        axis.set_ylim(0, mask.sizes["pix_y"])
        axis.set_aspect("equal")
        axis.set_title(
            f"{sample_display_name(scan_data)}: "
            f"Scan {scan_data['scan_id']}, "
            f"polarization={polarization}°\n"
            f"{len(x_positions):,} masked pixels"
        )
        axis.set_xlabel("Pixel x")
        axis.set_ylabel("Pixel y")

    for unused_axis in axes[polarization_count:]:
        unused_axis.remove()

    first_scan = next(iter(scans.values()))
    fig.suptitle(
        f"Dark-derived hot-pixel masks\n"
        f"{sample_display_name(first_scan)}: "
        f"{sample_description(first_scan)}",
        fontsize=16,
    )

    show_named_figure(fig, "dark-hot-pixel-mask-review")
    plt.close(fig)


def plot_static_mask_overlays(
    scans,
    static_masks,
    beamstop_vertices,
    vmin=1e0,
    vmax=1e9,
    cmap="plasma",
):
    """Compare raw summed frames with their static masks."""
    row_count = len(scans)

    fig, axes = plt.subplots(
        row_count,
        2,
        figsize=(14, 6 * row_count),
        constrained_layout=True,
    )
    axes = np.atleast_2d(axes)

    closed_vertices = np.vstack(
        [beamstop_vertices, beamstop_vertices[0]]
    )

    for row, (polarization, scan_data) in enumerate(
        scans.items()
    ):
        data = scan_data["data"]
        frame_dimension = data.energy.dims[0]
        summed_frame = data.sum(frame_dimension).values
        mask = static_masks[polarization].values

        raw_image = axes[row, 0].imshow(
            summed_frame,
            norm=LogNorm(vmin=vmin, vmax=vmax),
            cmap=cmap,
            origin="lower",
        )
        axes[row, 0].plot(
            closed_vertices[:, 0],
            closed_vertices[:, 1],
            color="cyan",
            linewidth=2,
        )
        axes[row, 0].set_title(
            f"{sample_display_name(scan_data)}: "
            f"Scan {scan_data['scan_id']}, "
            f"polarization={polarization}°\n"
            f"Raw sum with beamstop outline"
        )

        masked_frame = np.ma.masked_where(
            mask,
            summed_frame,
        )
        axes[row, 1].imshow(
            masked_frame,
            norm=LogNorm(vmin=vmin, vmax=vmax),
            cmap=cmap,
            origin="lower",
        )
        axes[row, 1].set_title(
            f"{sample_display_name(scan_data)}: "
            f"Scan {scan_data['scan_id']}, "
            f"polarization={polarization}°\n"
            f"After static mask"
        )

        for axis in axes[row]:
            axis.set_aspect("equal")
            axis.set_xlabel("Pixel x")
            axis.set_ylabel("Pixel y")

    fig.colorbar(
        raw_image,
        ax=axes,
        shrink=0.5,
        label="Summed intensity",
    )

    first_scan = next(iter(scans.values()))
    fig.suptitle(
        f"Static-mask review\n"
        f"{sample_display_name(first_scan)}: "
        f"{sample_description(first_scan)}",
        fontsize=16,
    )

    show_named_figure(fig, "static-detector-mask-review")
    plt.close(fig)


def plot_saturation_overlays(
    scans,
    saturation_masks,
    processing,
    vmin=1e1,
    vmax=1e6,
    cmap="jet",
):
    """Overlay each scan's pairwise saturation mask at review energies."""
    if not scans or set(scans) != set(saturation_masks):
        raise ValueError("Scans and saturation masks must have matching keys")

    rows = []

    for polarization, scan_data in scans.items():
        mask = saturation_masks[polarization]
        energy_dimension = mask.energy.dims[0]
        mask = mask.transpose(energy_dimension, "pix_y", "pix_x")

        data = scan_data["masked_data_static"]
        frame_dimension = data.energy.dims[0]
        data = data.transpose(frame_dimension, "pix_y", "pix_x")

        if data.shape != mask.shape:
            raise ValueError(
                f"Scan {scan_data['scan_id']}: data and mask shapes differ"
            )

        for coordinate in ("energy", "pix_y", "pix_x"):
            if not np.array_equal(
                data[coordinate].values,
                mask[coordinate].values,
            ):
                raise ValueError(
                    f"Scan {scan_data['scan_id']}: "
                    f"data and mask {coordinate} coordinates differ"
                )

        indices = review_energy_indices(
            scan_record=scan_data,
            processing=processing,
            energy_values=data.energy.values,
        )
        rows.append((polarization, scan_data, data, mask, indices))

    row_count = len(rows)
    column_count = max(len(row[4]) for row in rows)

    with plt.style.context("dark_background"):
        fig, axes = plt.subplots(
            row_count,
            column_count,
            figsize=(7 * column_count, 5 * row_count),
            constrained_layout=True,
            squeeze=False,
        )
        active_axes = []

        for row, (polarization, scan_data, data, mask, indices) in enumerate(rows):
            frame_dimension = data.energy.dims[0]
            energy_dimension = mask.energy.dims[0]
            pair = mask.attrs["mask_pair_polarizations"]
            pair_label = "/".join(f"{value:g}°" for value in pair)

            for column, index in enumerate(indices):
                axis = axes[row, column]
                frame = data.isel({frame_dimension: index}).values
                saturation = mask.isel({energy_dimension: index}).values
                y_positions, x_positions = np.where(saturation)

                image = axis.imshow(
                    frame,
                    norm=LogNorm(vmin=vmin, vmax=vmax),
                    cmap=cmap,
                    origin="lower",
                )
                axis.scatter(
                    x_positions,
                    y_positions,
                    color="white",
                    s=1,
                    label="Pairwise saturated pixels",
                )
                axis.set_title(
                    f"{sample_display_name(scan_data)}: "
                    f"Scan {scan_data['scan_id']}, "
                    f"polarization={polarization}°\n"
                    f"Pair={pair_label}; "
                    f"Energy={data.energy.values[index]:g} eV; "
                    f"{len(x_positions):,} saturated pixels"
                )
                axis.set_xlabel("Pixel x")
                axis.set_ylabel("Pixel y")
                axis.set_aspect("equal")
                axis.legend(loc="upper right", fontsize=8)
                active_axes.append(axis)

            for column in range(len(indices), column_count):
                axes[row, column].set_visible(False)

        fig.colorbar(
            image,
            ax=active_axes,
            shrink=0.5,
            label="Intensity",
        )

        first_scan = next(iter(scans.values()))
        fig.suptitle(
            f"Pairwise saturation-mask review\n"
            f"{sample_display_name(first_scan)}: "
            f"{sample_description(first_scan)}",
            fontsize=16,
        )

        show_named_figure(fig, "pairwise-saturation-mask-review")
        plt.close(fig)


def plot_center_mask_review(
    scans,
    saturation_masks,
    center_masks,
    summaries,
    processing,
):
    """Review center-mask radius selection once per polarization pair."""
    if (
        not scans
        or set(scans) != set(saturation_masks)
        or set(scans) != set(center_masks)
        or set(scans) != set(summaries)
    ):
        raise ValueError("Scans, masks, and summaries must have matching keys")

    reviewed_pairs = set()

    for polarization, scan_record in scans.items():
        center_mask = center_masks[polarization]
        pair_id = center_mask.attrs["mask_pair_id"]

        if pair_id in reviewed_pairs:
            continue
        reviewed_pairs.add(pair_id)

        pair = center_mask.attrs["mask_pair_polarizations"]
        pair_label = "/".join(f"{value:g}°" for value in pair)
        scan_label = ", ".join(
            str(scans[value]["scan_id"]) for value in pair
        )

        energy_dimension = center_mask.energy.dims[0]
        center_mask = center_mask.transpose(
            energy_dimension, "pix_y", "pix_x"
        )
        saturation_mask = saturation_masks[polarization].transpose(
            *center_mask.dims
        )

        if saturation_mask.shape != center_mask.shape:
            raise ValueError("Saturation and center-mask shapes differ")

        for coordinate in ("energy", "pix_y", "pix_x"):
            if not np.array_equal(
                saturation_mask[coordinate].values,
                center_mask[coordinate].values,
            ):
                raise ValueError(
                    f"Pair {pair_id!r}: mask {coordinate} coordinates differ"
                )

        pair_summaries = summaries[polarization]
        if len(pair_summaries) != center_mask.sizes[energy_dimension]:
            raise ValueError("Center-mask summary count does not match energies")

        center = center_mask.attrs["beam_center"]
        center_x = center["x"]
        center_y = center["y"]

        energy_indices = review_energy_indices(
            scan_record=scan_record,
            processing=processing,
            energy_values=center_mask.energy.values,
        )

        with plt.style.context("dark_background"):
            fig, axes = plt.subplots(
                len(energy_indices),
                2,
                figsize=(12, 5 * len(energy_indices)),
                constrained_layout=True,
                squeeze=False,
            )

            for row, energy_index in enumerate(energy_indices):
                summary = pair_summaries[energy_index]
                saturation = saturation_mask.isel(
                    {energy_dimension: energy_index}
                ).values
                center_frame = center_mask.isel(
                    {energy_dimension: energy_index}
                ).values

                x_min, x_max, y_min, y_max = summary["search_bounds"]

                axes[row, 0].imshow(
                    saturation,
                    origin="lower",
                    cmap="gray",
                )
                axes[row, 0].scatter(
                    summary["farthest_x"],
                    summary["farthest_y"],
                    color="gold",
                    s=80,
                    label="Radius point",
                )
                axes[row, 0].scatter(
                    center_x,
                    center_y,
                    color="red",
                    s=80,
                    label="Configured beam center",
                )
                axes[row, 0].set_title(
                    f"Energy={summary['energy']:g} eV\n"
                    f"Radius={summary['radius']:.2f} pixels "
                    f"from {summary['radius_source']}"
                )
                axes[row, 0].legend()

                axes[row, 1].imshow(
                    center_frame,
                    origin="lower",
                    cmap="gray",
                )
                axes[row, 1].scatter(
                    center_x,
                    center_y,
                    color="red",
                    s=80,
                    label="Configured beam center",
                )
                axes[row, 1].set_title("Resulting pairwise center mask")
                axes[row, 1].legend()

                for axis in axes[row]:
                    axis.set_xlim(x_min, x_max)
                    axis.set_ylim(y_min, y_max)
                    axis.set_xlabel("Pixel x")
                    axis.set_ylabel("Pixel y")
                    axis.set_aspect("equal")

            fig.suptitle(
                f"Center-mask review: pair {pair_label}\n"
                f"Scans {scan_label}\n"
                f"{sample_display_name(scan_record)}: "
                f"{sample_description(scan_record)}",
                fontsize=16,
            )

            show_named_figure(fig, "beam-center-mask-geometry-review")
            plt.close(fig)


def plot_final_masked_frames(
    scans,
    processing,
    vmin=1e1,
    vmax=1e6,
    cmap="jet",
):
    """Review selected final masked frames and outer usable radius."""
    row_count = len(scans)
    first_scan = next(iter(scans.values()))

    energy_indices = review_energy_indices(
        scan_record=first_scan,
        processing=processing,
        energy_values=first_scan["masked_data_final"].energy.values,
    )
    energy_count = len(energy_indices)

    fig, axes = plt.subplots(
        row_count,
        energy_count,
        figsize=(7 * energy_count, 5 * row_count),
        constrained_layout=True,
    )
    axes = np.asarray(axes, dtype=object).reshape(
        row_count,
        energy_count,
    )

    for row, (polarization, scan_data) in enumerate(
        scans.items()
    ):
        data = scan_data["masked_data_final"]
        center = scan_data["final_mask"].attrs["beam_center"]
        center_settings = scan_data["final_mask"].attrs["center_mask_settings"]
        center_x = center["x"]
        center_y = center["y"]
        outer_radius = center_settings["outer_usable_radius"]

        for column, index in enumerate(energy_indices):
            axis = axes[row, column]
            frame = data.isel(system=index)

            image = axis.imshow(
                frame.values,
                norm=LogNorm(vmin=vmin, vmax=vmax),
                cmap=cmap,
                origin="lower",
            )
            axis.add_patch(
                Circle(
                    (center_x, center_y),
                    outer_radius,
                    fill=False,
                    edgecolor="fuchsia",
                    linestyle="--",
                    linewidth=2,
                )
            )
            axis.set_title(
                f"{sample_display_name(scan_data)}: "
                f"Scan {scan_data['scan_id']}, "
                f"polarization={polarization}°\n"
                f"Energy={data.energy.values[index]:g} eV"
            )
            axis.set_xlabel("Pixel x")
            axis.set_ylabel("Pixel y")
            axis.set_aspect("equal")

    fig.colorbar(
        image,
        ax=axes,
        shrink=0.5,
        label="Intensity",
    )
    fig.suptitle(
        f"Final masked frames and outer usable radius\n"
        f"{sample_display_name(first_scan)}: "
        f"{sample_description(first_scan)}",
        fontsize=16,
    )

    show_named_figure(fig, "final-detector-mask-review")
    plt.close(fig)


def plot_beam_center_fit(fit_result, scan_record):
    """Review the fitted center, q peaks, and search grids."""
    fit_settings = fit_result.get("fit_settings")
    if fit_settings is None:
        fit_settings = fit_result["history"][-1]["fit_settings"]

    q_target = float(fit_settings["q_target"])
    q_window_halfwidth = float(
        fit_settings.get(
            "q_window_halfwidth",
            fit_settings.get("q_window_width"),
        )
    )
    fine_center = fit_result["fine_best"]
    coarse_center = fit_result["coarse_best"]
    remeshed = fit_result["selected_remesh"]
    detector_frame = fit_result["selected_data"].isel(
        energy=0
    )
    coarse_grid = fit_result["coarse_grid"]
    fine_grid = fit_result["fine_grid"]

    with plt.style.context("dark_background"):
        fig, axes = plt.subplots(
            2,
            3,
            figsize=(18, 10),
            constrained_layout=True,
        )

        remesh_image = axes[0, 0].pcolormesh(
            remeshed["q"],
            remeshed["chi"],
            remeshed,
            shading="auto",
        )
        axes[0, 0].set_title("Data used for beam-center scoring")
        axes[0, 0].set_xlabel("q")
        axes[0, 0].set_ylabel("chi")
        fig.colorbar(
            remesh_image,
            ax=axes[0, 0],
            shrink=0.7,
            label="Intensity",
        )

        for center, curve in fit_result[
            "intensity_curves"
        ].items():
            axes[0, 1].plot(
                curve["q"],
                curve["intensity"],
                label=f"{center}°",
            )
        axes[0, 1].set_yscale("log")
        axes[0, 1].set_title("Azimuthal-region intensity curves")
        axes[0, 1].set_xlabel("q")
        axes[0, 1].set_ylabel("Intensity")
        for axis in (axes[0, 0], axes[0, 1]):
            axis.axvspan(
                q_target - q_window_halfwidth,
                q_target + q_window_halfwidth,
                color="yellow",
                alpha=0.12,
                linewidth=0,
                label=f"Fit window ±{q_window_halfwidth:g} Å⁻¹",
                zorder=2,
            )
            axis.axvline(
                q_target,
                color="yellow",
                linestyle=":",
                linewidth=0.8,
                label=f"Target q={q_target:g} Å⁻¹",
                zorder=3,
            )
            axis.legend(fontsize=8)

        for center, curve in fit_result[
            "fit_curves"
        ].items():
            axes[0, 2].scatter(
                curve["q_fit"],
                curve["intensity_fit"],
                s=10,
                label=f"{center}° data",
            )
            if curve["q_smooth"] is not None:
                axes[0, 2].plot(
                    curve["q_smooth"],
                    curve["intensity_smooth"],
                    label=f"{center}° fit",
                )
        axes[0, 2].set_title("Gaussian peak fits")
        axes[0, 2].set_xlabel("q")
        axes[0, 2].set_ylabel("Intensity")
        axes[0, 2].legend(fontsize=8)

        axes[1, 0].imshow(
            detector_frame,
            norm=LogNorm(vmin=1, vmax=1e5),
            origin="lower",
            cmap="jet",
        )
        axes[1, 0].scatter(
            fine_center["x"],
            fine_center["y"],
            color="deeppink",
            s=40,
        )
        for radius in (5, 50, 150):
            axes[1, 0].add_patch(
                Circle(
                    (fine_center["x"], fine_center["y"]),
                    radius,
                    fill=False,
                    edgecolor="deeppink",
                )
            )
        axes[1, 0].set_title("Fitted center on detector")
        axes[1, 0].set_xlabel("Pixel x")
        axes[1, 0].set_ylabel("Pixel y")
        axes[1, 0].set_aspect("equal")

        coarse_image = axes[1, 1].pcolormesh(
            coarse_grid["x"],
            coarse_grid["y"],
            coarse_grid,
            shading="auto",
        )
        axes[1, 1].scatter(
            coarse_center["x"],
            coarse_center["y"],
            marker="x",
            color="cyan",
            s=100,
        )
        axes[1, 1].set_title("Coarse-search cost")
        axes[1, 1].set_xlabel("Center x")
        axes[1, 1].set_ylabel("Center y")
        axes[1, 1].set_aspect("equal")
        axes[1, 1].xaxis.set_major_locator(
            mticker.MaxNLocator(integer=True)
        )
        axes[1, 1].yaxis.set_major_locator(
            mticker.MaxNLocator(integer=True)
        )
        fig.colorbar(
            coarse_image,
            ax=axes[1, 1],
            shrink=0.7,
            label="Peak-variance cost",
        )

        fine_image = axes[1, 2].pcolormesh(
            fine_grid["x"],
            fine_grid["y"],
            fine_grid,
            shading="auto",
        )
        axes[1, 2].scatter(
            fine_center["x"],
            fine_center["y"],
            marker="x",
            color="cyan",
            s=100,
        )
        axes[1, 2].set_title("Fine-search cost")
        axes[1, 2].set_xlabel("Center x")
        axes[1, 2].set_ylabel("Center y")
        axes[1, 2].set_aspect("equal")
        axes[1, 2].xaxis.set_major_locator(
            mticker.MultipleLocator(0.1)
        )
        axes[1, 2].yaxis.set_major_locator(
            mticker.MultipleLocator(0.1)
        )
        fig.colorbar(
            fine_image,
            ax=axes[1, 2],
            shrink=0.7,
            label="Peak-variance cost",
        )

        fig.suptitle(
            f"Beam-center fit for Scan "
            f"{scan_record['scan_id']}, "
            f"polarization="
            f"{fit_result['polarization_deg']}°\n"
            f"{sample_display_name(scan_record)}: "
            f"{sample_description(scan_record)}\n"
            f"Fine center=({fine_center['x']}, "
            f"{fine_center['y']}); "
            f"energy={fit_result['actual_fit_energy']:g} eV",
            fontsize=15,
        )

        show_named_figure(fig, "beam-center-fit-search-review")
        plt.close(fig)


def plot_integration_review(scan_record, processing):
    """Review integration results stored inside one scan record."""
    result = scan_record["integration"]
    datasets = [
        ("remeshed", "Integrated data", "Intensity"),
        (
            "remeshed_mask",
            "Integrated eligible-pixel image",
            "Source-pixel count",
        ),
        (
            "remeshed_ones",
            "Integrated ones",
            "Source-pixel count",
        ),
        (
            "source_fraction",
            "Fraction of eligible source pixels",
            "Fraction",
        ),
        (
            "clean_uncapped_q",
            "Postmasked data without q cap",
            "Intensity",
        ),
        (
            "clean",
            "Postmasked data with q cap",
            "Intensity",
        ),
    ]

    sample_points = [
        (0.015, -50, "red"),
        (0.04, 50, "cyan"),
        (0.11, -100, "lawngreen"),
    ]

    energy_values = result["remeshed"].energy.values
    energy_indices = review_energy_indices(
        scan_record=scan_record,
        processing=processing,
        energy_values=energy_values,
    )

    for energy_index in energy_indices:
        energy = float(energy_values[energy_index])
        q_cap = float(
            result["q_cap"].sel(
                energy=energy,
                method="nearest",
            )
        )

        with plt.style.context("dark_background"):
            fig, axes = plt.subplots(
                2,
                3,
                figsize=(16, 10),
                constrained_layout=True,
            )

            for axis, (
                key,
                title,
                colorbar_label,
            ) in zip(axes.flat, datasets):
                frame = result[key].isel(
                    energy=energy_index
                )
                image = axis.pcolormesh(
                    frame["q"],
                    frame["chi"],
                    frame,
                    shading="auto",
                )
                axis.set_title(title)
                axis.set_xlabel("q (Å⁻¹)")
                axis.set_ylabel("chi (degrees)")
                fig.colorbar(
                    image,
                    ax=axis,
                    shrink=0.7,
                    label=colorbar_label,
                )
                if key == "clean":
                    axis.axvline(
                        q_cap,
                        color="fuchsia",
                        linestyle="--",
                        label=f"q cap={q_cap:.4f} Å⁻¹",
                    )

                for q_value, chi_value, color in sample_points:
                    sampled_intensity = frame.sel(
                        q=q_value,
                        chi=chi_value,
                        method="nearest",
                    ).item()

                    axis.plot(
                        q_value,
                        chi_value,
                        marker="o",
                        color=color,
                        markersize=7,
                        linestyle="none",
                        label=(
                            f"q={q_value:g}, "
                            f"χ={chi_value:g}: "
                            f"{sampled_intensity:.2f}"
                        ),
                    )

                axis.legend(
                    loc="upper right",
                    fontsize=7,
                )

            fig.suptitle(
                f"Final integration for Scan "
                f"{scan_record['scan_id']}, "
                f"polarization="
                f"{scan_record['polarization_deg']}°\n"
                f"{sample_display_name(scan_record)}: "
                f"{sample_description(scan_record)}\n"
                f"Energy={float(energy):g} eV; "
                f"shared center="
                f"({result['beam_center_x']}, "
                f"{result['beam_center_y']}); "
                f"postmask threshold="
                f"{result['postmask_threshold']:g}",
                fontsize=15,
            )

            show_named_figure(fig, "final-integration-review")
            plt.close(fig)


def plot_dark_integration_review(
    scan_record,
    processing,
):
    """Compare the selected raw dark with its stored integrated result."""
    result = scan_record["dark_integration"]
    original_dark = result["original_dark"]
    upper_percentile = processing["darks"]["upper_percentile"]
    vmin = float(np.nanmin(original_dark.values))
    vmax = float(
        np.nanpercentile(
            original_dark.values,
            upper_percentile,
        )
    )
    sample_points = [
        (0.02, -50, "red"),
        (0.005, 170, "cyan"),
        (0.08, -90, "lawngreen"),
        (0.12, -90, "goldenrod"),
    ]

    energy_values = result["darks_clean"].energy.values
    energy_indices = review_energy_indices(
        scan_record,
        processing,
        energy_values,
    )

    for energy_index in energy_indices:
        energy = float(energy_values[energy_index])
        integrated_dark = result[
            "darks_clean"
        ].isel(energy=energy_index)

        with plt.style.context("dark_background"):
            fig, axes = plt.subplots(
                1,
                2,
                figsize=(14, 6),
                constrained_layout=True,
            )

            original_image = axes[0].pcolormesh(
                original_dark["pix_x"],
                original_dark["pix_y"],
                original_dark,
                shading="auto",
                vmin=vmin,
                vmax=vmax,
            )
            axes[0].set_title(
                f"Original dark, time="
                f"{result['dark_frame_index']}"
            )
            axes[0].set_xlabel("Pixel x")
            axes[0].set_ylabel("Pixel y")
            axes[0].set_aspect("equal")
            fig.colorbar(
                original_image,
                ax=axes[0],
                shrink=0.7,
                label="Dark counts",
            )

            integrated_image = axes[1].pcolormesh(
                integrated_dark["q"],
                integrated_dark["chi"],
                integrated_dark,
                shading="auto",
            )
            axes[1].set_title(
                "Integrated dark with postmask"
            )
            axes[1].set_xlabel("q (Å⁻¹)")
            axes[1].set_ylabel("chi (degrees)")
            fig.colorbar(
                integrated_image,
                ax=axes[1],
                shrink=0.7,
                label="Dark counts",
            )

            for q_value, chi_value, color in sample_points:
                sampled_intensity = integrated_dark.sel(
                    q=q_value,
                    chi=chi_value,
                    method="nearest",
                ).item()
                axes[1].plot(
                    q_value,
                    chi_value,
                    marker="o",
                    color=color,
                    linestyle="none",
                    markersize=7,
                    label=(
                        f"q={q_value:g}, "
                        f"χ={chi_value:g}: "
                        f"{sampled_intensity:.2f}"
                    ),
                )

            axes[1].legend(
                loc="upper right",
                fontsize=7,
            )
            fig.suptitle(
                f"Dark integration for Scan "
                f"{scan_record['scan_id']}, "
                f"polarization="
                f"{scan_record['polarization_deg']}°\n"
                f"{sample_display_name(scan_record)}: "
                f"{sample_description(scan_record)}\n"
                f"Energy={float(energy):g} eV",
                fontsize=15,
            )

            show_named_figure(fig, "dark-integration-and-subtraction-review")
            plt.close(fig)


@single_window_api()
def plot_normalization_review(scans, processing):
    """Compare normalization factors stored inside the scan records."""
    if window_active():
        from rsoxs_unified_workup.window_plots import plot_window_normalization
        return plot_window_normalization(scans, processing)
    first_scan = next(iter(scans.values()))
    first_result = first_scan["normalization"]

    energy_values = first_result["full_ring_mean"].energy.values
    energy_indices = review_energy_indices(
        first_scan,
        processing,
        energy_values,
    )

    for energy_index in energy_indices:
        energy = float(energy_values[energy_index])
        with plt.style.context("dark_background"):
            fig, axes = plt.subplots(
                1,
                3,
                figsize=(18, 5),
                constrained_layout=True,
            )

            for polarization, scan_record in scans.items():
                result = scan_record["normalization"]
                full_mean = result[
                    "full_ring_mean"
                ].sel(energy=energy)
                half_mean = result[
                    "half_ring_mean"
                ].sel(energy=energy)
                label = (
                    f"{polarization}°; "
                    f"scan {scans[polarization]['scan_id']}"
                )

                axes[0].plot(
                    full_mean["q"],
                    full_mean,
                    label=label,
                )
                axes[1].plot(
                    half_mean["q"],
                    half_mean,
                    label=label,
                )
                axes[2].plot(
                    full_mean["q"],
                    half_mean / full_mean,
                    label=label,
                )

            axes[0].set_title("Full-ring mean intensity")
            axes[1].set_title("Half-ring mean intensity")
            axes[2].set_title(
                "Half-ring mean / full-ring mean"
            )

            axes[0].set_yscale("log")
            axes[1].set_yscale("log")

            for axis in axes:
                axis.set_xlabel("q (Å⁻¹)")
                axis.legend(fontsize=8)

            axes[0].set_ylabel("Mean intensity")
            axes[1].set_ylabel("Mean intensity")
            axes[2].set_ylabel("Intensity ratio")

            fig.suptitle(
                f"Normalization review at "
                f"{float(energy):g} eV\n"
                f"{sample_display_name(first_scan)}: "
                f"{sample_description(first_scan)}\n"
                f"Half ring: center="
                f"{first_result['half_ring_center_degrees']:g}°, "
                f"halfwidth="
                f"{first_result['half_ring_halfwidth_degrees']:g}°",
                fontsize=15,
            )

            show_named_figure(fig, "ring-normalization-review")
            plt.close(fig)


def plot_flux_correction_review(scans, processing):
    """Review flux correction stored inside the scan records."""
    first_scan = next(iter(scans.values()))
    first_result = first_scan["flux_correction"]

    if not first_result:
        print("Flux correction is disabled; skipping its review plots.")
        return

    with plt.style.context("dark_background"):
        fig, axis = plt.subplots(
            1,
            1,
            figsize=(7, 5),
            constrained_layout=True,
        )

        for polarization, scan_record in scans.items():
            result = scan_record["flux_correction"]
            flux = result["flux"]
            axis.plot(
                flux.energy,
                flux,
                marker="o",
                label=(
                    f"{polarization}°; "
                    f"scan {scans[polarization]['scan_id']}"
                ),
            )

        axis.set_title("Au mesh current")
        axis.set_xlabel("Energy (eV)")
        axis.set_ylabel("Au mesh current")
        axis.legend()
        fig.suptitle(
            f"Incident-flux monitor review\n"
            f"{sample_display_name(first_scan)}: "
            f"{sample_description(first_scan)}",
            fontsize=15,
        )

        show_named_figure(fig, "incident-flux-monitor-review")
        plt.close(fig)

    energy_values = first_result["flux_corrected"].energy.values
    energy_indices = review_energy_indices(
        first_scan,
        processing,
        energy_values,
    )

    for energy_index in energy_indices:
        energy = float(energy_values[energy_index])
        with plt.style.context("dark_background"):
            fig, axes = plt.subplots(
                1,
                2,
                figsize=(14, 5),
                constrained_layout=True,
            )

            for polarization, scan_record in scans.items():
                flux_result = scan_record["flux_correction"]
                raw_mean = scan_record["integration"]["clean"].sel(
                    energy=energy
                ).mean("chi", skipna=True)
                corrected_mean = flux_result[
                    "flux_corrected"
                ].sel(
                    energy=energy
                ).mean("chi", skipna=True)
                label = (
                    f"{polarization}°; "
                    f"scan {scans[polarization]['scan_id']}"
                )

                axes[0].plot(
                    raw_mean["q"],
                    raw_mean,
                    label=label,
                )
                axes[1].plot(
                    corrected_mean["q"],
                    corrected_mean,
                    label=label,
                )

            axes[0].set_title("Before flux correction")
            axes[1].set_title("After flux correction")

            for axis in axes:
                axis.set_yscale("log")
                axis.set_xlabel("q (Å⁻¹)")
                axis.set_ylabel("Chi-averaged intensity")
                axis.legend(fontsize=8)

            fig.suptitle(
                f"Flux-correction review at "
                f"{float(energy):g} eV\n"
                f"{sample_display_name(first_scan)}: "
                f"{sample_description(first_scan)}",
                fontsize=15,
            )

            show_named_figure(fig, "flux-corrected-integration-review")
            plt.close(fig)


@single_window_api('sector_anisotropy_results')
def plot_sector_anisotropy_review(
    scans,
    sector_anisotropy_results,
    vmin=-0.05,
    vmax=0.05,
):
    """Plot every configured sector for each normalization."""
    first_scan = next(iter(scans.values()))

    for mode, sector_results in (
        sector_anisotropy_results.items()
    ):
        sector_count = len(sector_results)
        column_count = min(4, sector_count)
        row_count = int(
            np.ceil(sector_count / column_count)
        )

        with plt.style.context("dark_background"):
            fig, axes = plt.subplots(
                row_count,
                column_count,
                figsize=(
                    6 * column_count,
                    5 * row_count,
                ),
                constrained_layout=True,
            )
            axes = np.atleast_1d(axes).flatten()

            for axis, sector in zip(
                axes,
                sector_results.values(),
            ):
                values = sector["anisotropy"]
                image = axis.pcolormesh(
                    values["q"],
                    values["energy"],
                    values,
                    shading="auto",
                    cmap="coolwarm",
                    vmin=vmin,
                    vmax=vmax,
                )
                axis.set_title(
                    f"{sector['label']}\n"
                    f"χ center="
                    f"{sector['chi_center_deg']:g}°, "
                    f"halfwidth="
                    f"{sector['chi_halfwidth_deg']:g}°\n"
                    f"parallel="
                    f"{sector['parallel_polarization']}°, "
                    f"perpendicular="
                    f"{sector['perpendicular_polarization']}°"
                )
                axis.set_xlabel("q (Å⁻¹)")
                axis.set_ylabel("Energy (eV)")

            for unused_axis in axes[sector_count:]:
                unused_axis.remove()

            fig.colorbar(
                image,
                ax=axes[:sector_count].tolist(),
                shrink=0.7,
                label="Anisotropy",
            )
            fig.suptitle(
                f"Anisotropy by sector using "
                f"{mode.replace('_', ' ')} normalization\n"
                f"{sample_display_name(first_scan)}: "
                f"{sample_description(first_scan)}",
                fontsize=16,
            )

            show_named_figure(fig, "sector-anisotropy-maps")
            plt.close(fig)


@single_window_api('sector_anisotropy_results')
def plot_anisotropy_sector_overlays(
    scans,
    configuration,
    sector_anisotropy_results,
    energy_value=None,
):
    """Overlay configured anisotropy sectors on detector frames."""
    processing = configuration["processing"]
    full_ring_sectors = sector_anisotropy_results["ring" if window_active() else "full_ring"]

    for pair in configuration["polarization_pairs"]:
        sectors = [
            sector
            for sector in full_ring_sectors.values()
            if sector["pair_id"] == pair["pair_id"]
        ]
        if not sectors:
            continue

        polarizations = [
            scan_identity(record)[1]
            for record in pair_scan_records(configuration, pair)
        ]

        with plt.style.context("dark_background"):
            fig, axes = plt.subplots(
                2,
                len(sectors),
                figsize=(5 * len(sectors), 10),
                constrained_layout=True,
            )
            axes = np.asarray(
                axes,
                dtype=object,
            ).reshape(2, len(sectors))

            for row, polarization in enumerate(
                polarizations
            ):
                scan_record = scans[polarization]
                center = (
                    scan_record["integration"]["beam_center_x"],
                    scan_record["integration"]["beam_center_y"],
                )
                data = scan_record["masked_data_final"]
                energies = np.asarray(
                    data.energy.values,
                    dtype=float,
                )

                if energy_value is None:
                    energy_index = 0
                else:
                    energy_index = int(
                        np.argmin(
                            np.abs(
                                energies - energy_value
                            )
                        )
                    )

                frame = data.isel(system=energy_index)
                radius = float(
                    np.hypot(
                        frame.sizes["pix_x"],
                        frame.sizes["pix_y"],
                    )
                )

                for column, sector in enumerate(
                    sectors
                ):
                    axis = axes[row, column]
                    axis.imshow(
                        frame,
                        norm=LogNorm(vmin=1e2, vmax=1e5),
                        cmap="jet",
                        origin="lower",
                    )

                    is_parallel = (
                        polarization
                        == sector[
                            "parallel_polarization"
                        ]
                    )
                    color = (
                        "purple"
                        if is_parallel
                        else "white"
                    )
                    axis.add_patch(
                        Wedge(
                            center=center,
                            r=radius,
                            theta1=(
                                sector["chi_center_deg"]
                                - sector[
                                    "chi_halfwidth_deg"
                                ]
                            ),
                            theta2=(
                                sector["chi_center_deg"]
                                + sector[
                                    "chi_halfwidth_deg"
                                ]
                            ),
                            facecolor=color,
                            alpha=0.4,
                        )
                    )
                    axis.set_title(
                        f"{sector['label']}; "
                        f"polarization={polarization}°\n"
                        f"{'parallel' if is_parallel else 'perpendicular'}; "
                        f"halfwidth="
                        f"{sector['chi_halfwidth_deg']:g}°"
                    )
                    axis.set_xlim(0, frame.sizes["pix_x"])
                    axis.set_ylim(0, frame.sizes["pix_y"])
                    axis.set_aspect("equal")
                    axis.set_xticks([])
                    axis.set_yticks([])

            first_scan = scans[polarizations[0]]
            fig.legend(
                handles=[
                    Patch(
                        facecolor="purple",
                        alpha=0.4,
                        label="Parallel",
                    ),
                    Patch(
                        facecolor="white",
                        edgecolor="gray",
                        alpha=0.4,
                        label="Perpendicular",
                    ),
                ],
                loc="upper right",
                fontsize=11,
            )
            fig.suptitle(
                f"Anisotropy-sector review for "
                f"{pair['pair_id']}\n"
                f"{sample_display_name(first_scan)}: "
                f"{sample_description(first_scan)}\n"
                f"Energy={energies[energy_index]:g} eV; "
                f"purple=parallel, white=perpendicular",
                fontsize=16,
            )

            show_named_figure(fig, "parallel-perpendicular-sector-overlay-review")
            plt.close(fig)


@single_window_api('aggregate_results')
def plot_aggregate_anisotropy_comparison(
    scans,
    aggregate_results,
    anisotropy_limit=0.05,
    difference_limit=0.0005,
):
    """Compare three aggregate anisotropy methods."""
    method_specs = [
        (
            "method_1_global_intensity_ratio",
            "Method 1c: global intensity ratio",
        ),
        (
            "method_2_pointwise_anisotropy",
            "Method 1a: pointwise anisotropy",
        ),
        (
            "method_3_sector_anisotropy_mean",
            "Method 1b: sector anisotropy mean",
        ),
    ]
    first_scan = next(iter(scans.values()))

    for mode, results in aggregate_results.items():
        methods = {
            key: results[key]
            for key, _ in method_specs
        }
        differences = [
            (
                methods[method_specs[0][0]]
                - methods[method_specs[1][0]],
                "Method 1c − Method 1a",
            ),
            (
                methods[method_specs[1][0]]
                - methods[method_specs[2][0]],
                "Method 1a − Method 1b",
            ),
            (
                methods[method_specs[0][0]]
                - methods[method_specs[2][0]],
                "Method 1c − Method 1b",
            ),
        ]

        with plt.style.context("dark_background"):
            fig, axes = plt.subplots(
                2,
                3,
                figsize=(18, 10),
                constrained_layout=True,
            )

            for axis, (key, title) in zip(
                axes[0],
                method_specs,
            ):
                data = methods[key]
                image = axis.pcolormesh(
                    data["q"],
                    data["energy"],
                    data,
                    shading="auto",
                    cmap="coolwarm",
                    vmin=-anisotropy_limit,
                    vmax=anisotropy_limit,
                )
                axis.set_title(title)
                axis.set_xlabel("q (Å⁻¹)")
                axis.set_ylabel("Energy (eV)")
                fig.colorbar(
                    image,
                    ax=axis,
                    shrink=0.8,
                    label="Anisotropy",
                )

            for axis, (data, title) in zip(
                axes[1],
                differences,
            ):
                image = axis.pcolormesh(
                    data["q"],
                    data["energy"],
                    data,
                    shading="auto",
                    cmap="coolwarm",
                    vmin=-difference_limit,
                    vmax=difference_limit,
                )
                axis.set_title(title)
                axis.set_xlabel("q (Å⁻¹)")
                axis.set_ylabel("Energy (eV)")
                fig.colorbar(
                    image,
                    ax=axis,
                    shrink=0.8,
                    label="Anisotropy difference",
                )

            fig.suptitle(
                f"Aggregate anisotropy comparison: "
                f"{mode.replace('_', ' ')}\n"
                f"{sample_display_name(first_scan)}: "
                f"{sample_description(first_scan)}",
                fontsize=16,
            )

            show_named_figure(fig, "aggregate-anisotropy-comparison")
            plt.close(fig)


def symmetric_anisotropy_limits(vmax):
    """Validate a display-only A limit and return (-vmax, vmax)."""
    if (
        isinstance(vmax, (bool, np.bool_))
        or not isinstance(vmax, (int, float, np.integer, np.floating))
        or not np.isfinite(vmax)
        or vmax <= 0
    ):
        raise ValueError("Anisotropy VMAX must be a positive, finite number")
    vmax = float(vmax)
    return -vmax, vmax


@single_window_api('pointwise_results')
def plot_pointwise_anisotropy_review(
    scans,
    pointwise_results,
    processing,
    anisotropy_limit=0.15,
    difference_limit=0.15,
):

    """Review stitched pointwise anisotropy maps."""
    _, anisotropy_limit = symmetric_anisotropy_limits(anisotropy_limit)
    _, difference_limit = symmetric_anisotropy_limits(difference_limit)
    first_scan = next(iter(scans.values()))

    for mode, pair_results in pointwise_results.items():
        for pair_id, result in pair_results.items():
            pair_scan = next(
                record
                for record in scans.values()
                if record["integration"]["mask_pair_id"] == pair_id
            )
            native_chi = pair_scan["integration"]["clean"]["chi"].values

            energies = result["anisotropy"].energy.values
            energy_indices = review_energy_indices(
                pair_scan,
                processing,
                energies,
            )

            for energy_index in energy_indices:
                energy = float(energies[energy_index])
                parallel = result["parallel"].isel(
                    energy=energy_index
                )
                perpendicular = result[
                    "perpendicular"
                ].isel(energy=energy_index)
                difference = result["difference"].isel(
                    energy=energy_index
                )
                anisotropy = result["anisotropy"].isel(
                    energy=energy_index
                )

                intensity_values = np.concatenate([
                    parallel.values.ravel(),
                    perpendicular.values.ravel(),
                ])
                intensity_values = intensity_values[
                    np.isfinite(intensity_values)
                ]
                intensity_min, intensity_max = (
                    np.nanpercentile(
                        intensity_values,
                        [5, 95],
                    )
                )

                with plt.style.context("dark_background"):
                    fig, axes = plt.subplots(
                        1,
                        4,
                        figsize=(24, 6),
                        constrained_layout=True,
                    )

                    panels = [
                        (
                            parallel,
                            "Stitched parallel intensity",
                            "viridis",
                            intensity_min,
                            intensity_max,
                            "Normalized intensity",
                        ),
                        (
                            perpendicular,
                            "Stitched perpendicular intensity",
                            "viridis",
                            intensity_min,
                            intensity_max,
                            "Normalized intensity",
                        ),
                        (
                            difference,
                            "Parallel − perpendicular",
                            "coolwarm",
                            -difference_limit,
                            difference_limit,
                            "Intensity difference",
                        ),
                        (
                            anisotropy,
                            "Pointwise anisotropy",
                            "coolwarm",
                            -anisotropy_limit,
                            anisotropy_limit,
                            "Anisotropy",
                        ),
                    ]

                    for axis, (
                        data,
                        title,
                        cmap,
                        vmin,
                        vmax,
                        colorbar_label,
                    ) in zip(axes, panels):

                        # Restore missing rows only in this plotting copy.
                        # Exact reindexing adds NaNs, without interpolation.
                        if not np.all(np.isin(data["chi"].values, native_chi)):
                            raise ValueError(
                                f"{pair_id}: plotted chi coordinates "
                                "do not match the original integration grid"
                            )

                        plot_data = data.transpose("chi", "q").reindex(
                            chi=native_chi
                        )
                        plot_cmap = plt.get_cmap(cmap).copy()
                        plot_cmap.set_bad((0, 0, 0, 0))

                        image = axis.pcolormesh(
                            plot_data["q"],
                            plot_data["chi"],
                            plot_data,
                            shading="auto",
                            cmap=plot_cmap,
                            vmin=vmin,
                            vmax=vmax,
                        )
                        axis.set_ylim(-180, 180)
                        axis.set_title(title)
                        axis.set_xlabel("q (Å⁻¹)")
                        axis.set_ylabel("chi (degrees)")
                        fig.colorbar(
                            image,
                            ax=axis,
                            shrink=0.8,
                            label=colorbar_label,
                        )

                    fig.suptitle(
                        f"Pointwise anisotropy review\n"
                        f"{pair_id}; "
                        f"{mode.replace('_', ' ')}; "
                        f"Energy={float(energy):g} eV\n"
                        f"{sample_display_name(first_scan)}: "
                        f"{sample_description(first_scan)}",
                        fontsize=15,
                    )

                    show_named_figure(fig, "pointwise-anisotropy-map-and-input-review")
                    plt.close(fig)


@single_window_api('pointwise_results', 'averaged_results')
def plot_chi_averaged_pointwise_review(
    scans,
    pointwise_results,
    averaged_results,
    processing,
    anisotropy_limit=0.15,
):
    """Verify and review chi-averaged pointwise anisotropy per pair."""
    _, anisotropy_limit = symmetric_anisotropy_limits(anisotropy_limit)
    for mode, pair_results in averaged_results.items():
        for pair_id, result in pair_results.items():
            scan_record = next(
                record for record in scans.values()
                if record["integration"]["mask_pair_id"] == pair_id
            )
            source = pointwise_results[mode][pair_id]["anisotropy"]
            source = source.transpose("energy", "chi", "q")
            mean = result["anisotropy"].transpose("energy", "q")
            count = result["valid_chi_count"].transpose("energy", "q")

            for coordinate in ("energy", "q"):
                for product in (mean, count):
                    np.testing.assert_array_equal(
                        product[coordinate].values,
                        source[coordinate].values,
                    )

            # Independent check: sum pointwise A, then divide by its count.
            raw = source.values
            valid = ~np.isnan(raw)
            reference_count = valid.sum(axis=1)
            total = np.sum(raw, axis=1, where=valid)
            reference = np.divide(
                total,
                reference_count,
                out=np.full(total.shape, np.nan, dtype=float),
                where=reference_count > 0,
            )
            np.testing.assert_allclose(
                mean.values, reference,
                rtol=1e-12, atol=1e-12, equal_nan=True,
            )
            np.testing.assert_array_equal(count.values, reference_count)
            print(
                f"{mode}/{pair_id}: mean and contributing chi counts "
                "match the original pointwise values"
            )

            energy_indices = review_energy_indices(
                scan_record, processing, mean.energy.values,
            )

            with plt.style.context("dark_background"):
                fig, axes = plt.subplots(
                    1, 3, figsize=(20, 5), constrained_layout=True,
                )
                image = axes[0].pcolormesh(
                    mean.q.values, mean.energy.values, mean.values,
                    shading="auto", cmap="coolwarm",
                    vmin=-anisotropy_limit, vmax=anisotropy_limit,
                )
                axes[0].set_title("Mean pointwise A: all energies")
                axes[0].set_ylabel("Energy (eV)")
                fig.colorbar(image, ax=axes[0], label="Mean pointwise A")

                for index in energy_indices:
                    energy = float(mean.energy.values[index])
                    line, = axes[1].plot(
                        mean.q.values, mean.values[index],
                        label=f"{energy:g} eV",
                    )
                    axes[1].plot(
                        mean.q.values, reference[index],
                        color=line.get_color(), linestyle=":", linewidth=2,
                    )
                    axes[2].plot(
                        count.q.values, count.values[index],
                        color=line.get_color(), label=f"{energy:g} eV",
                    )

                axes[1].axhline(
                    0, color="gray", linestyle=":", linewidth=0.8,
                )
                axes[1].set_title(
                    "Solid: result; dotted: independent mean"
                )
                axes[1].set_ylabel("Mean pointwise A")
                axes[1].legend()

                axes[2].set_title("Contributing angular bins")
                axes[2].set_ylabel("Number of non-NaN chi bins")
                axes[2].set_ylim(0, source.sizes["chi"] * 1.05)
                axes[2].legend()

                for axis in axes:
                    axis.set_xlabel("q (Å⁻¹)")

                fig.suptitle(
                    f"Method 1a: Mean pointwise anisotropy\n"
                    f"{pair_id}; {mode.replace('_', ' ')}",
                )
                show_named_figure(fig, "chi-averaged-pointwise-anisotropy-maps")
                plt.close(fig)


@single_window_api('sector_anisotropy_results', 'averaged_results')
def plot_sector_averaged_anisotropy_review(
    scans,
    sector_anisotropy_results,
    averaged_results,
    processing,
):
    """Verify the sector mean and review its contributing sectors."""
    for mode, pair_results in averaged_results.items():
        for pair_id, result in pair_results.items():
            scan_record = next(
                record for record in scans.values()
                if record["integration"]["mask_pair_id"] == pair_id
            )
            stack = result["sector_anisotropy"].transpose(
                "energy", "sector", "q",
            )
            mean = result["anisotropy"].transpose("energy", "q")
            count = result["valid_sector_count"].transpose("energy", "q")
            source_sectors = {
                sector_id: sector
                for sector_id, sector in sector_anisotropy_results[mode].items()
                if sector["pair_id"] == pair_id
            }
            if set(stack.sector.values) != set(source_sectors):
                raise ValueError(f"{mode}/{pair_id}: sector IDs do not match")

            for coordinate in ("energy", "q"):
                for product in (mean, count):
                    np.testing.assert_array_equal(
                        product[coordinate].values, stack[coordinate].values,
                    )
                for sector in source_sectors.values():
                    np.testing.assert_array_equal(
                        sector["anisotropy"][coordinate].values,
                        stack[coordinate].values,
                    )

            raw = np.stack(
                [
                    source_sectors[sector_id]["anisotropy"]
                    .transpose("energy", "q").values
                    for sector_id in stack.sector.values
                ],
                axis=1,
            )
            np.testing.assert_allclose(
                stack.values, raw, rtol=1e-12, atol=1e-12, equal_nan=True,
            )
            valid = ~np.isnan(raw)
            reference_count = valid.sum(axis=1)
            total = np.sum(raw, axis=1, where=valid)
            reference = np.divide(
                total, reference_count,
                out=np.full(total.shape, np.nan, dtype=float),
                where=reference_count > 0,
            )
            np.testing.assert_allclose(
                mean.values, reference,
                rtol=1e-12, atol=1e-12, equal_nan=True,
            )
            np.testing.assert_array_equal(count.values, reference_count)
            print(
                f"{mode}/{pair_id}: sector values, mean, and counts "
                "match the original sector results"
            )

            energy_indices = review_energy_indices(
                scan_record, processing, mean.energy.values,
            )
            with plt.style.context("dark_background"):
                fig, axes = plt.subplots(
                    len(energy_indices), 2,
                    figsize=(15, 4.5 * len(energy_indices)),
                    squeeze=False, constrained_layout=True,
                )
                for row, index in enumerate(energy_indices):
                    energy = float(mean.energy.values[index])
                    curve_axis, count_axis = axes[row]

                    for sector_index in range(stack.sizes["sector"]):
                        curve_axis.plot(
                            stack.q.values, stack.values[index, sector_index],
                            label=str(stack.sector_label.values[sector_index]),
                            alpha=0.75,
                        )
                    curve_axis.plot(
                        mean.q.values, mean.values[index],
                        color="white", linewidth=2.5, label="Sector mean",
                    )
                    curve_axis.axhline(
                        0, color="gray", linestyle=":", linewidth=0.8,
                    )
                    curve_axis.set_title(f"Sector anisotropies: {energy:g} eV")
                    curve_axis.set_ylabel("Anisotropy")
                    curve_axis.legend()

                    count_axis.step(
                        count.q.values, count.values[index], where="mid",
                    )
                    count_axis.set_title(f"Contributing sectors: {energy:g} eV")
                    count_axis.set_ylabel("Number of non-NaN sectors")
                    count_axis.set_ylim(-0.1, stack.sizes["sector"] + 0.2)
                    count_axis.set_yticks(range(stack.sizes["sector"] + 1))

                    for axis in (curve_axis, count_axis):
                        axis.set_xlabel("q (Å⁻¹)")

                fig.suptitle(
                    f"Method 1b: Mean sector anisotropy\n"
                    f"{pair_id}; {mode.replace('_', ' ')}",
                )
                show_named_figure(fig, "sector-averaged-anisotropy-maps")
                plt.close(fig)


@single_window_api('pointwise_results', 'global_results')
def plot_global_intensity_ratio_review(
    scans,
    pointwise_results,
    global_results,
    processing,
):
    """Verify and review the global intensity-ratio calculation."""
    for mode, pair_results in global_results.items():
        for pair_id, result in pair_results.items():
            scan_record = next(
                record for record in scans.values()
                if record["integration"]["mask_pair_id"] == pair_id
            )
            source = pointwise_results[mode][pair_id]
            parallel = source["parallel"].transpose("energy", "chi", "q")
            perpendicular = source["perpendicular"].transpose("energy", "chi", "q")
            pooled_parallel = result["parallel_intensity"].transpose("energy", "q")
            pooled_perpendicular = result["perpendicular_intensity"].transpose("energy", "q")
            global_a = result["anisotropy"].transpose("energy", "q")
            count = result["valid_chi_count"].transpose("energy", "q")

            for coordinate in ("energy", "chi", "q"):
                np.testing.assert_array_equal(
                    parallel[coordinate].values, perpendicular[coordinate].values,
                )
            for coordinate in ("energy", "q"):
                for product in (
                    pooled_parallel, pooled_perpendicular, global_a,
                    count,
                ):
                    np.testing.assert_array_equal(
                        product[coordinate].values, parallel[coordinate].values,
                    )

            p = parallel.values
            s = perpendicular.values
            valid = np.isfinite(p) & np.isfinite(s)
            reference_count = valid.sum(axis=1)
            references = []
            for raw in (p, s):
                total = np.sum(raw, axis=1, where=valid)
                references.append(np.divide(
                    total, reference_count,
                    out=np.full(total.shape, np.nan, dtype=float),
                    where=reference_count > 0,
                ))
            p_reference, s_reference = references
            denominator = p_reference + s_reference
            a_reference = np.divide(
                p_reference - s_reference, denominator,
                out=np.full(denominator.shape, np.nan, dtype=float),
                where=denominator != 0,
            )
            for product, reference in zip(
                (pooled_parallel, pooled_perpendicular, global_a),
                (p_reference, s_reference, a_reference),
            ):
                np.testing.assert_allclose(
                    product.values, reference,
                    rtol=1e-12, atol=1e-12, equal_nan=True,
                )
            np.testing.assert_array_equal(count.values, reference_count)
            print(
                f"{mode}/{pair_id}: pooled intensities, global ratio, "
                "and counts match the original stitched intensities"
            )

            energy_indices = review_energy_indices(
                scan_record, processing, global_a.energy.values,
            )
            with plt.style.context("dark_background"):
                fig, axes = plt.subplots(
                    len(energy_indices), 3,
                    figsize=(20, 4.5 * len(energy_indices)),
                    squeeze=False, constrained_layout=True,
                )
                for row, index in enumerate(energy_indices):
                    energy = float(global_a.energy.values[index])
                    intensity_axis, anisotropy_axis, count_axis = axes[row]

                    intensity_axis.plot(
                        global_a.q.values, pooled_parallel.values[index],
                        label="Pooled parallel",
                    )
                    intensity_axis.plot(
                        global_a.q.values, pooled_perpendicular.values[index],
                        label="Pooled perpendicular",
                    )
                    intensity_axis.set_ylabel("Mean normalized intensity")
                    intensity_axis.set_title(f"Pooled intensities: {energy:g} eV")
                    intensity_axis.legend()

                    line, = anisotropy_axis.plot(
                        global_a.q.values, global_a.values[index],
                        label="Global intensity ratio",
                    )
                    anisotropy_axis.plot(
                        global_a.q.values, a_reference[index],
                        color=line.get_color(), linestyle=":", linewidth=2,
                        label="Independent reference",
                    )
                    anisotropy_axis.axhline(
                        0, color="gray", linestyle=":", linewidth=0.8,
                    )
                    anisotropy_axis.set_ylabel("Anisotropy")
                    anisotropy_axis.set_title(f"Global anisotropy: {energy:g} eV")
                    anisotropy_axis.legend()

                    count_axis.step(
                        count.q.values, count.values[index], where="mid",
                    )
                    count_axis.set_ylabel("Jointly finite chi bins")
                    count_axis.set_title(f"Contributing bins: {energy:g} eV")
                    count_axis.set_ylim(-0.1, parallel.sizes["chi"] * 1.05)

                    for axis in axes[row]:
                        axis.set_xlabel("q (Å⁻¹)")

                fig.suptitle(
                    f"Method 1c: Global intensity-ratio anisotropy\n"
                    f"{pair_id}; {mode.replace('_', ' ')}",
                )
                show_named_figure(fig, "global-intensity-ratio-anisotropy-maps")
                plt.close(fig)


@single_window_api('pointwise_averaged_results', 'sector_averaged_results', 'global_results')
def plot_anisotropy_method_comparison(
    scans,
    pointwise_averaged_results,
    sector_averaged_results,
    global_results,
    processing,
    *, delongchamp_results=None,
):
    """Compare measured methods; DeLongchamp is never ring normalized again."""
    methods = [
        ("1a: Mean pointwise A", pointwise_averaged_results),
        ("1b: Mean sector A", sector_averaged_results),
        ("1c: Global intensity ratio", global_results),
    ]
    if delongchamp_results is not None:
        for pair_id, result in delongchamp_results.items():
            if (result.attrs.get("source_product") != "integration.clean"
                    or result.attrs.get("aggregation_method") != "delongchamp_cross_ratio"
                    or result.attrs.get("q_cap_applied") is not True
                    or set(result["anisotropy"].dims) != {"energy", "q"}):
                raise ValueError(f"{pair_id}: use measured DeLongchamp A from clean intensities")
        # This adapter only selects the same result for each comparison mode;
        # it does not apply full/half-ring normalization to the cross ratio.
        methods.append(("2: DeLongchamp cross ratio (no ring normalization)",
                        {mode: delongchamp_results for mode in global_results}))

    for mode, pair_results in global_results.items():
        for label, results in methods:
            if mode not in results or set(results[mode]) != set(pair_results):
                raise ValueError(f"{label}: pair IDs do not match for {mode}")

        for pair_id in pair_results:
            scan_record = next(
                record for record in scans.values()
                if record["integration"]["mask_pair_id"] == pair_id
            )
            curves = [
                (label, results[mode][pair_id]["anisotropy"].transpose("energy", "q"))
                for label, results in methods
            ]
            reference = pair_results[pair_id]["anisotropy"].transpose("energy", "q")

            for _, values in curves:
                for coordinate in ("energy", "q"):
                    np.testing.assert_array_equal(
                        values[coordinate].values, reference[coordinate].values,
                    )

            energy_indices = review_energy_indices(
                scan_record, processing, reference.energy.values,
            )
            with plt.style.context("dark_background"):
                fig, axes = plt.subplots(
                    1, len(energy_indices),
                    figsize=(7 * len(energy_indices), 5),
                    squeeze=False, constrained_layout=True,
                )
                for axis, index in zip(axes[0], energy_indices):
                    energy = float(reference.energy.values[index])
                    for label, values in curves:
                        axis.plot(
                            values.q.values, values.values[index], label=label,
                        )
                    axis.axhline(
                        0, color="gray", linestyle=":", linewidth=0.8,
                    )
                    axis.set_title(f"Energy={energy:g} eV")
                    axis.set_xlabel("q (Å⁻¹)")
                    axis.set_ylabel("Anisotropy")
                    axis.legend()

                fig.suptitle(
                    f"Comparison of anisotropy methods\n"
                    f"{pair_id}; {mode.replace('_', ' ')}"
                    + (" for methods 1–3; DeLongchamp has no ring normalization"
                       if delongchamp_results is not None else ""),
                )
                show_named_figure(fig, "anisotropy-estimator-comparison")
                plt.close(fig)


@single_window_api()
def plot_ring_mean_intensity_review(scans, processing, vmin=None, vmax=None):
    """Verify and plot flux-corrected full- and half-ring mean intensities."""
    from rsoxs_unified_workup.normalization import select_chi_region

    modes = ring_modes()
    positive_minima, positive_maxima = [], []

    for polarization, record in scans.items():
        result = record["intensity"]
        source = record["flux_correction"]["flux_corrected"].transpose(
            "energy", "chi", "q"
        )
        q_cap = record["integration"]["q_cap"]

        for mode in modes:
            mean = result[f"{mode}_mean"].transpose("energy", "q")
            count = result[f"{mode}_valid_chi_count"].transpose("energy", "q")
            for coordinate in ("energy", "q"):
                for product in (mean, count):
                    np.testing.assert_array_equal(
                        product[coordinate].values, source[coordinate].values
                    )
            np.testing.assert_array_equal(q_cap.energy.values, source.energy.values)

            region = source
            if mode == "ring":
                from rsoxs_unified_workup.ring_window import select_window
                region = select_window(source, processing)
            if mode == "half_ring":
                region = select_chi_region(
                    source, result["half_ring_center_degrees"],
                    result["half_ring_halfwidth_degrees"],
                )

            # Check one energy at a time to avoid another large image stack.
            for index in range(source.sizes["energy"]):
                raw = region.isel(energy=index).values
                valid = np.isfinite(raw) & (
                    source.q.values <= float(q_cap.isel(energy=index).item())
                )
                expected_count = valid.sum(axis=0)
                total = np.sum(raw, axis=0, where=valid)
                expected_mean = np.divide(
                    total, expected_count,
                    out=np.full(total.shape, np.nan, dtype=float),
                    where=expected_count > 0,
                )
                np.testing.assert_array_equal(count.values[index], expected_count)
                np.testing.assert_allclose(
                    mean.values[index], expected_mean,
                    rtol=1e-12, atol=1e-12, equal_nan=True,
                )

            positive = mean.values[np.isfinite(mean.values) & (mean.values > 0)]
            if positive.size:
                positive_minima.append(float(positive.min()))
                positive_maxima.append(float(positive.max()))

        print(f"{polarization}°: ring means and contributing counts verified")

    if not positive_minima:
        raise ValueError("No positive ring-mean intensities are available for log plots")
    vmin = min(positive_minima) if vmin is None else float(vmin)
    if vmax is None:
        vmax = max(positive_maxima)
        if vmax == vmin:
            vmax = vmin * 10
    vmax = float(vmax)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or not 0 < vmin < vmax:
        raise ValueError("Log-plot limits must satisfy 0 < vmin < vmax")

    norm = LogNorm(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("gray", alpha=0.25)

    for polarization, record in scans.items():
        result = record["intensity"]
        indices = review_energy_indices(
            record, processing, result["ring_mean" if window_active() else "full_ring_mean"].energy.values
        )

        with plt.style.context("dark_background"):
            fig, axes = plt.subplots(
                len(modes), 2, figsize=(15, 5 * len(modes)), squeeze=False, constrained_layout=True
            )
            for column, mode in enumerate(modes):
                values = result[f"{mode}_mean"].transpose("energy", "q")
                raw = values.values
                displayed = np.where(np.isfinite(raw) & (raw > 0), raw, np.nan)
                omitted = int(np.sum(np.isfinite(raw) & (raw <= 0)))
                print(f"{polarization}°/{mode}: {omitted} nonpositive means omitted from log plots")

                image = axes[column, 0].pcolormesh(
                    values.q.values, values.energy.values, displayed,
                    shading="auto", cmap=cmap, norm=norm,
                )
                title = mode.replace("_", " ").title()
                axes[column, 0].set_title(f"{title}: all energies")
                axes[column, 0].set_ylabel("Energy (eV)")

                for index in indices:
                    axes[column, 1].plot(
                        values.q.values, displayed[index],
                        label=f"{float(values.energy.values[index]):g} eV",
                    )
                axes[column, 1].set_title(f"{title}: selected energies")
                axes[column, 1].set_yscale("log")
                axes[column, 1].set_ylim(vmin, vmax)
                axes[column, 1].set_ylabel("Mean intensity / Au mesh current")
                axes[column, 1].legend()

            for axis in axes.flat:
                axis.set_xlabel("q (Å⁻¹)")
            fig.colorbar(
                image, ax=list(axes[:, 0]),
                label="Mean intensity / Au mesh current",
            )
            fig.suptitle(
                f"Flux-corrected ring-mean intensity: polarization={polarization}°\n"
                f"Scan {record['scan_id']}: {sample_display_name(record)}\n"
                "Q capped; no ring normalization; logarithmic display"
            )
            show_named_figure(fig, "flux-corrected-ring-mean-intensity-review")
            plt.close(fig)


@single_window_api('fit_results')
def plot_angular_anisotropy_fit_review(
    fit_results,
    normalization_mode="half_ring",
):
    """Review one angular fit per pair, with measured points and residuals."""
    if normalization_mode not in fit_results:
        raise ValueError(f"No angular fits exist for {normalization_mode}")

    for pair_id, result in fit_results[normalization_mode].items():
        observed = result["observed"]
        fitted = result["fitted"]
        residual = result["residual"]
        used = result["fit_mask"].values
        coefficients = result["coefficients"]
        chi = observed.chi.values

        for array in (fitted, residual, result["fit_mask"]):
            np.testing.assert_array_equal(array.chi.values, chi)
        np.testing.assert_array_equal(used, np.isfinite(observed.values))
        if int(used.sum()) != result["valid_chi_count"]:
            raise ValueError("The angular fit's finite-bin count is inconsistent")

        def evaluate(angles):
            phase = 2 * np.pi * np.asarray(angles) / result["period_degrees"]
            values = np.full(phase.shape, float(coefficients.sel(term="offset").item()))
            for harmonic in range(1, result["harmonics"] + 1):
                values += (
                    float(coefficients.sel(term=f"cos_{harmonic}").item())
                    * np.cos(harmonic * phase)
                    + float(coefficients.sel(term=f"sin_{harmonic}").item())
                    * np.sin(harmonic * phase)
                )
            return values

        np.testing.assert_allclose(
            fitted.values, evaluate(chi), rtol=1e-12, atol=1e-12,
        )
        np.testing.assert_allclose(
            residual.values[used],
            observed.values[used] - fitted.values[used],
            rtol=1e-12, atol=1e-12,
        )
        np.testing.assert_allclose(
            result["rmse"], np.sqrt(np.mean(residual.values[used] ** 2)),
            rtol=1e-12, atol=1e-12,
        )
        curve = result["model_curve"]
        np.testing.assert_allclose(
            curve.values, evaluate(curve.chi_model.values),
            rtol=1e-12, atol=1e-12,
        )
        parameter_text = ""
        model_label = "Fourier model (also predicts across gaps)"
        if result["harmonics"] == 1:
            parameters = result.get("sinusoid_parameters")
            if parameters is None:
                raise ValueError(
                    "The sinusoid parameters are missing. "
                    "Reload angular_fit and rerun the angular-fitting calculation."
                )
            offset = parameters["offset"]
            amplitude = parameters["amplitude"]
            phase_shift = parameters["phase_shift_degrees"]
            np.testing.assert_allclose(
                offset, coefficients.sel(term="offset").item(),
                rtol=1e-12, atol=1e-12,
            )
            np.testing.assert_allclose(
                amplitude,
                np.hypot(
                    coefficients.sel(term="cos_1").item(),
                    coefficients.sel(term="sin_1").item(),
                ),
                rtol=1e-12, atol=1e-12,
            )
            if parameters["phase_defined"]:
                if not 0 <= phase_shift < result["period_degrees"]:
                    raise ValueError("The fitted phase shift is outside its period")
                reconstructed = offset + amplitude * np.cos(
                    2 * np.pi * (chi - phase_shift) / result["period_degrees"]
                )
                np.testing.assert_allclose(
                    reconstructed, fitted.values, rtol=1e-12, atol=1e-12,
                )
                phase_text = f"{phase_shift:.6g}° (modulo {result['period_degrees']:g}°)"
            else:
                if amplitude > parameters["phase_zero_amplitude_threshold"]:
                    raise ValueError("The fitted phase-defined flag is inconsistent")
                phase_text = "undefined: fitted amplitude is numerically zero"
            print(f"\n{normalization_mode}/{pair_id}")
            print(f"  Fixed period: {result['period_degrees']:g}°; single sinusoid")
            print(f"  Fitted offset: {offset:.8g}")
            print(f"  Fitted amplitude: {amplitude:.8g}")
            print(f"  Fitted phase shift: {phase_text}")
            print(f"  RMSE: {result['rmse']:.6g}; R²: {result['r_squared']:.6g}")
            parameter_text = (
                f"\nOffset={offset:.5g}; amplitude={amplitude:.5g}; "
                f"phase shift={phase_text}"
            )
            model_label = "Fitted sinusoid (also predicts across gaps)"
        print(f"{normalization_mode}/{pair_id}: model and residual checks passed")

        with plt.style.context("dark_background"):
            fig, axes = plt.subplots(
                2, 1, figsize=(12, 8), sharex=True,
                gridspec_kw={"height_ratios": [3, 1]},
                constrained_layout=True,
            )
            axes[0].scatter(
                chi[used], observed.values[used],
                s=14, color="white",
                label=f"Measured A: mean of {result['q_bins']} q bins",
            )
            axes[0].plot(
                curve.chi_model.values, curve.values,
                color="orange", linewidth=2,
                label=model_label,
            )
            axes[0].set_ylabel("Pointwise anisotropy A")
            axes[0].legend()

            axes[1].scatter(
                chi[used], residual.values[used], s=14, color="cyan",
            )
            axes[1].axhline(0, color="gray", linestyle=":", linewidth=1)
            axes[1].set_ylabel("Data − fit")
            axes[1].set_xlabel("Chi (degrees)")
            axes[1].set_xlim(-180, 180)
            axes[1].set_xticks(np.arange(-180, 181, 45))

            fig.suptitle(
                f"Angular anisotropy fit: {pair_id}\n"
                f"{normalization_mode.replace('_', ' ')} normalization; "
                f"E={result['selected_energy_ev']:g} eV; "
                f"q center={result['selected_q']:.8g} Å⁻¹\n"
                f"Mean over {result['q_bins']} q bins; "
                f"q-bin centers={result['selected_q_values'][0]:.8g} to "
                f"{result['selected_q_values'][-1]:.8g} Å⁻¹\n"
                f"Fixed period={result['period_degrees']:g}°; "
                f"harmonics={result['harmonics']}; "
                f"finite bins={result['valid_chi_count']}; "
                f"RMSE={result['rmse']:.4g}; R²={result['r_squared']:.4g}"
                f"{parameter_text}"
            )
            show_named_figure(fig, "angular-sinusoid-fit-review")
            plt.close(fig)


@single_window_api('comparisons')
def plot_angular_model_comparison_review(
    comparisons,
    normalization_mode="half_ring",
    top_n=5,
):
    """Print candidate rankings and review the lowest-BIC model per pair."""
    if normalization_mode not in comparisons:
        raise ValueError(f"No angular comparisons exist for {normalization_mode}")
    if isinstance(top_n, bool) or not isinstance(top_n, (int, np.integer)) or top_n < 1:
        raise ValueError("top_n must be a positive integer")

    for pair_id, comparison in comparisons[normalization_mode].items():
        result = comparison["best_fit"]
        observed = result["observed"]
        chi = np.asarray(observed.chi.values, dtype=float)
        used = result["fit_mask"].values
        coefficients = result["coefficients"]
        curve = result["model_curve"]

        np.testing.assert_array_equal(used, np.isfinite(observed.values))
        for array in (result["fitted"], result["residual"], result["fit_mask"]):
            np.testing.assert_array_equal(array.chi.values, chi)

        def evaluate(angles):
            angles = np.asarray(angles, dtype=float)
            values = np.full(
                angles.shape, float(coefficients.sel(term="offset").item())
            )
            if result["harmonics"] > 0:
                phase = 2 * np.pi * angles / result["period_degrees"]
                for harmonic in range(1, result["harmonics"] + 1):
                    values += (
                        float(coefficients.sel(term=f"cos_{harmonic}").item())
                        * np.cos(harmonic * phase)
                        + float(coefficients.sel(term=f"sin_{harmonic}").item())
                        * np.sin(harmonic * phase)
                    )
            return values

        np.testing.assert_allclose(
            result["fitted"].values, evaluate(chi), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            curve.values, evaluate(curve.chi_model.values), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            result["residual"].values[used],
            observed.values[used] - result["fitted"].values[used],
            rtol=1e-12, atol=1e-12,
        )
        np.testing.assert_allclose(
            result["rmse"],
            np.sqrt(np.mean(result["residual"].values[used] ** 2)),
            rtol=1e-12, atol=1e-12,
        )

        print(f"\n{normalization_mode}/{pair_id}")
        print("  Lower BIC is preferred; delta BIC is relative to the best model.")
        print(f"  {'Model':<23} {'Params':>6} {'RMSE':>11} {'R2':>9} {'BIC':>12} {'Delta BIC':>10}")
        for row in comparison["ranking"][:int(top_n)]:
            print(
                f"  {row['model_name']:<23} {row['parameter_count']:>6d} "
                f"{row['rmse']:>11.5g} {row['r_squared']:>9.4g} "
                f"{row['bic']:>12.3f} {row['delta_bic']:>10.3f}"
            )
        print(
            f"  Best: {result['model_name']}; "
            f"BIC improvement over constant={result['delta_bic_vs_constant']:.3f}; "
            f"runner-up gap={result['runner_up_delta_bic']:.3f}"
        )
        if result["harmonics"] == 0:
            print("  No tested periodic model is preferred over the constant baseline.")
        if comparison["failed_models"]:
            print(f"  Skipped {len(comparison['failed_models'])} unidentifiable models.")

        with plt.style.context("dark_background"):
            fig, axes = plt.subplots(
                2, 1, figsize=(12, 8), sharex=True,
                gridspec_kw={"height_ratios": [3, 1]},
                constrained_layout=True,
            )
            axes[0].scatter(
                chi[used], observed.values[used], s=14, color="white",
                label=f"Measured A: mean of {result['q_bins']} q bins",
            )
            axes[0].plot(
                curve.chi_model.values, curve.values,
                color="orange", linewidth=2,
                label=f"Lowest BIC: {result['model_name']} (predicts across gaps)",
            )
            axes[0].set_ylabel("Pointwise anisotropy A")
            axes[0].legend()

            axes[1].scatter(
                chi[used], result["residual"].values[used], s=14, color="cyan",
            )
            axes[1].axhline(0, color="gray", linestyle=":", linewidth=1)
            axes[1].set_ylabel("Data - fit")
            axes[1].set_xlabel("Chi (degrees)")
            axes[1].set_xlim(-180, 180)
            axes[1].set_xticks(np.arange(-180, 181, 45))

            fig.suptitle(
                f"Angular model comparison: {pair_id}\n"
                f"{normalization_mode.replace('_', ' ')} normalization; "
                f"E={result['selected_energy_ev']:g} eV; "
                f"mean of {result['q_bins']} q bins\n"
                f"q-bin centers={result['selected_q_values'][0]:.8g} to "
                f"{result['selected_q_values'][-1]:.8g} Å⁻¹\n"
                f"Best tested model: {result['model_name']}; "
                f"R2={result['r_squared']:.4g}; RMSE={result['rmse']:.4g}; "
                f"BIC improvement over constant={result['delta_bic_vs_constant']:.2f}"
            )
            show_named_figure(fig, "angular-model-comparison-review")
            plt.close(fig)


@single_window_api('reference_fits')
def plot_angular_anisotropy_input_review(
    configuration,
    scans,
    reference_fits,
    normalization_mode="half_ring",
):
    """Review fixed-polarization inputs and verify the fitted stitched profile."""
    import xarray as xr
    from rsoxs_unified_workup.anisotropy import (
        NORMALIZATION_MODES,
        assign_parallel_perpendicular,
        pair_polarizations,
    )
    from rsoxs_unified_workup.normalization import select_chi_region

    if normalization_mode not in NORMALIZATION_MODES:
        raise ValueError(f"Unknown normalization mode: {normalization_mode}")
    if normalization_mode not in reference_fits:
        raise ValueError(f"No angular profiles exist for {normalization_mode}")

    normalization_key = NORMALIZATION_MODES[normalization_mode]
    settings = configuration["processing"]["angular_anisotropy_fit"]
    pairs = {
        pair["pair_id"]: pair for pair in configuration["polarization_pairs"]
    }

    for pair_id, reference in reference_fits[normalization_mode].items():
        if pair_id not in pairs:
            raise ValueError(f"{pair_id} is not in the current configuration")
        if (
            reference["requested_energy_ev"] != settings["energy_ev"]
            or reference["requested_q"] != settings["q_value"]
            or reference["q_bins"] != settings.get("q_bins", 1)
        ):
            raise ValueError(
                "Angular profiles do not match the current TOML. "
                "Rerun the angular-fitting calculation cell first."
            )

        pol_1, pol_2 = pair_polarizations(configuration, pairs[pair_id])
        first = scans[pol_1]["normalization"][normalization_key]
        second = scans[pol_2]["normalization"][normalization_key]
        first, second = xr.align(first, second, join="exact", copy=False)
        native_chi = first.chi.values
        energy = reference["selected_energy_ev"]
        q_values = np.asarray(reference["selected_q_values"], dtype=float)
        selected_chi = reference["observed"].chi.values

        for pol in (pol_1, pol_2):
            cap = float(
                scans[pol]["integration"]["q_cap"].sel(energy=energy).item()
            )
            if not np.isfinite(cap) or np.max(q_values) > cap:
                raise ValueError(f"The selected q window exceeds the q cap for {pol}°")

        first = first.sel(energy=energy, q=q_values, chi=selected_chi)
        second = second.sel(energy=energy, q=q_values, chi=selected_chi)
        denominator = first + second
        fixed_ratio = (first - second) / denominator.where(denominator != 0)
        complete = (
            np.isfinite(first).all("q")
            & np.isfinite(second).all("q")
            & np.isfinite(fixed_ratio).all("q")
        )

        # Average pointwise ratios, not the ratio of q-averaged intensities.
        fixed_mean = fixed_ratio.where(np.isfinite(fixed_ratio)).mean(
            "q", skipna=False,
        ).where(complete)
        first_mean = first.mean("q", skipna=False).where(complete)
        second_mean = second.mean("q", skipna=False).where(complete)

        signs = xr.DataArray(
            np.full(selected_chi.shape, np.nan),
            dims=("chi",), coords={"chi": selected_chi},
        )
        for sector in configuration["anisotropy_sectors"]:
            if sector["pair_id"] != pair_id:
                continue
            patch = select_chi_region(
                signs,
                center_degrees=sector["chi_center_deg"],
                halfwidth_degrees=sector["chi_halfwidth_deg"],
            )
            selected = np.isin(selected_chi, patch.chi.values)
            if np.any(np.isfinite(signs.values[selected])):
                raise ValueError("Overlapping sectors in the current configuration")
            parallel_pol, _ = assign_parallel_perpendicular(
                sector["chi_center_deg"], pol_1, pol_2,
            )
            signs.values[selected] = 1 if parallel_pol == pol_1 else -1

        if not np.all(np.isfinite(signs.values)):
            raise ValueError(
                "Current sectors do not cover the saved angular profile. "
                "Recalculate pointwise anisotropy and angular fits."
            )
        reconstructed = fixed_mean * signs
        saved = reference["observed"]
        np.testing.assert_allclose(
            reconstructed.values, saved.values,
            rtol=1e-10, atol=1e-12, equal_nan=True,
            err_msg=(
                "The current normalized inputs and sector assignments do not "
                "reproduce the fitted profile. Recalculate the downstream results."
            ),
        )
        np.testing.assert_array_equal(
            complete.values, np.isfinite(saved.values),
        )

        # Reindex display copies only, so lines never bridge omitted chi bins.
        first_plot = first_mean.reindex(chi=native_chi)
        second_plot = second_mean.reindex(chi=native_chi)
        fixed_plot = fixed_mean.reindex(chi=native_chi)
        saved_plot = saved.reindex(chi=native_chi)

        print(f"\n{normalization_mode}/{pair_id}")
        print(
            f"  E={energy:g} eV; {reference['q_bins']} q bins: "
            f"{q_values[0]:.8g} to {q_values[-1]:.8g} Å⁻¹ (bin centers)"
        )
        print(
            f"  Fixed pol labels: numerator I({pol_1}°) - I({pol_2}°); "
            f"complete chi bins={int(complete.sum().item())}"
        )
        print("  Sector sign changes reproduce the fitted stitched A: PASS")

        with plt.style.context("dark_background"):
            fig, axes = plt.subplots(
                2, 1, figsize=(12, 9), sharex=True,
                constrained_layout=True,
            )
            axes[0].plot(
                native_chi, first_plot.values,
                color="cyan", marker=".", markersize=3, linewidth=0.7,
                label=f"{pol_1}° normalized intensity: mean over q",
            )
            axes[0].plot(
                native_chi, second_plot.values,
                color="magenta", marker=".", markersize=3, linewidth=0.7,
                label=f"{pol_2}° normalized intensity: mean over q",
            )
            axes[0].set_ylabel("Normalized intensity")
            axes[0].legend()

            axes[1].plot(
                native_chi, fixed_plot.values,
                color="cyan", marker=".", markersize=3, linewidth=0.7,
                label=f"Fixed labels: mean_q[(I{pol_1} - I{pol_2})/(I{pol_1} + I{pol_2})]",
            )
            axes[1].plot(
                native_chi, saved_plot.values,
                color="orange", marker=".", markersize=3, linewidth=0.7,
                label="Existing stitched A: pol roles change by sector",
            )
            axes[1].axhline(0, color="gray", linestyle=":", linewidth=1)
            axes[1].set_ylabel("Anisotropy")
            axes[1].set_xlabel("Chi (degrees)")
            axes[1].set_xlim(-180, 180)
            axes[1].set_xticks(np.arange(-180, 181, 45))
            axes[1].legend()

            fig.suptitle(
                f"Angular inputs and sector stitching: {pair_id}\n"
                f"{normalization_mode.replace('_', ' ')} normalization; "
                f"E={energy:g} eV; mean of {reference['q_bins']} q bins\n"
                f"q-bin centers={q_values[0]:.8g} to {q_values[-1]:.8g} Å⁻¹; "
                "same complete chi support for all traces"
            )
            show_named_figure(fig, "angular-fit-input-and-sector-stitching-review")
            plt.close(fig)


@single_window_api('waveform_fits')
def plot_angular_waveform_comparison_review(
    waveform_fits,
    normalization_mode="half_ring",
):
    """Review the fixed-90-degree sinusoid and triangle on identical bins."""
    import xarray as xr

    if normalization_mode not in waveform_fits:
        raise ValueError(f"No waveform fits exist for {normalization_mode}")
    colors = {"sinusoid": "orange", "triangle": "magenta"}

    for pair_id, comparison in waveform_fits[normalization_mode].items():
        sinusoid = comparison["sinusoid"]
        triangle = comparison["triangle"]
        observed = sinusoid["observed"]
        chi = np.asarray(observed.chi.values, dtype=float)
        used = np.isfinite(observed.values)
        xr.testing.assert_identical(observed, triangle["observed"])
        for key in (
            "selected_energy_ev", "selected_q", "q_bins",
            "selected_q_values", "pair_q_cap",
        ):
            if sinusoid[key] != triangle[key]:
                raise ValueError(f"The waveforms have different {key}")

        for name, result in (("sinusoid", sinusoid), ("triangle", triangle)):
            if result["period_degrees"] != 90.0 or result["parameter_count"] != 3:
                raise ValueError("Use fixed-90-degree, three-parameter waveform fits")
            if result.get("q_cap_applied") is not True:
                raise ValueError("Use q-capped angular profiles")
            for array in (result["fitted"], result["residual"], result["fit_mask"]):
                np.testing.assert_array_equal(array.chi.values, chi)
            np.testing.assert_array_equal(result["fit_mask"].values, used)
            if result["valid_chi_count"] != int(used.sum()):
                raise ValueError("The waveform finite-bin count is inconsistent")

            parameters = result[f"{name}_parameters"]
            offset, amplitude = parameters["offset"], parameters["amplitude"]
            phase = parameters["phase_shift_degrees"]
            if amplitude < 0:
                raise ValueError("Waveform amplitudes must be nonnegative")
            if parameters["phase_defined"] and not 0 <= phase < 90:
                raise ValueError("Phase shifts must be in [0, 90) degrees")

            def evaluate(angles):
                angles = np.asarray(angles, dtype=float)
                if name == "sinusoid":
                    coefficients = result["coefficients"]
                    return (
                        coefficients.sel(term="offset").item()
                        + coefficients.sel(term="cos_1").item() * np.cos(2 * np.pi * angles / 90)
                        + coefficients.sel(term="sin_1").item() * np.sin(2 * np.pi * angles / 90)
                    )
                model_phase = phase if parameters["phase_defined"] else 0.0
                distance = (angles - model_phase + 45.0) % 90.0 - 45.0
                return offset + amplitude * (1.0 - 4.0 * np.abs(distance) / 90.0)

            np.testing.assert_allclose(
                result["fitted"].values, evaluate(chi), rtol=1e-12, atol=1e-12,
            )
            if name == "sinusoid" and parameters["phase_defined"]:
                np.testing.assert_allclose(
                    offset + amplitude * np.cos(2 * np.pi * (chi - phase) / 90),
                    result["fitted"].values, rtol=1e-12, atol=1e-12,
                )
            curve = result["model_curve"]
            np.testing.assert_allclose(
                curve.values, evaluate(curve.chi_model.values), rtol=1e-12, atol=1e-12,
            )
            errors = observed.values[used] - result["fitted"].values[used]
            np.testing.assert_allclose(
                result["residual"].values[used], errors, rtol=1e-12, atol=1e-12,
            )
            if np.isfinite(result["residual"].values[~used]).any():
                raise ValueError("Missing measured bins must not enter residuals")
            np.testing.assert_allclose(
                result["rmse"], np.sqrt(np.mean(errors ** 2)), rtol=1e-12, atol=1e-12,
            )
            np.testing.assert_allclose(
                result["residual_sum_of_squares"], np.sum(errors ** 2),
                rtol=1e-12, atol=1e-12,
            )

        minimum_bic = min(sinusoid["bic"], triangle["bic"])
        print(f"\n{normalization_mode}/{pair_id}")
        print(
            f"  E={sinusoid['selected_energy_ev']:g} eV; "
            f"{sinusoid['q_bins']} q bins: "
            f"{sinusoid['selected_q_values'][0]:.8g} to "
            f"{sinusoid['selected_q_values'][-1]:.8g} Å⁻¹"
        )
        print(f"  Both: period=90°; three fitted parameters; {int(used.sum())} identical finite chi bins")
        print("  Model          Offset    Amplitude   Phase (deg)        RMSE       R²    Delta BIC")
        for name, result in (("sinusoid", sinusoid), ("triangle", triangle)):
            parameters = result[f"{name}_parameters"]
            phase_text = (
                f"{parameters['phase_shift_degrees']:.5g}"
                if parameters["phase_defined"] else "undefined"
            )
            print(
                f"  {name:<9} {parameters['offset']:11.5g} "
                f"{parameters['amplitude']:12.5g} {phase_text:>13} "
                f"{result['rmse']:11.5g} {result['r_squared']:8.4g} "
                f"{result['bic'] - minimum_bic:12.3f}"
            )
        print("  Phase is the location of a maximum, modulo 90°. Amplitude is half the fitted peak-to-peak range.")
        print("  Smaller RMSE/Delta BIC is preferred; angular correlation limits statistical interpretation.")
        print("  Waveform reconstruction, common-bin, and residual checks passed.")

        with plt.style.context("dark_background"):
            fig, axes = plt.subplots(
                3, 1, figsize=(12, 9), sharex=True,
                gridspec_kw={"height_ratios": [3, 1, 1]},
                constrained_layout=True,
            )
            axes[0].scatter(chi[used], observed.values[used], s=14, color="white", label="Measured A")
            for index, (name, result) in enumerate((("sinusoid", sinusoid), ("triangle", triangle)), start=1):
                curve = result["model_curve"]
                axes[0].plot(
                    curve.chi_model.values, curve.values, color=colors[name],
                    linewidth=2, label=f"90° {name}: RMSE={result['rmse']:.4g}",
                )
                axes[index].scatter(
                    chi[used], result["residual"].values[used], s=14, color=colors[name],
                )
                axes[index].axhline(0, color="gray", linestyle=":", linewidth=1)
                axes[index].set_ylabel(f"{name.capitalize()}\ndata − fit")

            residual_values = np.concatenate((
                sinusoid["residual"].values[used], triangle["residual"].values[used],
            ))
            extent = max(float(np.max(np.abs(residual_values))), np.finfo(float).eps)
            for axis in axes[1:]:
                axis.set_ylim(-1.1 * extent, 1.1 * extent)
            axes[0].set_ylabel("Sector-relative pointwise A")
            axes[0].legend()
            axes[-1].set_xlabel("Chi (degrees)")
            axes[-1].set_xlim(-180, 180)
            axes[-1].set_xticks(np.arange(-180, 181, 45))
            fig.suptitle(
                f"Fixed-90° sinusoid versus triangle: {pair_id}\n"
                f"{normalization_mode.replace('_', ' ')} normalization; "
                f"E={sinusoid['selected_energy_ev']:g} eV; mean of {sinusoid['q_bins']} q bins\n"
                f"q-bin centers={sinusoid['selected_q_values'][0]:.8g} to "
                f"{sinusoid['selected_q_values'][-1]:.8g} Å⁻¹; "
                f"{int(used.sum())} common finite chi bins\n"
                "Offset, amplitude, and phase fitted for each shape; curves predict across gaps only"
            )
            show_named_figure(fig, "angular-sinusoid-versus-triangle-review")
            plt.close(fig)


@single_window_api('map_results', 'slice_fits')
def plot_angular_anisotropy_map_review(
    map_results,
    normalization_mode="half_ring",
    slice_fits=None,
    amplitude_percentile=99.0,
    offset_percentile=99.0,
    *,
    energy_range_ev=None,
    energy_markers_ev=None,
):
    """Review maps with shared, display-only percentile color limits.

    Amplitude spans zero to its requested percentile. Offset spans the
    negative and positive requested percentile of its absolute magnitude.
    Percentiles pool finite values across pairs in the selected normalization
    mode. Set either percentile to 100 for full-range colors. Values outside
    the limits retain their fitted values and use endpoint colors; no values
    are removed, refitted, or filled.

    energy_range_ev=(lower, upper) restricts the display to measured energy
    centers in that inclusive range, using shared color limits calculated
    within the selected range. None keeps the original full-energy review.
    energy_markers_ev draws dotted horizontal lines because energy is on the
    vertical axis. Markers outside the displayed energy range are omitted.
    The source maps and selected-slice checks remain unchanged.
    """
    def positive_energy(value):
        return (
            not isinstance(value, (bool, np.bool_))
            and isinstance(value, (int, float, np.integer, np.floating))
            and np.isfinite(value)
            and value > 0
        )

    if energy_range_ev is not None:
        if (
            not isinstance(energy_range_ev, (tuple, list, np.ndarray))
            or np.ndim(energy_range_ev) != 1
            or len(energy_range_ev) != 2
            or not all(positive_energy(value) for value in energy_range_ev)
            or energy_range_ev[0] >= energy_range_ev[1]
        ):
            raise ValueError("energy_range_ev must be two positive, finite energies (lower < upper), or None")
        energy_range_ev = tuple(float(value) for value in energy_range_ev)
    if energy_markers_ev is None:
        energy_markers_ev = ()
    if (
        not isinstance(energy_markers_ev, (tuple, list, np.ndarray))
        or np.ndim(energy_markers_ev) != 1
        or not all(positive_energy(value) for value in energy_markers_ev)
    ):
        raise ValueError("energy_markers_ev must be a list of positive, finite energies, or None")
    energy_markers_ev = tuple(dict.fromkeys(float(value) for value in energy_markers_ev))
    for name, percentile in (
        ("amplitude_percentile", amplitude_percentile),
        ("offset_percentile", offset_percentile),
    ):
        if (
            isinstance(percentile, (bool, np.bool_))
            or not isinstance(percentile, (int, float, np.integer, np.floating))
            or not np.isfinite(percentile)
            or not 0 < percentile <= 100
        ):
            raise ValueError(f"{name} must be a finite number greater than 0 and at most 100")
    if normalization_mode not in map_results or not map_results[normalization_mode]:
        raise ValueError(f"No angular parameter maps exist for {normalization_mode}")
    pairs = map_results[normalization_mode]
    required = (
        "offset", "amplitude", "phase_shift_degrees", "cos_coefficient",
        "sin_coefficient", "rmse", "r_squared", "valid_chi_count",
        "fit_status", "fit_success", "phase_defined", "window_eligible",
    )
    for pair_id, dataset in pairs.items():
        if dataset.attrs.get("period_degrees") != 90 or dataset.attrs.get("q_cap_applied") is not True:
            raise ValueError("Use fixed-90-degree, q-capped angular parameter maps")
        for field in required:
            if dataset[field].dims != ("energy", "q"):
                raise ValueError(f"{pair_id}/{field}: expected energy and q dimensions")
        success = dataset.fit_success.values
        np.testing.assert_array_equal(success, dataset.fit_status.values == 0)
        if np.any(success & ~dataset.window_eligible.values):
            raise ValueError("A successful fit lies outside an eligible q window")
        cap = dataset.pair_q_cap.values[:, None]
        window_upper = dataset.q_window_upper.values[None, :]
        if np.any(success & ~(window_upper <= cap)):
            raise ValueError("A fitted q window exceeds its pair q cap")
        if np.any(success & (dataset.valid_chi_count.values <= 3)):
            raise ValueError("A successful fit has insufficient chi bins")
        for field in ("offset", "amplitude", "rmse", "cos_coefficient", "sin_coefficient"):
            if np.isfinite(dataset[field].values[~success]).any():
                raise ValueError(f"{pair_id}/{field}: failed fits must remain NaN")
            if not np.isfinite(dataset[field].values[success]).all():
                raise ValueError(f"{pair_id}/{field}: successful fits must be finite")
        np.testing.assert_allclose(
            dataset.amplitude.values[success],
            np.hypot(dataset.cos_coefficient.values[success], dataset.sin_coefficient.values[success]),
            rtol=1e-12, atol=1e-12,
        )
        defined = dataset.phase_defined.values
        np.testing.assert_array_equal(defined, np.isfinite(dataset.phase_shift_degrees.values))
        if np.any(defined & ~success):
            raise ValueError("Phase is marked defined for a failed fit")
        phase = dataset.phase_shift_degrees.values[defined]
        if np.any((phase < 0) | (phase >= 90)):
            raise ValueError("Defined phases must be in [0, 90) degrees")
        expected_phase = (
            np.arctan2(dataset.sin_coefficient.values[defined], dataset.cos_coefficient.values[defined])
            * 90 / (2 * np.pi)
        ) % 90
        phase_error = (phase - expected_phase + 45) % 90 - 45
        np.testing.assert_allclose(phase_error, 0, rtol=0, atol=1e-10)

        if slice_fits is not None:
            references = slice_fits[normalization_mode][pair_id]
            if isinstance(references, dict):
                references = [references]
            for reference in references:
                if dataset.attrs["q_bins"] != reference["q_bins"]:
                    raise ValueError("The map and selected-slice fits use different q averaging")
                point = dataset.sel(energy=reference["selected_energy_ev"], q=reference["selected_q"])
                if not point.fit_success.item():
                    raise ValueError("The selected-slice reference is not fitted in the map")
                parameters = reference["sinusoid_parameters"]
                for field in ("offset", "amplitude"):
                    np.testing.assert_allclose(point[field].item(), parameters[field], rtol=1e-10, atol=1e-12)
                for field in ("rmse", "r_squared"):
                    np.testing.assert_allclose(point[field].item(), reference[field], rtol=1e-10, atol=1e-12, equal_nan=True)
                if point.valid_chi_count.item() != reference["valid_chi_count"]:
                    raise ValueError("The map and selected slice have different angular coverage")
                if point.phase_defined.item() != parameters["phase_defined"]:
                    raise ValueError("The map and selected slice disagree about phase being defined")
                if parameters["phase_defined"]:
                    error = (point.phase_shift_degrees.item() - parameters["phase_shift_degrees"] + 45) % 90 - 45
                    np.testing.assert_allclose(error, 0, rtol=0, atol=1e-8)
                print(f"{normalization_mode}/{pair_id}: selected-slice parameters, coverage, and errors match the map")

    # Validate original maps/references above, even when a reference energy
    # falls outside the requested display window. Never change the fit data.
    if energy_range_ev is not None:
        lower, upper = energy_range_ev
        selected_pairs = {}
        for pair_id, dataset in pairs.items():
            energies = dataset.energy.values
            selected = np.flatnonzero((energies >= lower) & (energies <= upper))
            if not selected.size:
                raise ValueError(
                    f"{pair_id}: no measured energy bins in {lower:g}–{upper:g} eV; "
                    f"available energy range is {float(np.min(energies)):g}–{float(np.max(energies)):g} eV"
                )
            selected_pairs[pair_id] = dataset.isel(energy=selected)
        pairs = selected_pairs
        print(f"\nDisplay energy window: {lower:g}–{upper:g} eV (inclusive measured bin centers)")

    def finite_max(field, absolute=False):
        maximum = 0.0
        for dataset in pairs.values():
            values = dataset[field].values
            values = values[np.isfinite(values)]
            if values.size:
                maximum = max(maximum, float(np.max(np.abs(values) if absolute else values)))
        return maximum if maximum > 0 else 1.0

    def percentile_limit(field, percentile, absolute=False):
        finite = []
        for dataset in pairs.values():
            values = dataset[field].values
            values = values[np.isfinite(values)]
            if values.size:
                finite.append(np.abs(values) if absolute else values)
        if not finite:
            return 1.0
        values = np.concatenate(finite)
        limit = float(np.percentile(values, percentile))
        # Keep a nonzero color interval when the requested quantile is zero.
        # Use the smallest positive value, or a neutral fallback for all zeros.
        if limit <= 0:
            positive = values[values > 0]
            limit = float(positive.min()) if positive.size else 1.0
        return limit

    amplitude_max = percentile_limit("amplitude", amplitude_percentile)
    offset_max = percentile_limit("offset", offset_percentile, absolute=True)
    rmse_max = finite_max("rmse")
    count_max = max(dataset.attrs["source_chi_bin_count"] for dataset in pairs.values())
    print(f"\nShared display limits across {normalization_mode} pairs:")
    print(f"  Amplitude: 0 to {amplitude_max:.6g} (percentile {amplitude_percentile:g})")
    print(f"  Offset: {-offset_max:.6g} to {offset_max:.6g} (absolute-value percentile {offset_percentile:g})")
    print("  Color saturation changes the display only; all fitted values and missing bins are unchanged.")
    panels = (
        ("amplitude", "Fitted amplitude", "viridis", 0, amplitude_max),
        ("offset", "Fitted offset", "coolwarm", -offset_max, offset_max),
        ("phase_shift_degrees", "Phase shift (degrees, modulo 90°)", "twilight", 0, 90),
        ("rmse", "RMSE", "magma", 0, rmse_max),
        ("r_squared", "R² (fraction of angular variation explained)", "viridis", 0, 1),
        ("valid_chi_count", "Contributing chi bins", "viridis", 0, count_max),
    )
    for pair_id, original in pairs.items():
        dataset = original.sortby("energy")
        successful = int(dataset.fit_success.sum().item())
        defined_count = int(dataset.phase_defined.sum().item())
        print(f"\n{normalization_mode}/{pair_id}: {successful:,} fitted points; {defined_count:,} numerically defined phases")
        if energy_range_ev is not None:
            print(
                f"  Showing {dataset.sizes['energy']} measured energies: "
                f"{float(dataset.energy.min()):g}–{float(dataset.energy.max()):g} eV; no refitting"
            )
        marker_bounds = energy_range_ev or (
            float(dataset.energy.min()), float(dataset.energy.max())
        )
        visible_markers = [
            energy for energy in energy_markers_ev
            if marker_bounds[0] <= energy <= marker_bounds[1]
        ]
        omitted_markers = [energy for energy in energy_markers_ev if energy not in visible_markers]
        if omitted_markers:
            print(f"  Energy markers outside the displayed range omitted: {omitted_markers}")
        print("  Phase is not an uncertainty estimate. Interpret weak-amplitude/low-R² phases cautiously.")
        print("  Blank parameter pixels were not fitted, or phase was numerically undefined; no gaps are filled.")
        with plt.style.context("dark_background"):
            fig, axes = plt.subplots(2, 3, figsize=(19, 10), constrained_layout=True)
            for axis, (field, title, cmap, vmin, vmax) in zip(axes.flat, panels):
                values = dataset[field]
                if field == "valid_chi_count":
                    values = values.where(dataset.window_eligible)
                image = axis.pcolormesh(
                    dataset.q.values, dataset.energy.values,
                    np.ma.masked_invalid(values.values), shading="nearest",
                    cmap=cmap, vmin=vmin, vmax=vmax,
                )
                axis.set_title(title)
                axis.set_xlabel("q (Å⁻¹)")
                axis.set_ylabel("Energy (eV)")
                for energy in visible_markers:
                    axis.axhline(
                        energy, color="white", linestyle=":", linewidth=1,
                        label=f"{energy:g} eV", zorder=3,
                    )
                if visible_markers:
                    axis.legend(loc="upper right", fontsize=8)
                if energy_range_ev is not None:
                    axis.set_ylim(*energy_range_ev)
                extend = "neither"
                if field in ("amplitude", "offset"):
                    finite = values.values[np.isfinite(values.values)]
                    below = int(np.count_nonzero(finite < vmin))
                    above = int(np.count_nonzero(finite > vmax))
                    if below and above:
                        extend = "both"
                    elif below:
                        extend = "min"
                    elif above:
                        extend = "max"
                    print(f"  {field}: {below:,} bins below and {above:,} above the color limits (of {finite.size:,} finite bins)")
                colorbar = fig.colorbar(image, ax=axis, extend=extend)
                if field == "amplitude":
                    colorbar.set_label(f"Display limit: P{amplitude_percentile:g}")
                elif field == "offset":
                    colorbar.set_label(f"Display limits: ±P{offset_percentile:g}(|offset|)")
                if field == "phase_shift_degrees":
                    colorbar.set_ticks([0, 22.5, 45, 67.5, 90])
            window_description = (
                f"Display energy window: {energy_range_ev[0]:g}–{energy_range_ev[1]:g} eV\n"
                if energy_range_ev is not None else ""
            )
            fig.suptitle(
                f"Fixed-90° sinusoid parameter maps: {pair_id}\n"
                f"{normalization_mode.replace('_', ' ')} normalization; "
                f"centered mean over {dataset.attrs['q_bins']} q bins; native pair grid\n"
                f"{window_description}"
                "Fit-quality maps accompany the parameters; phase colors are circular"
            )
            show_named_figure(fig, "angular-sinusoid-parameter-and-quality-maps")
            plt.close(fig)


@single_window_api('summary_results')
def plot_pointwise_energy_diagnostics(
    summary_results, normalization_mode="half_ring", energy_markers_ev=None,
    *, delongchamp_summary_results=None, energy_range_ev=None,
):
    """Three independent rows per method: primary A(E), companion, q coverage.

    One figure per pair. DeLongchamp has no chi-resolved companion; that
    panel is explanatory text, not a duplicate or synthetic data curve.
    energy_range_ev changes display only, with y scales based on visible
    measured energies; the original full-energy summaries remain untouched.
    """
    pairs = summary_results[normalization_mode]
    if delongchamp_summary_results is not None and set(pairs) != set(delongchamp_summary_results):
        raise ValueError("Pointwise and DeLongchamp diagnostics require matching polarization pairs")
    markers = np.asarray([] if energy_markers_ev is None else energy_markers_ev, dtype=float)
    if markers.ndim != 1 or not np.isfinite(markers).all():
        raise ValueError("Energy markers must be a finite one-dimensional list")
    if energy_range_ev is not None:
        bounds = np.asarray(energy_range_ev, dtype=float)
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or not bounds[0] < bounds[1]:
            raise ValueError("Energy range must be two finite increasing bounds")
        energy_range_ev = tuple(bounds)
        markers = markers[(markers >= bounds[0]) & (markers <= bounds[1])]
    panels = []
    shared_settings = ("q_range_requested", "q_range_selected", "selected_q_bin_count",
                       "q_reduction", "absolute_q_values", "require_complete_q_range")
    for pair_id, original in pairs.items():
        dataset = original.sortby("energy")
        if dataset.attrs.get("periodic_fit_used") is not False:
            raise ValueError("Energy diagnostics must come directly from pointwise data, not periodic fits")
        other = None
        if delongchamp_summary_results is not None:
            other = delongchamp_summary_results[pair_id].sortby("energy")
            if (other.attrs.get("periodic_fit_used") is not False
                    or other.attrs.get("source_product") != "delongchamp_anisotropy.anisotropy"):
                raise ValueError("DeLongchamp energy diagnostics must use its measured A, not fits")
            for key in shared_settings:
                if not np.array_equal(dataset.attrs[key], other.attrs[key]):
                    raise ValueError(f"{pair_id}: both methods must share {key}; rerun the summary calculation cell")
            if not all(np.array_equal(dataset[dim], other[dim]) for dim in ("energy", "q")):
                raise ValueError(f"{pair_id}: diagnostic native energy/q grids differ; no interpolation")
        panels.append((pair_id, dataset, other))

    for pair_id, dataset, other in panels:
        # Select only for plotting: no new q reduction or source mutation.
        if energy_range_ev is not None:
            def display_window(source):
                if source is None:
                    return None
                return source.isel(energy=np.flatnonzero(
                    (source.energy.values >= energy_range_ev[0])
                    & (source.energy.values <= energy_range_ev[1])))
            dataset, other = display_window(dataset), display_window(other)
        reduction = dataset.attrs["q_reduction"]
        main_label = "|χ-mean A|" if dataset.attrs["absolute_q_values"] else "χ-mean A"
        with plt.style.context("dark_background"):
            # No shared axes: each diagnostic gets its own readable scale.
            fig, axes = plt.subplots(3, 2, figsize=(24, 10), squeeze=False, constrained_layout=True)
            axes[0, 0].plot(dataset.energy, dataset.q_reduced_chi_mean, marker=".")
            axes[0, 0].set(title=f"Pointwise ({normalization_mode})\n{reduction} over q of {main_label}",
                           ylabel="Data-derived anisotropy summary")
            axes[1, 0].plot(dataset.energy, dataset.q_reduced_mean_abs, marker=".", color="tab:orange")
            axes[1, 0].set(title=f"{reduction} over q of χ-mean |A| (companion)",
                           ylabel="Data-derived anisotropy summary")
            axes[1, 1].set_axis_off()
            axes[1, 1].text(.5, .5, "No χ-resolved companion\nDeLongchamp A is calculated after\naveraging the wedge intensities.",
                            transform=axes[1, 1].transAxes, ha="center", va="center")
            active_axes = [axes[0, 0], axes[1, 0], axes[2, 0]]
            if other is not None:
                label = "|A|" if other.attrs["absolute_q_values"] else "A"
                axes[0, 1].plot(other.energy, other.q_reduced_anisotropy, marker=".")
                axes[0, 1].set(title=f"DeLongchamp (cross ratio; no ring normalization)\n{reduction} over q of {label}",
                               ylabel="Data-derived anisotropy summary")
                active_axes.extend([axes[0, 1], axes[2, 1]])
            else:
                for axis in (axes[0, 1], axes[2, 1]):
                    axis.set_axis_off()
                    axis.text(.5, .5, "DeLongchamp not calculated\nRun its method cell, then the summary cell.",
                              transform=axis.transAxes, ha="center", va="center")
            for column, source in ((0, dataset), (1, other)):
                if source is None:
                    continue
                axis = axes[2, column]
                axis.step(source.energy, source.valid_q_count, where="mid", label="Contributing q bins")
                axis.axhline(source.attrs["selected_q_bin_count"], color="gray", linestyle="--", label="Complete q window")
                axis.set(title="q-window coverage", ylabel="Contributing q bins")
                axis.legend(fontsize=8)
            for axis in active_axes:
                axis.set_xlabel("Energy (eV)")
                for energy in markers:
                    axis.axvline(energy, color="gray", linestyle=":", linewidth=1)
                if energy_range_ev is not None:
                    axis.set_xlim(*energy_range_ev)
                    if not dataset.sizes["energy"]:
                        axis.text(.5, .5, "No measured energies in this window",
                                  transform=axis.transAxes, ha="center", va="center")
            lower, upper = dataset.attrs["q_range_requested"]
            fig.suptitle(f"{pair_id}; shared q={lower:g}–{upper:g} Å⁻¹; {reduction}\n"
                         "Measured anisotropy only; no periodic fitting or smoothing")
            if not dataset.attrs["require_complete_q_range"]:
                print(f"{pair_id}: partial q windows allowed; coverage can differ between methods and energies.")
            show_named_figure(fig, "anisotropy-method-energy-diagnostics")
            plt.close(fig)


@single_window_api('pointwise_averaged_results', 'sector_averaged_results', 'global_results')
def plot_anisotropy_robustness_overview(
    pointwise_averaged_results, sector_averaged_results, global_results,
    normalization_mode="half_ring", energy_markers_ev=None, anisotropy_limit=0.15,
    *, delongchamp_results=None,
):
    """Compare all energies before fitting; different estimators need not agree exactly."""
    vmin, vmax = symmetric_anisotropy_limits(anisotropy_limit)
    methods = [("Mean pointwise A", pointwise_averaged_results),
               ("Mean sector A", sector_averaged_results),
               ("Global intensity-ratio A", global_results)]
    if delongchamp_results is not None:
        for pair_id, result in delongchamp_results.items():
            if (result.attrs.get("source_product") != "integration.clean"
                    or result.attrs.get("aggregation_method") != "delongchamp_cross_ratio"
                    or result.attrs.get("q_cap_applied") is not True
                    or set(result["anisotropy"].dims) != {"energy", "q"}):
                raise ValueError(f"{pair_id}: use measured DeLongchamp A from clean intensities")
        methods.append(("DeLongchamp cross ratio\nNo ring normalization",
                        {normalization_mode: delongchamp_results}))
    pairs = global_results[normalization_mode]
    for _, results in methods:
        if set(results[normalization_mode]) != set(pairs):
            raise ValueError("Robustness review requires matching polarization pairs")
    for pair_id in pairs:
        reference = pairs[pair_id]["anisotropy"].sortby("energy")
        with plt.style.context("dark_background"):
            fig, axes = plt.subplots(1, len(methods), figsize=(19 if len(methods) == 3 else 25, 6),
                                     sharey=True, constrained_layout=True)
            for axis, (label, results) in zip(axes, methods):
                values = results[normalization_mode][pair_id]["anisotropy"].sortby("energy").transpose("energy", "q")
                for coordinate in ("energy", "q"):
                    np.testing.assert_array_equal(values[coordinate], reference[coordinate])
                image = axis.pcolormesh(values.q, values.energy, np.ma.masked_invalid(values.values),
                                       shading="nearest", cmap="coolwarm", vmin=vmin, vmax=vmax)
                for energy in energy_markers_ev or []:
                    axis.axhline(energy, color="white", linestyle=":", linewidth=1)
                axis.set(xlabel="q (Å⁻¹)", ylabel="Energy (eV)", title=label)
            fig.colorbar(image, ax=axes.tolist(), label="Anisotropy", shrink=0.85)
            fig.suptitle(f"{pair_id}; {normalization_mode}"
                         + (" for methods 1–3; DeLongchamp unchanged" if delongchamp_results is not None else "") + "\n"
                         "Data-derived estimators: check features/coverage, not exact equality")
            show_named_figure(fig, "anisotropy-estimator-robustness-overview")
            plt.close(fig)


@single_window_api('pointwise_results', 'pointwise_averaged_results', 'sector_results', 'sector_averaged_results', 'global_results')
def refresh_selected_energy_reviews(
    configuration, scans, pointwise_results, pointwise_averaged_results,
    sector_results, sector_averaged_results, global_results,
    normalization_mode="half_ring", include_image_reviews=True,
    saturation_masks=None, anisotropy_limit=None,
):
    """Refresh plots only; an optional symmetric A limit overrides map defaults."""
    map_limits = {}
    sector_limits = {}
    if anisotropy_limit is not None:
        vmin, vmax = symmetric_anisotropy_limits(anisotropy_limit)
        map_limits = {"anisotropy_limit": vmax}
        sector_limits = {"vmin": vmin, "vmax": vmax}
    processing = configuration["processing"]
    if include_image_reviews:
        plot_raw_frames(scans, processing)
        if saturation_masks is None:
            raise ValueError("Supply the existing saturation_masks for image reviews")
        plot_saturation_overlays(scans, saturation_masks, processing)
        plot_final_masked_frames(scans, processing)
        for record in scans.values():
            plot_integration_review(record, processing)
            plot_dark_integration_review(record, processing)
        plot_normalization_review(scans, processing)
        plot_flux_correction_review(scans, processing)
    plot_ring_mean_intensity_review(scans, processing)
    plot_pointwise_anisotropy_review(scans, pointwise_results, processing, **map_limits)
    plot_chi_averaged_pointwise_review(scans, pointwise_results,
                                     {normalization_mode: pointwise_averaged_results[normalization_mode]}, processing,
                                     **map_limits)
    plot_sector_anisotropy_review(scans, {normalization_mode: sector_results[normalization_mode]}, **sector_limits)
    for energy in get_review_energies(processing):
        plot_anisotropy_sector_overlays(scans, configuration, sector_results, energy_value=energy)
    plot_sector_averaged_anisotropy_review(scans, sector_results,
                                         {normalization_mode: sector_averaged_results[normalization_mode]}, processing)
    plot_global_intensity_ratio_review(scans, pointwise_results,
                                      {normalization_mode: global_results[normalization_mode]}, processing)
    plot_anisotropy_method_comparison(scans, pointwise_averaged_results, sector_averaged_results,
                                     {normalization_mode: global_results[normalization_mode]}, processing)


@single_window_api('energy_reviews')
def plot_review_energy_waveforms(energy_reviews, normalization_mode="half_ring"):
    """One combined sinusoid/triangle review per requested energy and pair."""
    for pair_id, entries in energy_reviews[normalization_mode].items():
        for entry in entries:
            energy = entry["requested_energy_ev"]
            if entry["status"] != "fitted":
                print(f"{normalization_mode}/{pair_id}: {energy:g} eV NOT FITTED: {entry['reason']}")
                continue
            actual = entry["selected_energy_ev"]
            print(f"Requested {energy:g} eV -> selected measured {actual:g} eV")
            plot_angular_waveform_comparison_review(
                {normalization_mode: {pair_id: entry["comparison"]}}, normalization_mode=normalization_mode,
            )


def _delongchamp_detector_panels(results, scans, energy_ev):
    """Read recorded overlays and their source images; never reconstruct wedges."""
    from rsoxs_unified_workup.delongchamp import (
        validate_recorded_selection, _validate_overlay_sources, _detector_frame_and_geometry,
    )
    panels = {}
    for pair_id, result in results.items():
        validate_recorded_selection(result)
        if "overlay_energy_ev" not in result.attrs:
            raise ValueError("DeLongchamp detector masks were not recorded; recalculate with overlay_energy_ev")
        if energy_ev is not None and not np.isclose(float(energy_ev), result.attrs["overlay_requested_energy_ev"], rtol=0, atol=1e-6):
            raise ValueError("DeLongchamp overlay energy changed; rerun its calculation, not only its plot")
        _validate_overlay_sources(result, scans)
        members = []
        for source in result.attrs["source_provenance"]:
            pol = source["polarization_deg"]
            frame, geometry = _detector_frame_and_geometry(scans[pol], source, result.attrs["overlay_energy_ev"])
            members.append((pol, source["scan_id"], frame, geometry))
        panels[pair_id] = members
    return panels


def plot_delongchamp_review(
    results, *, anisotropy_limit=0.15, energy_markers_ev=(),
    energy_range_ev=None, scans=None, detector_energy_ev=None,
    detector_intensity_limits=(1e1, 1e6),
):
    """One three-column review per pair, using recorded calculation selections."""
    from matplotlib.lines import Line2D
    from rsoxs_unified_workup.delongchamp import validate_recorded_selection

    vmin, vmax = symmetric_anisotropy_limits(anisotropy_limit)
    if not results:
        raise ValueError("No DeLongchamp results to plot")
    markers = []
    for value in energy_markers_ev:
        if isinstance(value, (bool, np.bool_)) or not np.isfinite(float(value)):
            raise ValueError("DeLongchamp energy markers must be finite numbers")
        if float(value) not in markers:
            markers.append(float(value))
    if energy_range_ev is not None:
        bounds = np.asarray(energy_range_ev, dtype=float)
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or not bounds[0] < bounds[1]:
            raise ValueError("DeLongchamp energy range must be two finite increasing bounds")
        energy_range_ev = tuple(bounds)
    panels = []
    for pair_id, result in results.items():
        validate_recorded_selection(result)
        values = result["anisotropy"].transpose("energy", "q").sortby("energy")
        energy = np.asarray(values.energy.values, dtype=float)
        if not energy.size or not np.isfinite(energy).all():
            raise ValueError(f"{pair_id}: DeLongchamp map has no valid energy grid")
        if any(not energy.min() <= marker <= energy.max() for marker in markers):
            raise ValueError(f"{pair_id}: requested energy is outside the DeLongchamp map")
        panels.append((pair_id, result, values))
    detector_panels = None
    if scans is not None:
        limits = np.asarray(detector_intensity_limits, dtype=float)
        if limits.shape != (2,) or not np.isfinite(limits).all() or not 0 < limits[0] < limits[1]:
            raise ValueError("Detector intensity limits must be finite, positive and increasing")
        detector_panels = _delongchamp_detector_panels(results, scans, detector_energy_ev)
    elif detector_energy_ev is not None:
        raise ValueError("Supply scans to display DeLongchamp detector overlays")

    for pair_id, result, values in panels:
        with plt.style.context("dark_background"):
            if detector_panels is not None:
                fig = plt.figure(figsize=(21, 5.5), constrained_layout=True)
                grid = fig.add_gridspec(2, 3, width_ratios=(.65, 1.3, 1.3))
                detector_axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])]
                map_ax = fig.add_subplot(grid[:, 1])
                trace_ax = fig.add_subplot(grid[:, 2], sharex=map_ax)
                selected = result.attrs["overlay_energy_ev"]
                requested = result.attrs["overlay_requested_energy_ev"]
                for ax, (pol, scan_id, frame, geometry) in zip(detector_axes, detector_panels[pair_id]):
                    pixels = np.asarray(frame.values, dtype=float)
                    height, width = pixels.shape
                    extent = (-.5, width - .5, -.5, height - .5)
                    detector_image = ax.imshow(
                        np.ma.masked_where(~np.isfinite(pixels) | (pixels <= 0), pixels),
                        origin="lower", extent=extent, interpolation="nearest",
                        cmap="gray", norm=LogNorm(vmin=limits[0], vmax=limits[1]),
                    )
                    for axis, rgb, color in (("h", (0, 1, 1), "cyan"), ("v", (0, 1, 0), "lime")):
                        # Draw only masks recorded by the calculation. No Wedge construction.
                        mask = result[f"detector_{axis}_selection"].sel(polarization=pol).values
                        aperture = result[f"detector_{axis}_aperture"].sel(polarization=pol).values
                        rgba = np.zeros((*mask.shape, 4), dtype=float)
                        rgba[..., :3] = rgb
                        rgba[..., 3] = .28 * mask
                        ax.imshow(rgba, origin="lower", extent=extent, interpolation="nearest")
                        if aperture.any() and not aperture.all():
                            ax.contour(aperture, levels=[.5], colors=[color], linewidths=.8)
                    center = (geometry["beam_center_x"], geometry["beam_center_y"])
                    direction = np.deg2rad(pol)
                    arrow_length = .15 * min(height, width)
                    ax.annotate("", xy=(center[0] + arrow_length * np.cos(direction),
                                         center[1] + arrow_length * np.sin(direction)),
                                xytext=center, arrowprops={"arrowstyle": "->", "color": "yellow", "lw": 1.5})
                    energy_label = f"{selected:g} eV"
                    if not np.isclose(selected, requested, rtol=0, atol=1e-6):
                        energy_label += f" (requested {requested:g})"
                    ax.set(xlabel="Pixel x", ylabel="Pixel y",
                           title=f"Scan {scan_id}; pol={pol:g}°; {energy_label}")
                    ax.title.set_fontsize(9)
                    ax.set_xlim(-.5, width - .5)
                    ax.set_ylim(-.5, height - .5)
                    ax.set_aspect("equal")
                    ax.legend(handles=[
                        Patch(facecolor="lime", alpha=.4, label=result.attrs['v_wedge_label']),
                        Patch(facecolor="cyan", alpha=.4, label=result.attrs['h_wedge_label']),
                        Line2D([], [], color="yellow", linewidth=1.5,
                               label=f"$E$ pol={pol:g}°"),
                    ], fontsize=7, loc="lower right")
                fig.colorbar(detector_image, ax=detector_axes, label="Masked intensity (log)", shrink=.8)
            else:
                fig, axes = plt.subplots(1, 2, figsize=(18, 6), constrained_layout=True)
                map_ax, trace_ax = axes
                trace_ax.sharex(map_ax)
            image = map_ax.pcolormesh(
                values.q, values.energy, np.ma.masked_invalid(values.values),
                shading="auto", cmap="coolwarm", vmin=vmin, vmax=vmax,
            )
            for marker in markers:
                if energy_range_ev is None or energy_range_ev[0] <= marker <= energy_range_ev[1]:
                    map_ax.axhline(marker, color="white", linestyle=":", linewidth=1, label=f"{marker:g} eV")
            if energy_range_ev is not None:
                map_ax.set_ylim(*energy_range_ev)
                available = np.asarray(values.energy.values)
                if not np.any((available >= energy_range_ev[0]) & (available <= energy_range_ev[1])):
                    map_ax.text(.5, .5, "No measured energies in this window", transform=map_ax.transAxes, ha="center", va="center")
            if map_ax.lines:
                map_ax.legend(fontsize=8)
            plotted = set()
            for marker in markers:
                index = int(np.argmin(abs(values.energy.values - marker)))
                if index in plotted:
                    continue
                plotted.add(index)
                trace = values.isel(energy=index)
                selected = float(trace.energy.values)
                label = f"{selected:g} eV"
                if not np.isclose(selected, marker, rtol=0, atol=1e-6):
                    label += f" (requested {marker:g})"
                    print(f"{pair_id}: requested {marker:g} eV → selected {selected:g} eV")
                trace_ax.plot(trace.q, trace, linewidth=1.5, label=label)
            trace_ax.axhline(0, color="gray", linestyle=":", linewidth=.8)
            if plotted:
                trace_ax.legend(fontsize=8)
            else:
                trace_ax.text(.5, .5, "No review energies selected", transform=trace_ax.transAxes, ha="center", va="center")
            map_ax.set(xlabel="q (Å⁻¹)", ylabel="Energy (eV)", title="DeLongchamp A(E,q)")
            trace_ax.set(xlabel="q (Å⁻¹)", ylabel="DeLongchamp A", title="Selected-energy A(q)")
            fig.colorbar(image, ax=map_ax, label="DeLongchamp A", shrink=.85)
            fig.suptitle(f"DeLongchamp single-wedge cross ratio — {pair_id}\n"
                         "Measured intensities; opposite lobes excluded")
            show_named_figure(fig, f"delongchamp-single-wedge-review-{pair_id}")
            plt.close(fig)


@single_window_api('summary_results')
def plot_absolute_pointwise_energy_review(
    summary_results,
    *,
    normalization_mode="half_ring",
    statistic="mean",
    reference_level=None,
):
    """Plot a q-window magnitude summary and its coverage for each pair.

    The horizontal dotted line is a visual reference, not a significance
    threshold. With reference_level=None it is the median of the eligible
    curve, calculated separately for each pair. Missing energies stay blank.
    """
    fields = {"mean": "mean_abs_anisotropy", "sum": "sum_abs_anisotropy"}
    if statistic not in fields:
        raise ValueError("statistic must be 'mean' or 'sum'")
    pairs = summary_results.get(normalization_mode)
    if not pairs:
        raise ValueError(f"No q-window summaries for normalization_mode={normalization_mode!r}")
    if reference_level is not None:
        if isinstance(reference_level, (bool, np.bool_)):
            raise ValueError("reference_level must be a finite nonnegative number or None")
        reference_level = float(reference_level)
        if not np.isfinite(reference_level) or reference_level < 0:
            raise ValueError("reference_level must be a finite nonnegative number or None")

    for pair_id, original in pairs.items():
        dataset = original.sortby("energy")
        curve = dataset[fields[statistic]].transpose("energy")
        energies = curve.energy.values
        values = curve.values
        finite = np.isfinite(values)
        level = reference_level
        if level is None and np.any(finite):
            level = float(np.median(values[finite]))
        selected_count = int(dataset.attrs["selected_q_bin_count"])
        requested = dataset.attrs["q_range_requested"]
        actual = dataset.attrs["q_range_selected"]
        print(f"{normalization_mode}/{pair_id}: requested q={requested[0]:g} to {requested[1]:g} Å⁻¹")
        print(f"  Selected {selected_count} native q bins: {actual[0]:.8g} to {actual[1]:.8g} Å⁻¹")
        print(f"  {int(finite.sum())}/{finite.size} energies plotted; {int((~finite).sum())} missing/ineligible energies remain blank")
        if level is not None:
            above = finite & (values >= level)
            below = finite & (values < level)
            print(f"  Dotted reference={level:.6g}; {int(above.sum())} energies at/above, {int(below.sum())} below")
        else:
            print("  No eligible values: reduce the q range or check angular coverage and the q cap.")
        if not dataset.attrs["require_complete_q_range"]:
            print("  WARNING: partial q windows are allowed; changing coverage can affect comparisons.")

        with plt.style.context("dark_background"):
            fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
            axes[0].plot(energies, values, color="deepskyblue", label=f"{statistic.capitalize()} |A| summary")
            if level is not None:
                axes[0].axhline(
                    level, color="white", linestyle=":", linewidth=1,
                    label=f"Reference = {level:.5g}" + (" (median)" if reference_level is None else ""),
                )
                axes[0].scatter(energies[above], values[above], s=15, color="orange", label="At/above reference", zorder=3)
                axes[0].scatter(energies[below], values[below], s=15, color="deepskyblue", label="Below reference", zorder=3)
            axes[0].set_title("Absolute pointwise anisotropy versus energy")
            axes[0].set_xlabel("Energy (eV)")
            axes[0].set_ylabel(
                "Mean over q of chi-mean |A|" if statistic == "mean" else "Sum over q of chi-mean |A|"
            )
            axes[0].set_ylim(bottom=0)
            axes[0].legend(fontsize=8)

            axes[1].plot(energies, dataset.valid_q_count.values, marker=".", color="deepskyblue", label="q bins with angular support")
            axes[1].axhline(selected_count, color="white", linestyle=":", linewidth=1, label="Complete selected q window")
            axes[1].set_title("q-window coverage (q cap remains applied)")
            axes[1].set_xlabel("Energy (eV)")
            axes[1].set_ylabel("Number of contributing q bins")
            axes[1].set_ylim(0, selected_count * 1.1)
            axes[1].legend(fontsize=8)
            fig.suptitle(
                f"{pair_id}; {normalization_mode.replace('_', ' ')} normalization\n"
                f"Requested q={requested[0]:g}–{requested[1]:g} Å⁻¹; {selected_count} native bins\n"
                "Absolute value before angular averaging; no smoothing or missing-data filling"
            )
            show_named_figure(fig, "absolute-pointwise-anisotropy-energy-summary")
            plt.close(fig)
