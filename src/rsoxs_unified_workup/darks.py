def load_dark_frames(loader, scans):
    """Load each source run's complete dark stack once, shared by its members."""
    darks_by_run = {}
    for polarization, scan_data in scans.items():
        scan_id = scan_data["scan_id"]
        if scan_id not in darks_by_run:
            darks_by_run[scan_id] = _load_run_darks(loader, scan_id)
        darks = darks_by_run[scan_id].copy(deep=False)
        if "dark_subtraction" in scan_data:
            import numpy as np
            import xarray as xr
            if not np.array_equal(scan_data["darks"].values, darks.values, equal_nan=True):
                raise ValueError("Refetched dark frames differ from the captured subtraction stack; reload the scans")
            for coordinate in ("pix_y", "pix_x"):
                if coordinate not in darks.coords:
                    darks = darks.assign_coords({coordinate: scan_data["darks"][coordinate]})
            xr.testing.assert_equal(scan_data["darks"], darks)
            # Keep the independent snapshot that was actually subtracted.
            darks = scan_data["darks"]
        scan_data["darks"] = darks
        print(
            f"Scan {scan_id}, polarization={polarization}°: "
            f"loaded {darks.sizes['time']} dark frame(s), "
            f"shape={darks.shape}"
        )
    return scans


def _load_run_darks(loader, scan_id):
    """Preserve the existing whole-run dark-loading behavior."""
    run = loader.c[scan_id]
    dark_dataset = run["dark"]["data"].read()
    from rsoxs_unified_workup.dark_audit import prepare_dark_frames
    return prepare_dark_frames(dark_dataset["Wide Angle CCD Detector_image"])


def build_dark_masks(scans, cutoffs):
    """Build one hot-pixel mask per polarization."""
    masks = {}
    summaries = {}

    for polarization, scan_data in scans.items():
        if polarization not in cutoffs:
            raise ValueError(
                f"No dark cutoff supplied for "
                f"polarization {polarization}°"
            )

        darks = scan_data["darks"]
        cutoff = float(cutoffs[polarization])

        maximum_by_pixel = darks.max(
            dim="time",
            skipna=True,
        )
        mask = maximum_by_pixel > cutoff

        masked_pixels = int(mask.sum().item())
        total_pixels = int(mask.size)

        masks[polarization] = mask
        summaries[polarization] = {
            "scan_id": scan_data["scan_id"],
            "cutoff": cutoff,
            "masked_pixels": masked_pixels,
            "masked_percent": (
                100 * masked_pixels / total_pixels
            ),
        }

    return masks, summaries
