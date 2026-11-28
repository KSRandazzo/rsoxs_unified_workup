import ast
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import xarray as xr

from rsoxs_unified_workup import config, darks, masks, plotting


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "workup.ipynb"


def cell_source(cell_id):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return "".join(next(cell for cell in notebook["cells"] if cell["id"] == cell_id)["source"])


def run_cell(cell_id, namespace, force_dark_reload=False):
    tree = ast.parse(cell_source(cell_id))
    if force_dark_reload:
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "RELOAD_DARK_FRAMES"
                for target in node.targets
            ):
                node.value = ast.Constant(True)
        ast.fix_missing_locations(tree)
    with patch("importlib.reload", side_effect=lambda module: module), redirect_stdout(io.StringIO()):
        exec(compile(tree, str(NOTEBOOK), "exec"), namespace)


def fixture(pols=(0, 90), shared=False):
    energies = [280., 284.8, 286.]
    records = {
        pol: {"scan_set_id": "example", "scan_id": 100 if shared else 100 + index,
              "scan_type": "long", "polarization_deg": pol}
        for index, pol in enumerate(pols)
    }
    settings = {"plotting": {"energies_ev": [284.8, 286.]},
                "darks": {"upper_percentile": 99.}}
    mask = xr.DataArray(np.zeros((3, 2, 2), dtype=bool),
                        dims=("energy", "pix_y", "pix_x"),
                        coords={"energy": energies})
    pairs = {f"pair_{pols[index]}_{pols[index+1]}": (pols[index], pols[index+1])
             for index in range(0, len(pols), 2)}
    return records, {"processing": settings}, {pol: mask.copy() for pol in pols}, pairs


class EnergyReportingTests(unittest.TestCase):
    def test_quiet_selection_keeps_indices_and_default_reports_polarization(self):
        records, cfg, _, _ = fixture()
        with redirect_stdout(io.StringIO()) as output:
            noisy = plotting.review_energy_indices(records[0], cfg["processing"], [280., 284.8, 286.])
        self.assertEqual(noisy, [1, 2])
        self.assertEqual(output.getvalue().count("polarization=0°"), 2)
        with redirect_stdout(io.StringIO()) as output:
            quiet = plotting.review_energy_indices(records[0], cfg["processing"], [280., 284.8, 286.], report_selection=False)
        self.assertEqual(quiet, noisy)
        self.assertEqual(output.getvalue(), "")

    def test_quiet_reporting_never_skips_validation(self):
        records, cfg, _, _ = fixture()
        for available in ([], [float("nan")], [250., 260.]):
            with self.subTest(available=available), self.assertRaises(ValueError):
                plotting.review_energy_indices(records[0], cfg["processing"], available, report_selection=False)
        with self.assertRaisesRegex(ValueError, "boolean"):
            plotting.review_energy_indices(records[0], cfg["processing"], [280., 284.8, 286.], report_selection="no")

    def test_missing_polarization_metadata_and_repeat_scans(self):
        records, cfg, _, _ = fixture()
        records[0].pop("polarization_deg")
        with redirect_stdout(io.StringIO()) as output:
            plotting.review_energy_indices(records[0], cfg["processing"], [280., 284.8, 286.])
        self.assertIn("Scan 100: requested", output.getvalue())
        records[0]["scan_type"] = "repeats"
        self.assertEqual(plotting.review_energy_indices(records[0], {}, [280., 280.], report_selection=False), [0, 1])


class DarkReviewCellTests(unittest.TestCase):
    def test_reruns_reload_settings_not_cached_stacks_and_preserve_all_histograms(self):
        for pols in ((0, 90), (0, 90, 45, 135)):
            for shared in (False, True):
                with self.subTest(pols=pols, shared=shared):
                    records, cfg, _, _ = fixture(pols, shared)
                    namespace = {"SCAN_SET_ID": "example", "scan": records, "loader": object()}

                    def load_frames(loader, scans):
                        return {pol: {**record, "darks": np.array([index, index + 1.])}
                                for index, (pol, record) in enumerate(scans.items())}

                    def histogram(scans, upper_percentile):
                        self.assertEqual(tuple(scans), pols)
                        self.assertTrue(all("darks" in record for record in scans.values()))
                        return {pol: upper_percentile for pol in scans}

                    with patch.object(config, "load_scan_set", side_effect=lambda _: deepcopy(cfg)) as settings, \
                            patch.object(darks, "load_dark_frames", side_effect=load_frames) as load, \
                            patch.object(plotting, "plot_dark_histograms", side_effect=histogram) as hist:
                        run_cell("d69bc404", namespace)
                        cached = {pol: record["darks"] for pol, record in namespace["scan"].items()}
                        cfg["processing"]["darks"]["upper_percentile"] = 98.
                        run_cell("d69bc404", namespace)
                        self.assertEqual(load.call_count, 1)
                        self.assertEqual(hist.call_count, 2)
                        self.assertEqual(settings.call_count, 2)
                        self.assertEqual(namespace["dark_cutoffs"], {pol: 98. for pol in pols})
                        for pol in pols:
                            self.assertIs(namespace["scan"][pol]["darks"], cached[pol])
                        run_cell("d69bc404", namespace, force_dark_reload=True)
                        self.assertEqual(load.call_count, 2)
                        namespace["scan"][pols[0]].pop("darks")
                        run_cell("d69bc404", namespace)
                        self.assertEqual(load.call_count, 3)

    def test_wrong_scan_set_does_not_reuse_or_download_dark_frames(self):
        records, cfg, _, _ = fixture()
        namespace = {"SCAN_SET_ID": "different", "scan": records, "loader": object()}
        with patch.object(config, "load_scan_set", return_value=cfg), \
                patch.object(darks, "load_dark_frames") as load, \
                patch.object(plotting, "plot_dark_histograms") as hist:
            with self.assertRaisesRegex(ValueError, "scan-loading"):
                run_cell("d69bc404", namespace)
            load.assert_not_called()
            hist.assert_not_called()


class MaskReviewCellTests(unittest.TestCase):
    def test_pair_checks_retained_and_every_scan_passed_to_plots(self):
        for pols in ((0, 90), (0, 90, 45, 135)):
            for shared in (False, True):
                with self.subTest(pols=pols, shared=shared):
                    records, cfg, mask_arrays, pairs = fixture(pols, shared)
                    namespace = {"SCAN_SET_ID": "example", "scan": records, "configuration": cfg,
                                 "static_masks": mask_arrays, "mask_pairs": pairs,
                                 "beamstop_vertices": {}}
                    with patch.object(masks, "apply_static_masks", return_value=records), \
                            patch.object(masks, "build_saturation_masks", return_value=mask_arrays), \
                            patch.object(plotting, "review_energy_indices", wraps=plotting.review_energy_indices) as select, \
                            patch.object(plotting, "plot_saturation_overlays") as plot:
                        run_cell("8a0f63fc", namespace)
                        self.assertEqual(select.call_count, len(pairs))
                        self.assertTrue(all(call.kwargs["report_selection"] is False for call in select.call_args_list))
                        self.assertIs(plot.call_args.kwargs["scans"], records)
                    summaries = {pol: [{"energy": energy, "radius": 1., "radius_source": "beamstop",
                                        "farthest_x": 1., "farthest_y": 1.}
                                       for energy in (280., 284.8, 286.)] for pol in pols}
                    with patch.object(config, "load_scan_set", return_value=cfg), \
                            patch.object(config, "get_mask_pairs", return_value=pairs), \
                            patch.object(config, "get_beam_centers", return_value={pair: {"x": 1., "y": 1.} for pair in pairs}), \
                            patch.object(masks, "build_center_masks", return_value=(mask_arrays, summaries)), \
                            patch.object(masks, "build_final_masks", return_value=mask_arrays) as build_final, \
                            patch.object(masks, "apply_final_masks", return_value=records) as apply_final, \
                            patch.object(plotting, "plot_center_mask_review") as plot:
                        run_cell("d3e092a1", namespace)
                        self.assertIs(plot.call_args.kwargs["scans"], records)
                        build_final.assert_called_once()
                        apply_final.assert_called_once()
                    final_plot = ast.parse(cell_source("a8dde485"))
                    self.assertFalse(any(isinstance(node, ast.Attribute) and node.attr in
                                         ("build_final_masks", "apply_final_masks")
                                         for node in ast.walk(final_plot)))

    def test_mismatched_pair_masks_still_stop_review(self):
        records, cfg, mask_arrays, pairs = fixture()
        mask_arrays[90].values[0, 0, 0] = True
        namespace = {"scan": records, "configuration": cfg, "static_masks": mask_arrays, "mask_pairs": pairs}
        with patch.object(masks, "apply_static_masks", return_value=records), \
                patch.object(masks, "build_saturation_masks", return_value=mask_arrays), \
                patch.object(plotting, "plot_saturation_overlays") as plot:
            with self.assertRaises(AssertionError):
                run_cell("8a0f63fc", namespace)
            plot.assert_not_called()


if __name__ == "__main__":
    unittest.main()
