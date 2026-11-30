"""Synthetic cross-ratio science, native-grid exports and notebook integration."""

import ast
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from rsoxs_unified_workup import config, delongchamp, outputs, plotting
import test_multi_polarization as fixtures


def analytic_fixture(pols=(0, 90), layout="within_run"):
    configuration = fixtures.configuration(pols, layout=layout, shared_id=layout == "within_run")
    scans = {}
    energies = np.array([282., 284.8, 286., 290.])
    chi = np.arange(-179.5, 180, 1.)
    amplitude = np.array([0.15, -0.2, 0., 0.35])[:, None] * np.ones((1, 4))
    for pair_index, (pair_id, pair) in enumerate(config.get_mask_pairs(configuration).items()):
        q = np.array([.01, .02, .03, .04]) + pair_index * 1e-6
        horizontal = abs((chi - pair[0] + 90) % 180 - 90) < 45
        for row in configuration["scans"]:
            pol = row["polarization_deg"]
            if pol not in pair:
                continue
            a = amplitude if pol == pair[0] else -amplitude
            values = np.where(horizontal[None, :, None], 1 + a[:, None, :], 1 - a[:, None, :])
            clean = xr.DataArray(values, dims=("energy", "chi", "q"),
                                 coords={"energy": energies, "chi": chi, "q": q})
            cap = xr.DataArray(np.full(4, .05), dims="energy", coords={"energy": energies})
            scans[pol] = {**row, "integration": {"clean": clean, "q_cap": cap,
                          "mask_pair_id": pair_id, "mask_id": "mask", "beam_center_pass_id": "pass",
                          "beam_center_x": 10., "beam_center_y": 20.}}
    return configuration, scans, amplitude


class CrossRatioTests(unittest.TestCase):
    def test_ideal_matched_acquisitions_factor_and_sign(self):
        c, scans, expected = analytic_fixture()
        result = next(iter(delongchamp.calculate_delongchamp_anisotropy(c, scans).values()))
        np.testing.assert_allclose(result.anisotropy, expected, atol=1e-14)
        np.testing.assert_allclose(result.log_cross_ratio, 0.5 * np.log((1 + expected) / (1 - expected)))
        np.testing.assert_allclose(result.intensity, 1.)
        np.testing.assert_allclose(result.H_0, 1 + expected)
        np.testing.assert_allclose(result.V_0, 1 - expected)
        np.testing.assert_allclose(result.H_90, 1 - expected)
        np.testing.assert_allclose(result.V_90, 1 + expected)
        self.assertTrue(result.eligible.values.all())
        self.assertTrue((result.valid_h_chi_count.values == 90).all())
        self.assertTrue((result.valid_v_chi_count.values == 90).all())
        self.assertEqual(result.anisotropy.dims, ("energy", "q"))

    def test_per_acquisition_and_fixed_detector_sector_gains_cancel(self):
        c, scans, expected = analytic_fixture()
        for pol, record in scans.items():
            data = record["integration"]["clean"]
            horizontal = abs((data.chi.values + 90) % 180 - 90) < 45
            acquisition_gain = (3 if pol == 0 else 19) * np.arange(1, 5)[:, None, None]
            sector_gain = np.where(horizontal[None, :, None], 7., 0.13)
            record["integration"]["clean"] = data * acquisition_gain * sector_gain
        result = next(iter(delongchamp.calculate_delongchamp_anisotropy(c, scans).values()))
        np.testing.assert_allclose(result.anisotropy, expected, atol=1e-14)
        self.assertFalse(np.allclose(result.intensity, 1.))  # I does not cancel gains.

    def test_general_four_means_match_the_manuscript_equation(self):
        c, scans, _ = analytic_fixture()
        for pol, record in scans.items():
            values = record["integration"]["clean"]
            h = abs((values.chi.values + 90) % 180 - 90) < 45
            values.values[:, h, :] = 8. if pol == 0 else 4.
            values.values[:, ~h, :] = 3. if pol == 0 else 5.
        result = next(iter(delongchamp.calculate_delongchamp_anisotropy(c, scans).values()))
        np.testing.assert_allclose(result.anisotropy, np.tanh(.25 * np.log((8. * 5.) / (3. * 4.))))
        np.testing.assert_allclose(result.intensity, (8. + 3.) / 2.)

    def test_scalar_full_or_half_ring_normalization_leaves_A_unchanged(self):
        for mode in ("full_ring_normalized", "half_ring_normalized"):
            with self.subTest(mode=mode):
                c, scans, expected = analytic_fixture()
                for record in scans.values():
                    record["integration"]["clean_uncapped_q"] = record["integration"]["clean"]
                    normalized = fixtures.normalization.normalize_scan(record, c["processing"])
                    record["integration"]["clean"] = normalized[mode]
                result = next(iter(delongchamp.calculate_delongchamp_anisotropy(c, scans).values()))
                np.testing.assert_allclose(result.anisotropy, expected, atol=1e-14)

    def test_common_angular_support_precedes_all_four_means(self):
        c, scans, _ = analytic_fixture()
        scans[0]["integration"]["clean"].values[1, 0, 0] = 1e6
        scans[90]["integration"]["clean"].values[1, 0, 0] = np.nan
        scans[0]["integration"]["clean"].values[1, 90, 0] = np.nan
        scans[90]["integration"]["clean"].values[1, 90, 0] = np.inf
        result = next(iter(delongchamp.calculate_delongchamp_anisotropy(c, scans).values()))
        first, second = [scans[p]["integration"]["clean"].values[1, :, 0] for p in (0, 90)]
        chi = scans[0]["integration"]["clean"].chi.values
        h, v = delongchamp._sector_masks(chi, 0, 45)
        common = np.isfinite(first) & np.isfinite(second)
        means = [first[common & h].mean(), first[common & v].mean(),
                 second[common & h].mean(), second[common & v].mean()]
        for name, expected in zip(delongchamp.MEAN_VARIABLES, means):
            self.assertAlmostEqual(float(result[name].values[1, 0]), expected)
        self.assertEqual(int(result.valid_h_chi_count.values[1, 0]), (common & h).sum())
        self.assertEqual(int(result.valid_v_chi_count.values[1, 0]), (common & v).sum())

    def test_positive_means_not_positive_individual_bins(self):
        c, scans, _ = analytic_fixture()
        scans[0]["integration"]["clean"].values[0, 0, 0] = -1.
        result = next(iter(delongchamp.calculate_delongchamp_anisotropy(c, scans).values()))
        self.assertTrue(bool(result.eligible.values[0, 0]))
        self.assertEqual(int(result.valid_h_chi_count.values[0, 0]), 90)

    def test_nonpositive_means_and_missing_support_stay_undefined(self):
        for bad in (0., -1., np.nan, np.inf):
            with self.subTest(bad=bad):
                c, scans, _ = analytic_fixture()
                chi = scans[0]["integration"]["clean"].chi.values
                h = abs((chi + 90) % 180 - 90) < 45
                scans[0]["integration"]["clean"].values[0, h, 0] = bad
                result = next(iter(delongchamp.calculate_delongchamp_anisotropy(c, scans).values()))
                self.assertFalse(bool(result.eligible.values[0, 0]))
                self.assertTrue(np.isnan(result.anisotropy.values[0, 0]))
                self.assertTrue(np.isnan(result.log_cross_ratio.values[0, 0]))

    def test_additive_background_does_not_cancel(self):
        c, scans, expected = analytic_fixture()
        for record in scans.values():
            record["integration"]["clean"] += 2.
        result = next(iter(delongchamp.calculate_delongchamp_anisotropy(c, scans).values()))
        np.testing.assert_allclose(result.anisotropy, expected / 3, atol=1e-14)

    def test_logs_avoid_product_overflow_and_underflow(self):
        for scale in (1e200, 1e-200):
            with self.subTest(scale=scale):
                c, scans, expected = analytic_fixture()
                for record in scans.values():
                    record["integration"]["clean"] *= scale
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    result = next(iter(delongchamp.calculate_delongchamp_anisotropy(c, scans).values()))
                np.testing.assert_allclose(result.anisotropy, expected, atol=1e-12)

    def test_pair_cap_is_enforced_even_if_input_is_still_finite(self):
        c, scans, _ = analytic_fixture()
        scans[0]["integration"]["q_cap"].values[0] = .025
        scans[90]["integration"]["q_cap"].values[0] = .015
        result = next(iter(delongchamp.calculate_delongchamp_anisotropy(c, scans).values()))
        self.assertEqual(float(result.pair_q_cap.values[0]), .015)
        self.assertTrue(np.isnan(result.anisotropy.values[0, 1:]).all())
        self.assertTrue((result.valid_h_chi_count.values[0, 1:] == 0).all())
        self.assertTrue((result.valid_v_chi_count.values[0, 1:] == 0).all())

    def test_45_135_and_four_polarizations_keep_pairs_separate(self):
        for pols in ((0, 90), (45, 135), (0, 90, 45, 135)):
            for layout in ("within_run", "separate_runs"):
                with self.subTest(pols=pols, layout=layout):
                    c, scans, expected = analytic_fixture(pols, layout)
                    result = delongchamp.calculate_delongchamp_anisotropy(c, scans)
                    self.assertEqual(set(result), set(config.get_mask_pairs(c)))
                    for pair_id, dataset in result.items():
                        pair = config.get_mask_pairs(c)[pair_id]
                        np.testing.assert_allclose(dataset.anisotropy, expected, atol=1e-14)
                        np.testing.assert_array_equal(dataset.q, scans[pair[0]]["integration"]["clean"].q)
                        self.assertEqual(dataset.attrs["h_chi_center_degrees"], pair[0] + 180)

    def test_single_lobes_and_boundary_bins_are_not_double_counted(self):
        c, scans, _ = analytic_fixture()
        single = next(iter(delongchamp.calculate_delongchamp_anisotropy(c, scans).values()))
        self.assertEqual(int(single.valid_h_chi_count.values[0, 0]), 90)
        self.assertIs(single.attrs['combine_opposite_sectors'], False)
        chi = np.arange(-180., 180., 45.)
        for record in scans.values():
            old = record["integration"]["clean"]
            record["integration"]["clean"] = xr.DataArray(np.ones((4, 8, 4)),
                dims=("energy", "chi", "q"), coords={"energy": old.energy, "chi": chi, "q": old.q})
        result = next(iter(delongchamp.calculate_delongchamp_anisotropy(c, scans).values()))
        self.assertTrue((result.valid_h_chi_count + result.valid_v_chi_count == 4).values.all())

    def test_invalid_inputs_and_native_grid_mismatches_stop(self):
        for option in (0, 46, np.nan, True):
            c, scans, _ = analytic_fixture()
            with self.subTest(option=option), self.assertRaises(ValueError):
                delongchamp.calculate_delongchamp_anisotropy(c, scans, chi_halfwidth=option)
        c, scans, _ = analytic_fixture()
        scans[90]["integration"]["clean"] = scans[90]["integration"]["clean"].assign_coords(q=[.011, .02, .03, .04])
        with self.assertRaisesRegex(ValueError, "identical native"):
            delongchamp.calculate_delongchamp_anisotropy(c, scans)
        c, scans, _ = analytic_fixture()
        scans[0]["integration"]["clean"] = scans[0]["integration"]["clean"].mean("chi")
        with self.assertRaisesRegex(ValueError, "not fit"):
            delongchamp.calculate_delongchamp_anisotropy(c, scans)

    def test_source_inputs_are_unchanged_and_dimension_order_is_supported(self):
        c, scans, expected = analytic_fixture()
        for record in scans.values():
            record["integration"]["clean"] = record["integration"]["clean"].transpose("q", "energy", "chi")
        before = copy.deepcopy(scans)
        results = delongchamp.calculate_delongchamp_anisotropy(c, scans)
        for pol in scans:
            xr.testing.assert_identical(scans[pol]["integration"]["clean"], before[pol]["integration"]["clean"])
            xr.testing.assert_identical(scans[pol]["integration"]["q_cap"], before[pol]["integration"]["q_cap"])
        np.testing.assert_allclose(next(iter(results.values())).anisotropy, expected, atol=1e-14)


class ExportAndReviewTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(plt.close, "all")
        approved = patch("rsoxs_unified_workup.outputs.get_approved_beam_center",
                         side_effect=lambda record, processing: record["_approved"])
        approved.start()
        self.addCleanup(approved.stop)

    def test_optional_export_preserves_all_existing_datasets(self):
        product = fixtures.product_fixture((0, 90, 45, 135))
        original = outputs.build_pair_workup_datasets(**product)
        results = delongchamp.calculate_delongchamp_anisotropy(product["configuration"], product["scans"])
        updated = outputs.build_pair_workup_datasets(**product, delongchamp_results=results)
        self.assertEqual(set(updated) - set(original), {
            f"pairs/{pair_id}/delongchamp_anisotropy" for pair_id in results
        })
        for group in original:
            xr.testing.assert_identical(updated[group], original[group])
        for pair_id in results:
            exported = updated[f"pairs/{pair_id}/delongchamp_anisotropy"]
            self.assertNotIn("normalization_mode", exported.dims)
            self.assertEqual(set(exported.data_vars), set(delongchamp.RESULT_VARIABLES))

    def test_changed_source_or_replaced_result_is_rejected(self):
        for change in ("clean", "cap", "mask", "result", "chi"):
            with self.subTest(change=change):
                product = fixtures.product_fixture()
                results = delongchamp.calculate_delongchamp_anisotropy(product["configuration"], product["scans"])
                if change == "clean":
                    product["scans"][0]["integration"]["clean"].values[0, 0, 0] += 1
                elif change == "cap":
                    product["scans"][0]["integration"]["q_cap"].values[0] -= .001
                elif change == "mask":
                    product["scans"][0]["integration"]["mask_id"] = "changed-mask"
                elif change == "result":
                    next(iter(results.values()))["anisotropy"].values[0, 0] = 0.99
                else:
                    for record in product["scans"].values():
                        values = record["integration"]["clean"]
                        record["integration"]["clean"] = values.assign_coords(chi=values.chi + 1.)
                with self.assertRaises(ValueError):
                    outputs.build_pair_workup_datasets(**product, delongchamp_results=results)

    def test_real_save_and_portable_zarr_roundtrip(self):
        product = fixtures.product_fixture()
        results = delongchamp.calculate_delongchamp_anisotropy(product["configuration"], product["scans"])
        datasets = outputs.build_pair_workup_datasets(**product, delongchamp_results=results)
        with tempfile.TemporaryDirectory() as root, \
             patch("rsoxs_unified_workup.outputs.get_approved_beam_center", side_effect=lambda record, processing: record["_approved"]):
            saved = outputs.save_workup_results(**product, aggregate_anisotropy_results=None,
                delongchamp_results=results, output_root=root, overwrite=False)
            manifest = json.loads(Path(saved["manifest"]).read_text())
            for pair_id in results:
                group = f"pairs/{pair_id}/delongchamp_anisotropy"
                self.assertIn(group, manifest["zarr_groups"])
                with xr.open_zarr(saved["zarr_store"], group=group, consolidated=True, chunks=None) as actual:
                    xr.testing.assert_identical(actual.load(), outputs._prepare_zarr_dataset(datasets[group]))

    def test_named_plot_shared_symmetric_colorbar_markers_and_raw_traces(self):
        c, scans, _ = analytic_fixture((0, 90, 45, 135))
        results = delongchamp.calculate_delongchamp_anisotropy(c, scans)
        before = copy.deepcopy(results)
        captured = []
        with patch.object(plotting, "show_named_figure", side_effect=lambda fig, name: captured.append((fig, name))):
            plotting.plot_delongchamp_review(results, anisotropy_limit=.07,
                energy_markers_ev=[284.8, 286.], energy_range_ev=(282, 292))
        self.assertEqual(len(captured), 2)
        for (fig, name), (pair_id, result) in zip(captured, results.items()):
            self.assertEqual(name, f"delongchamp-single-wedge-review-{pair_id}")
            self.assertEqual(len(fig.axes), 3)  # Map, trace, independent map colorbar.
            map_ax, trace_ax = fig.axes[:2]
            self.assertEqual(map_ax.collections[0].get_clim(), (-.07, .07))
            self.assertEqual(map_ax.get_ylim(), (282, 292))
            self.assertTrue(all(line.get_linestyle() == ":" for line in map_ax.lines))
            for line, energy in zip(trace_ax.lines[:2], (284.8, 286.)):
                np.testing.assert_allclose(line.get_ydata(), result.anisotropy.sel(energy=energy), equal_nan=True)
            xr.testing.assert_identical(result, before[pair_id])

    def test_notebook_placement_export_wiring_and_all_code_parses(self):
        root = Path(__file__).resolve().parents[1]
        book = json.loads((root / "notebooks/workup.ipynb").read_text())
        ids = [c["id"] for c in book["cells"]]
        comparison = ids.index("4741c599")
        self.assertEqual(ids[comparison - 3:comparison + 2],
                         ["classic-sector-consistency-notes", "classic-sector-consistency-review",
                          "c8b07b87", "4741c599", "q-window-energy-summary-notes"])
        export_count = 0
        for cell in book["cells"]:
            source = "".join(cell["source"])
            if cell["cell_type"] == "code":
                ast.parse(source)
            if "outputs.build_pair_workup_datasets(" in source or "outputs.save_workup_results(" in source:
                export_count += 1
                self.assertIn('delongchamp_results=globals().get("delongchamp_results")', source)
        self.assertEqual(export_count, 3)


if __name__ == "__main__":
    unittest.main()
