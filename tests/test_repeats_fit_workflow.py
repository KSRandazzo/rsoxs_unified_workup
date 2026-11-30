"""Active repeats TOMLs through the notebook's real review and fitting cells."""
import ast
import contextlib
from copy import deepcopy
import io
import json
from pathlib import Path
import tomllib
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from rsoxs_unified_workup import angular_fit, config, normalization, plotting, workflow
from rsoxs_unified_workup import normalized_intensity_review


SETTINGS = """
[plotting]
energies_ev = [284.8, 286]
[beam_center_fit]
fit_energy = 284.8
reflection_mode = "fourfold"
[normalization]
chi_start_degrees = 90
chi_end_degrees = 270
[angular_anisotropy_fit]
energy_ev = 284.8
q_value = 0.04
q_bins = 7
period_degrees = 90
harmonics = 1
comparison_max_cycles = 8
comparison_max_harmonics = 2
"""


def fixture():
    scan_set = dict(scan_set_id="synthetic_repeats", sample_id="synthetic",
                    scan_type="repeats", energy_region="C",
                    polarization_layout="separate_runs",
                    pol0_scan_id=42, pol90_scan_id=43, pol45_scan_id=44, pol135_scan_id=45)
    processing = tomllib.loads(SETTINGS)
    cfg = dict(scan_set=scan_set, sample={}, processing=processing,
               **config.generate_scan_set_records(scan_set, processing))
    energy = np.array([284.8, 286.])
    chi = np.arange(-175., 180., 10.)
    q = np.linspace(0.005, 0.075, 15)
    cap = xr.DataArray([0.075, 0.075], dims="energy", coords={"energy": energy})
    records, results = {}, {}
    for pair in cfg["polarization_pairs"]:
        pair_id = pair["pair_id"]
        values = 0.01 + 0.025 * np.cos(2*np.pi*(chi-10)/90)[None, :, None]
        values = values + np.zeros((2, chi.size, q.size))
        data = xr.DataArray(values, dims=("energy", "chi", "q"),
                            coords={"energy": energy, "chi": chi, "q": q},
                            attrs={"q_cap_applied": True,
                                   "chi_start_degrees": 90., "chi_end_degrees": 270.})
        results[pair_id] = {"anisotropy": data}
        for record in config.pair_scan_records(cfg, pair):
            pol = record["polarization_deg"]
            intensity = 100 * (1 + .1*np.cos(2*np.pi*(chi-pol)/180))[None, :, None]
            intensity = intensity * np.ones((2, chi.size, q.size))
            clean = data.copy(data=intensity)
            records[pol] = {
                **record, "scan_type": "repeats", "data": clean,
                "integration": {"q_cap": cap.copy(deep=True), "mask_pair_id": pair_id,
                                "clean": clean, "clean_uncapped_q": clean.copy(deep=True)},
            }
            records[pol]["normalization"] = normalization.normalize_scan(records[pol], processing)
    return cfg, records, results


class RepeatsFitWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.cfg, self.scans, self.results = fixture()
        self.addCleanup(plt.close, "all")
        book = json.loads((Path(__file__).resolve().parents[1] / "notebooks/workup.ipynb").read_text())
        self.cells = {cell["id"]: "".join(cell["source"]) for cell in book["cells"]
                      if cell["cell_type"] == "code"}
        self.namespace = dict(
            SCAN_SET_ID="synthetic_repeats", scan=self.scans,
            pointwise_anisotropy_results=self.results, Q_RANGE=(.01, .06),
            workup_config=config, workup_plotting=plotting, workflow=workflow,
            angular_fit=angular_fit,
            load_scan_set=lambda scan_set_id: deepcopy(self.cfg),
            _integrated_settings=workflow.stage_configuration(self.cfg, "integration"),
            _normalized_settings=workflow.stage_configuration(self.cfg, "normalization"),
            _processed_settings=workflow.numerical_configuration(self.cfg),
            _anisotropy_review=workflow.mark_anisotropy_reviewed(self.cfg, self.results, (.01, .06)),
        )

    def execute(self, cell_id):
        ast.parse(self.cells[cell_id])
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(self.cells[cell_id], cell_id, "exec"), self.namespace)

    def test_real_intensity_review_cell_reads_active_toml_defaults(self):
        figures = []
        with patch.object(config, "load_scan_set", side_effect=lambda scan_set_id: deepcopy(self.cfg)), \
             patch("rsoxs_unified_workup.figures.show_named_figure",
                   side_effect=lambda fig, name: figures.append(name)):
            self.execute("normalized-intensity-chi-review")
        self.assertEqual(len(figures), 2)
        for pair, entries in self.namespace["normalized_intensity_chi_profiles"].items():
            self.assertEqual([entry["selected_energy_ev"] for entry in entries], [284.8, 286.])
            for entry in entries:
                self.assertEqual(entry["q_bins"], 7)
                self.assertAlmostEqual(entry["selected_q"], .04)
                self.assertEqual(set(entry["profiles"]), set(config.get_mask_pairs(self.cfg)[pair]))
                self.assertEqual(entry["status"], "plotted")

    def test_real_selected_energy_cell_fits_both_shapes_at_both_repeat_energies(self):
        figures = []
        before = deepcopy(self.cfg)
        source = {pair: result["anisotropy"].copy(deep=True) for pair, result in self.results.items()}
        with patch.object(plotting, "show_named_figure", side_effect=lambda fig, name: figures.append(name)):
            self.execute("11248e6f")
        reviews = self.namespace["angular_review_energy_results"]
        self.assertEqual(set(reviews), set(self.results))
        self.assertEqual(len(figures), 4)
        for pair, entries in reviews.items():
            self.assertEqual([entry["requested_energy_ev"] for entry in entries], [284.8, 286.])
            self.assertTrue(all(entry["status"] == "fitted" for entry in entries))
            for entry in entries:
                self.assertEqual(entry["sinusoid"]["q_bins"], 7)
                self.assertAlmostEqual(entry["sinusoid"]["selected_q"], .04)
                xr.testing.assert_identical(entry["comparison"]["sinusoid"]["observed"],
                                            entry["comparison"]["triangle"]["observed"])
            xr.testing.assert_identical(self.results[pair]["anisotropy"], source[pair])
        self.assertEqual(self.cfg, before)

    def test_real_map_cell_fits_the_two_measured_energy_rows(self):
        self.execute("3e60c910")
        maps = self.namespace["angular_anisotropy_map_results"]
        self.assertEqual(set(maps), set(self.results))
        for result in maps.values():
            np.testing.assert_array_equal(result.energy, [284.8, 286.])
            self.assertTrue(result.fit_success.any("q").all().item())
            self.assertEqual(result.attrs["q_bins"], 7)

    def test_review_only_changes_do_not_invalidate_processed_data(self):
        before = deepcopy(self.cfg)
        before["processing"].pop("plotting")
        before["processing"].pop("angular_anisotropy_fit")
        snapshot = workflow.numerical_configuration(before)
        workflow.assert_processing_current(snapshot, self.cfg)
        for stage in ("integration", "normalization", "flux"):
            workflow.assert_stage_current(workflow.stage_configuration(before, stage), self.cfg, stage)
        self.cfg["processing"]["beam_center_fit"]["reflection_mode"] = "none"
        with self.assertRaisesRegex(RuntimeError, "Numerical configuration changed"):
            workflow.assert_processing_current(snapshot, self.cfg)

    def test_added_review_energy_requires_fresh_review_confirmation(self):
        before = deepcopy(self.cfg)
        before["processing"]["plotting"]["energies_ev"] = [284.8]
        token = workflow.mark_anisotropy_reviewed(before, self.results, (.01, .06))
        with self.assertRaisesRegex(RuntimeError, "missing or stale"):
            workflow.require_anisotropy_review(token, self.cfg, self.results, (.01, .06))
        token = workflow.mark_anisotropy_reviewed(self.cfg, self.results, (.01, .06))
        workflow.require_anisotropy_review(token, self.cfg, self.results, (.01, .06))

    def test_q_cap_failures_are_reported_without_inventing_fits(self):
        for record in self.scans.values():
            record["integration"]["q_cap"].values[:] = .03
        profiles = normalized_intensity_review.prepare_profiles(self.cfg, self.scans, [284.8, 286.])
        reviews = angular_fit.fit_review_energy_waveforms(self.cfg, self.scans, self.results)
        for pair in profiles:
            self.assertTrue(all(entry["status"] == "not_available" for entry in profiles[pair]))
            for entry in reviews[pair]:
                self.assertEqual(entry["status"], "not_fitted")
                self.assertIn("q cap", entry["reason"])


if __name__ == "__main__":
    unittest.main()
