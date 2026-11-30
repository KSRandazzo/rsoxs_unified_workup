"""Exercise the combined beam-center cell with synthetic data and cheap searches."""
import ast
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from rsoxs_unified_workup import beam_center, config, plotting
from test_multi_polarization import product_fixture


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/workup.ipynb"


def source(cell_id):
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    return "".join(next(cell for cell in cells if cell["id"] == cell_id)["source"])


def fake_search(scan_record, final_mask, polarization, processing):
    data, mask, energy = beam_center.prepare_fit_inputs(
        scan_record["data"], final_mask, processing["beam_center_fit"]["fit_energy"]
    )
    peaks = {index: .01 + index * .001 for index in range(4)}
    center = {"x": .5, "y": .5, "cost": float(np.var(list(peaks.values())))}
    return {
        "scan_id": scan_record["scan_id"], "polarization_deg": polarization,
        "actual_fit_energy": energy, "selected_data": data, "selected_mask": mask,
        "coarse_best": center.copy(), "fine_best": center.copy(),
        "fit_settings": deepcopy(processing["beam_center_fit"]), "peaks": peaks,
    }


def fixture(pols=(0, 90), layout="within_run"):
    with redirect_stdout(io.StringIO()):
        args = product_fixture(pols, layout)
    cfg, scans = args["configuration"], args["scans"]
    for record in scans.values():
        record.pop("beam_center_approval", None)
    cfg["processing"]["beam_center_fit"] = {"fit_energy": 284.8, "fine_step": .1}
    namespace = {"SCAN_SET_ID": cfg["scan_set"]["scan_set_id"], "scan": scans,
                 "mask_pairs": {"old_pair": (123, 456)}}
    return cfg, scans, namespace


class BeamReviewCellTests(unittest.TestCase):
    def test_every_scan_is_fitted_plotted_and_reported_using_one_fresh_configuration(self):
        for pols in ((0, 90), (0, 90, 45, 135)):
            for layout in ("within_run", "separate_runs"):
                with self.subTest(pols=pols, layout=layout):
                    cfg, scans, namespace = fixture(pols, layout)
                    with patch("importlib.reload", side_effect=lambda module: module), \
                            patch.object(config, "load_scan_set", return_value=deepcopy(cfg)) as load, \
                            patch.object(beam_center, "fit_scan_beam_center", side_effect=fake_search) as search, \
                            patch.object(plotting, "plot_beam_center_fit") as plot, \
                            patch.object(beam_center, "check_beam_center_consistency", wraps=beam_center.check_beam_center_consistency) as check, \
                            redirect_stdout(io.StringIO()) as output:
                        exec(compile(source("81b9d94b"), str(NOTEBOOK), "exec"), namespace)
                    load.assert_called_once_with(namespace["SCAN_SET_ID"])
                    self.assertEqual(namespace["mask_pairs"], config.get_mask_pairs(cfg))
                    self.assertEqual(search.call_count, len(pols))
                    self.assertEqual(plot.call_count, len(pols))
                    self.assertIs(check.call_args.kwargs["processing"], namespace["processing"])
                    for index, pol in enumerate(pols):
                        record = scans[pol]
                        self.assertIs(plot.call_args_list[index].args[0], record["beam_center_fit"])
                        self.assertIs(plot.call_args_list[index].args[1], record)
                        self.assertEqual(len(record["beam_center_fit"]["history"]), 1)
                        self.assertNotIn("beam_center_approval", record)
                        text = output.getvalue()
                        self.assertEqual(sum(line.startswith(f"{pol}°: center=")
                                             for line in text.splitlines()), 1)
                    self.assertEqual(output.getvalue().count("Fitted median (comparison only):"), len(pols) // 2)
                    self.assertEqual(output.getvalue().count("agree=True"), len(pols))
                    self.assertEqual(namespace["median_center_suggestions"],
                                     {pair: review["median"] for pair, review in namespace["center_reviews"].items()})

    def test_rerun_still_refits_appends_history_and_revokes_prior_approval(self):
        cfg, scans, namespace = fixture()
        with patch("importlib.reload", side_effect=lambda module: module), \
                patch.object(config, "load_scan_set", return_value=deepcopy(cfg)), \
                patch.object(beam_center, "fit_scan_beam_center", side_effect=fake_search) as search, \
                patch.object(plotting, "plot_beam_center_fit"), redirect_stdout(io.StringIO()):
            exec(compile(source("81b9d94b"), str(NOTEBOOK), "exec"), namespace)
            for pair in namespace["mask_pairs"]:
                beam_center.approve_beam_center(scans, cfg["processing"], namespace["mask_pairs"], pair_id=pair, approve=True)
            self.assertTrue(all("beam_center_approval" in record for record in scans.values()))
            previous_pass = scans[0]["beam_center_approval"]["pass_id"]
            exec(compile(source("81b9d94b"), str(NOTEBOOK), "exec"), namespace)
        self.assertEqual(search.call_count, 4)
        self.assertTrue(all(len(record["beam_center_fit"]["history"]) == 2 for record in scans.values()))
        self.assertTrue(all("beam_center_approval" not in record for record in scans.values()))
        self.assertNotEqual(scans[0]["beam_center_fit"]["history"][-1]["pass_id"], previous_pass)

    def test_changed_mask_center_still_blocks_fitting_before_search(self):
        cfg, scans, namespace = fixture()
        pair = next(iter(cfg["processing"]["beam_centers"]))
        cfg["processing"]["beam_centers"][pair]["center_x"] = .6
        with patch("importlib.reload", side_effect=lambda module: module), \
                patch.object(config, "load_scan_set", return_value=cfg), \
                patch.object(beam_center, "fit_scan_beam_center", side_effect=fake_search) as search, \
                patch.object(plotting, "plot_beam_center_fit") as plot, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "configured center"):
                exec(compile(source("81b9d94b"), str(NOTEBOOK), "exec"), namespace)
        search.assert_not_called()
        plot.assert_not_called()

    def test_accept_remains_a_separate_fresh_config_check(self):
        fit_tree = ast.parse(source("81b9d94b"))
        accept_tree = ast.parse(source("477a06ff"))
        attributes = [node.attr for node in ast.walk(fit_tree) if isinstance(node, ast.Attribute)]
        self.assertEqual(attributes.count("load_scan_set"), 1)
        self.assertNotIn("approve_beam_center", attributes)
        accept_attributes = [node.attr for node in ast.walk(accept_tree) if isinstance(node, ast.Attribute)]
        self.assertIn("load_scan_set", accept_attributes)
        self.assertIn("check_beam_center_consistency", accept_attributes)
        self.assertIn("approve_beam_center", accept_attributes)
        self.assertEqual(source("81b9d94b").count("reload(beam_center)"), 1)
        self.assertEqual(source("81b9d94b").count("reload(workup_plotting)"), 1)


if __name__ == "__main__":
    unittest.main()
