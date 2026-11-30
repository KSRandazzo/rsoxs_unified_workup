"""Configured centers skip preview, fitting and fit-based ACCEPT without fake fits."""
import ast
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt

from rsoxs_unified_workup import beam_center, config, masks, plotting
from test_beam_review_cell import fixture


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/workup.ipynb"


def source(cell_id, uncomment=False, comment=False):
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    text = "".join(next(cell for cell in cells if cell["id"] == cell_id)["source"])
    # The notebook's supported optional cell may currently be enabled or
    # disabled. Test each requested state explicitly, without changing it.
    if uncomment and not ast.parse(text).body:
        text = "".join(line[2:] if line.startswith("# ") else line
                       for line in text.splitlines(keepends=True))
    if comment:
        text = "".join("# " + line for line in text.splitlines(keepends=True))
    return text


def select(cfg, scans):
    return beam_center.approve_configured_beam_centers(
        scans, cfg["processing"], config.get_mask_pairs(cfg), approve=True,
    )


class ConfiguredSelectionTests(unittest.TestCase):
    def test_check_is_read_only_and_handles_both_acquisition_layouts(self):
        for pols in ((0, 90), (0, 90, 45, 135)):
            for layout in ("within_run", "separate_runs"):
                with self.subTest(pols=pols, layout=layout):
                    cfg, scans, _ = fixture(pols, layout)
                    pairs = config.get_mask_pairs(cfg)
                    self.assertFalse(beam_center.configured_centers_selected(scans, cfg["processing"], pairs))
                    select(cfg, scans)
                    before = {pol: deepcopy(record["beam_center_approval"]) for pol, record in scans.items()}
                    self.assertTrue(beam_center.configured_centers_selected(scans, cfg["processing"], pairs))
                    self.assertEqual(before, {pol: record["beam_center_approval"] for pol, record in scans.items()})
                    self.assertTrue(all("beam_center_fit" not in record for record in scans.values()))

    def test_stale_selection_and_partial_selection_do_not_silently_skip(self):
        cfg, scans, _ = fixture()
        pairs = config.get_mask_pairs(cfg)
        select(cfg, scans)
        scans[0]["final_mask"].attrs["mask_id"] = "changed-mask"
        with self.assertRaisesRegex(ValueError, "stale"):
            beam_center.configured_centers_selected(scans, cfg["processing"], pairs)
        scans[90].pop("beam_center_approval")
        with self.assertRaisesRegex(ValueError, "Only part"):
            beam_center.configured_centers_selected(scans, cfg["processing"], pairs)
        with self.assertRaisesRegex(ValueError, "No scans"):
            beam_center.configured_centers_selected({}, cfg["processing"], pairs)

    def test_changed_toml_center_is_rejected_and_rebuilding_masks_cancels_selection(self):
        cfg, scans, _ = fixture()
        pairs = config.get_mask_pairs(cfg)
        select(cfg, scans)
        changed = deepcopy(cfg["processing"])
        pair = next(iter(changed["beam_centers"]))
        changed["beam_centers"][pair]["center_x"] = .6
        with self.assertRaisesRegex(ValueError, "configured center"):
            beam_center.configured_centers_selected(scans, changed, pairs)
        masks.apply_final_masks(scans, {pol: record["final_mask"] for pol, record in scans.items()})
        self.assertFalse(beam_center.configured_centers_selected(scans, cfg["processing"], pairs))


class NotebookSkipTests(unittest.TestCase):
    def test_uncommented_selection_skips_all_three_cells_and_retains_integration_center(self):
        for pols in ((0, 90), (0, 90, 45, 135)):
            for layout in ("within_run", "separate_runs"):
                with self.subTest(pols=pols, layout=layout):
                    cfg, scans, namespace = fixture(pols, layout)
                    # Manual selection must not require fit energy/search settings.
                    cfg["processing"].pop("beam_center_fit")
                    namespace["workup_config"] = config
                    with ExitStack() as stack:
                        stack.enter_context(patch("importlib.reload", side_effect=lambda module: module))
                        stack.enter_context(patch.object(config, "load_scan_set", return_value=deepcopy(cfg)))
                        blocked = [stack.enter_context(patch.object(module, name, side_effect=AssertionError(f"Unexpected {name}")))
                                   for module, name in (
                                       (beam_center, "integrate_at_center"), (beam_center, "fit_scan_set_beam_centers"),
                                       (beam_center, "check_beam_center_consistency"), (beam_center, "approve_beam_center"),
                                       (plotting, "plot_beam_center_fit"), (plt, "subplots"))]
                        prompt = stack.enter_context(patch("builtins.input", side_effect=AssertionError("Unexpected ACCEPT prompt")))
                        output = stack.enter_context(redirect_stdout(io.StringIO()))
                        exec(compile(source("306da1e3", uncomment=True), str(NOTEBOOK), "exec"), namespace)
                        approvals = {pol: deepcopy(record["beam_center_approval"]) for pol, record in scans.items()}
                        for cell_id in ("6e6eadc4", "81b9d94b", "477a06ff"):
                            exec(compile(source(cell_id), str(NOTEBOOK), "exec"), namespace)
                    self.assertEqual(output.getvalue().count("already selected — skipping"), 3)
                    prompt.assert_not_called()
                    for mock in blocked:
                        mock.assert_not_called()
                    for pol, record in scans.items():
                        self.assertEqual(record["beam_center_approval"], approvals[pol])
                        self.assertEqual(beam_center.get_approved_beam_center(record, cfg["processing"]), {"x": .5, "y": .5})
                        self.assertNotIn("beam_center_fit", record)

    def test_commented_selection_is_inert_and_does_not_set_a_sticky_flag(self):
        cfg, scans, namespace = fixture()
        before = {pol: deepcopy(record.get("beam_center_approval")) for pol, record in scans.items()}
        exec(compile(source("306da1e3", comment=True), str(NOTEBOOK), "exec"), namespace)
        self.assertEqual(before, {pol: record.get("beam_center_approval") for pol, record in scans.items()})
        self.assertFalse(beam_center.configured_centers_selected(scans, cfg["processing"], config.get_mask_pairs(cfg)))
        self.assertEqual(ast.parse(source("306da1e3", comment=True)).body, [])

    def test_normal_preview_still_checks_the_requested_fit_energy_before_plotting(self):
        cfg, scans, namespace = fixture()
        cfg["processing"]["beam_center_fit"].update(fit_energy=999., q_target=.02, q_window_halfwidth=.001)
        namespace["workup_config"] = config
        with patch("importlib.reload", side_effect=lambda module: module), \
                patch.object(config, "load_scan_set", return_value=cfg), \
                patch.object(plt, "subplots") as plot:
            with self.assertRaises(ValueError):
                exec(compile(source("6e6eadc4"), str(NOTEBOOK), "exec"), namespace)
        plot.assert_not_called()


if __name__ == "__main__":
    unittest.main()
