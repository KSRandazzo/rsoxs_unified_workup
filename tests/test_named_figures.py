"""Named PNG outputs, including a real inline formatter and unchanged pixels."""

import ast
import base64
import copy
import hashlib
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt

from rsoxs_unified_workup import figures, plotting
import test_figure_archive as archive_tests

PNG = archive_tests.PNG


class NamedArchiveTests(unittest.TestCase):
    # Reuse the original archive fixture, not its test methods.
    setUp = archive_tests.FigureArchiveTests.setUp
    write_notebook = archive_tests.FigureArchiveTests.write_notebook
    archive = archive_tests.FigureArchiveTests.archive
    assert_no_archive = archive_tests.FigureArchiveTests.assert_no_archive

    def name_output(self, index=0, name="dark-frame-histograms", context="Scan 67456"):
        self.notebook["cells"][0]["outputs"][index]["metadata"][figures.FIGURE_METADATA_KEY] = {
            "name": name, "context": context,
        }

    def test_named_archive_keeps_pixels_export_and_cell_identity(self):
        self.name_output()
        self.name_output(1, name="pointwise-anisotropy-energy-map-and-q-traces",
                         context="DS_EB1A_pair_0_90 | half_ring")
        self.write_notebook()
        export_before = {p.relative_to(self.export): p.read_bytes()
                         for p in self.export.rglob("*") if p.is_file()}
        notebook_before = self.notebook_path.read_bytes()
        summary = self.archive()
        folder = self.export / "figures"
        index = json.loads((folder / "figure_manifest.json").read_text())
        names = [item["filename"] for item in index["figures"]]
        self.assertEqual(names, [
            "dark-frame-histograms__scan-67456.png",
            "pointwise-anisotropy-energy-map-and-q-traces__ds_eb1a_pair_0_90-half_ring.png",
        ])
        self.assertEqual(summary["figure_count"], 2)
        self.assertEqual((folder / "workup.ipynb").read_bytes(), notebook_before)
        for item in index["figures"]:
            self.assertEqual((folder / item["filename"]).read_bytes(), PNG)
            self.assertEqual(item["sha256"], hashlib.sha256(PNG).hexdigest())
            self.assertEqual(item["cell_id"], "plot-cell")
            self.assertEqual(item["naming_source"], "output_metadata")
            self.assertTrue(item["figure_name"])
        for relative, original in export_before.items():
            self.assertEqual((self.export / relative).read_bytes(), original)

    def test_legacy_outputs_keep_original_filenames(self):
        images, _ = figures._png_outputs(self.notebook)
        self.assertEqual([info["filename"] for _, info in images], [
            "cell_001_output_001.png", "cell_001_output_002.png",
        ])
        self.assertTrue(all(info["naming_source"] == "legacy_cell_output"
                            for _, info in images))

    def test_repeated_names_are_distinct_and_case_insensitive(self):
        self.name_output(name="Dark masks", context="")
        self.name_output(1, name="DARK masks", context="")
        cell = copy.deepcopy(self.notebook["cells"][0])
        cell["outputs"] = [cell["outputs"][0]]
        self.notebook["cells"].append(cell)
        images, _ = figures._png_outputs(self.notebook)
        self.assertEqual([info["filename"] for _, info in images], [
            "dark-masks.png", "dark-masks--02.png", "dark-masks--03.png",
        ])

    def test_safe_paths_and_long_context_hashes(self):
        self.name_output(name="../χ mask / 90°", context="../../" + "pair " * 60 + "one")
        self.name_output(1, name="../χ mask / 90°", context="../../" + "pair " * 60 + "two")
        images, _ = figures._png_outputs(self.notebook)
        names = [info["filename"] for _, info in images]
        self.assertNotEqual(*names)
        for name in names:
            self.assertEqual(Path(name).name, name)
            self.assertLess(len(name), 200)
            self.assertTrue(name.startswith("chi-mask-90deg__"))

    def test_invalid_naming_metadata_refuses_archive(self):
        for info in ("wrong", {}, {"name": " "}, {"name": 3},
                     {"name": "valid", "context": []}, {"name": "☃"}):
            with self.subTest(info=info):
                self.notebook["cells"][0]["outputs"][0]["metadata"][figures.FIGURE_METADATA_KEY] = info
                self.write_notebook()
                with self.assertRaises(ValueError):
                    self.archive()
                self.assert_no_archive()


class NamedDisplayTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(plt.close, "all")

    def test_agg_show_and_existing_titles_data_are_preserved(self):
        fig, ax = plt.subplots()
        ax.plot([1, 2], [3, 4])
        ax.set_title("Pair 0°/90°")
        fig.suptitle("Review at 284.8 eV")
        with patch("matplotlib.get_backend", return_value="Agg"), patch.object(plt, "show") as show:
            info = figures.show_named_figure(fig, "chi-averaged-pointwise-anisotropy")
        show.assert_called_once_with()
        self.assertEqual(info["context"], "Review at 284.8 eV | Pair 0°/90°")
        self.assertEqual(ax.get_title(), "Pair 0°/90°")
        self.assertEqual(list(ax.lines[0].get_ydata()), [3, 4])
        self.assertEqual(fig.get_label(), info["name"])
        self.assertTrue(plt.fignum_exists(fig.number))

    def test_inline_metadata_and_close_behavior(self):
        from matplotlib_inline.backend_inline import InlineBackend
        fig, ax = plt.subplots()
        ax.set_title("Existing title")
        backend = InlineBackend.instance()
        previous = backend.close_figures
        self.addCleanup(setattr, backend, "close_figures", previous)
        backend.close_figures = True
        with patch("matplotlib.get_backend", return_value="module://matplotlib_inline.backend_inline"), \
             patch("IPython.display.display") as display:
            figures.show_named_figure(fig, "preview", context="Scan 67456")
        metadata = display.call_args.kwargs["metadata"]
        self.assertEqual(metadata[figures.FIGURE_METADATA_KEY], {
            "name": "preview", "context": "Scan 67456",
        })
        self.assertFalse(plt.fignum_exists(fig.number))
        self.assertEqual(ax.get_title(), "Existing title")

    def test_transparent_inline_background_metadata_is_retained(self):
        fig, _ = plt.subplots()
        with patch("matplotlib.get_backend", return_value="module://matplotlib_inline.backend_inline"), \
             patch("matplotlib_inline.backend_inline._fetch_figure_metadata",
                   return_value={"needs_background": "dark"}), \
             patch("IPython.display.display") as display:
            figures.show_named_figure(fig, "dark-background-review")
        self.assertEqual(display.call_args.kwargs["metadata"]["needs_background"], "dark")

    def test_inline_open_figure_is_not_redisplayed_at_end_of_cell(self):
        from matplotlib_inline import backend_inline
        backend = backend_inline.InlineBackend.instance()
        previous = backend.close_figures
        queue = list(backend_inline.show._to_draw)
        draw_called = backend_inline.show._draw_called
        self.addCleanup(setattr, backend, "close_figures", previous)
        self.addCleanup(setattr, backend_inline.show, "_to_draw", queue)
        self.addCleanup(setattr, backend_inline.show, "_draw_called", draw_called)
        backend.close_figures = False
        fig, _ = plt.subplots()
        other, _ = plt.subplots()
        backend_inline.show._to_draw = [fig, other]
        backend_inline.show._draw_called = True
        with patch("matplotlib.get_backend", return_value="module://matplotlib_inline.backend_inline"), \
             patch("IPython.display.display") as display, \
             patch.object(backend_inline, "display") as automatic_display:
            figures.show_named_figure(fig, "selected-figure")
            self.assertTrue(plt.fignum_exists(fig.number))
            self.assertEqual(backend_inline.show._to_draw, [other])
            backend_inline.flush_figures()
        display.assert_called_once()
        automatic_display.assert_called_once()
        self.assertIs(automatic_display.call_args.args[0], other)

    def test_actual_inline_png_capture_keeps_pixels_and_name(self):
        from IPython.core.interactiveshell import InteractiveShell
        from IPython.utils.capture import capture_output
        from matplotlib_inline.backend_inline import set_matplotlib_formats
        shell = InteractiveShell.instance()
        png_formatter = shell.display_formatter.formatters["image/png"]
        previous = png_formatter.type_printers.copy()
        self.addCleanup(setattr, png_formatter, "type_printers", previous)
        set_matplotlib_formats("png")
        fig, ax = plt.subplots()
        ax.plot([1., 2.], [0.1, -0.1])
        ax.set_title("Pair 0/90; 284.8 eV")
        original_data, _ = shell.display_formatter.format(fig)
        with patch("matplotlib.get_backend", return_value="module://matplotlib_inline.backend_inline"), \
             capture_output(display=True) as captured:
            figures.show_named_figure(fig, "pointwise-anisotropy-q-traces")
        self.assertEqual(len(captured.outputs), 1)
        output = captured.outputs[0]
        self.assertIn("image/png", output.data)
        self.assertEqual(output.data["image/png"], original_data["image/png"])
        notebook = {"cells": [{"id": "real-inline-plot", "outputs": [{
            "output_type": "display_data", "data": output.data,
            "metadata": output.metadata,
        }]}]}
        images, _ = figures._png_outputs(notebook)
        self.assertEqual(images[0][1]["filename"],
                         "pointwise-anisotropy-q-traces__pair-0-90-284-8-ev.png")
        self.assertEqual(images[0][0], base64.b64decode(original_data["image/png"]))

    def test_bad_display_names_and_context(self):
        fig, _ = plt.subplots()
        for name in (None, "", " ", 12):
            with self.subTest(name=name), self.assertRaises(ValueError):
                figures.show_named_figure(fig, name)
        with self.assertRaises(ValueError):
            figures.show_named_figure(fig, "valid", context=3)

    def test_all_library_and_notebook_show_sites_are_named(self):
        tree = ast.parse(Path(plotting.__file__).read_text())
        named = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == "show_named_figure"]
        self.assertEqual(len(named), 31)
        for node in named:
            if isinstance(node.args[1], ast.JoinedStr):
                self.assertEqual(node.args[1].values[0].value, "delongchamp-single-wedge-review-")
                continue
            self.assertIsInstance(node.args[1], ast.Constant)
            self.assertTrue(node.args[1].value)
        self.assertFalse(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                             and isinstance(node.func.value, ast.Name)
                             and node.func.value.id == "plt" and node.func.attr == "show"
                             for node in ast.walk(tree)))
        notebook = json.loads((Path(__file__).resolve().parents[1] / "notebooks" / "workup.ipynb").read_text())
        names = []
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            tree = ast.parse("".join(cell["source"]))
            names.extend(node.args[1].value for node in ast.walk(tree)
                         if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                         and node.func.id == "show_named_figure")
        self.assertEqual(names, ["beam-center-fringe-preview",
                                 "pointwise-anisotropy-energy-map-and-q-traces",
                                 "delongchamp-anisotropy-energy-map-and-q-traces"])


if __name__ == "__main__":
    unittest.main()
