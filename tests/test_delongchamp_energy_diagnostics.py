"""Shared q controls, direct-data summaries, and independent method review axes."""
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from rsoxs_unified_workup import anisotropy, config, delongchamp, plotting, workflow
from test_multi_polarization import product_fixture


def fixture():
    product = product_fixture((0, 90, 45, 135))
    results = delongchamp.calculate_delongchamp_anisotropy(product['configuration'], product['scans'])
    for index, source in enumerate(results.values()):
        # Deliberately distinct from the intensity means and pointwise A:
        # these diagnostics must consume the already-calculated A itself.
        source.anisotropy.values[:] = np.array([.2, -.4, .6, -.8, .1, -.2, .3, -.4])[None, :] + index * .01
        source.anisotropy.values[2, :] = np.nan
        source.pair_q_cap.values[0] = .015
    return product, results


class SummaryTests(unittest.TestCase):
    def test_shared_options_manual_mean_sum_signed_and_no_source_mutation(self):
        product, results = fixture()
        before = copy.deepcopy(results)
        for reduction in ('mean', 'sum'):
            for absolute in (True, False):
                summary = anisotropy.summarize_energy_diagnostics(
                    product['pointwise_anisotropy_results'], results, (.01, .035),
                    q_reduction=reduction, absolute_q_values=absolute,
                )
                original = anisotropy.summarize_pointwise_energy(
                    product['pointwise_anisotropy_results'], (.01, .035),
                    q_reduction=reduction, absolute_q_values=absolute,
                )
                for mode, pairs in original.items():
                    for pair, expected in pairs.items():
                        xr.testing.assert_identical(summary['pointwise'][mode][pair], expected)
                for pair, source in results.items():
                    window = source.anisotropy.where(source.eligible & (source.q <= source.pair_q_cap))
                    window = window.where((window.q >= .01) & (window.q <= .035), drop=True)
                    magnitude = abs(window) if absolute else window
                    expected = (magnitude.mean('q') if reduction == 'mean'
                                else magnitude.sum('q', min_count=1))
                    actual = summary['delongchamp'][pair]
                    xr.testing.assert_allclose(actual.q_reduced_anisotropy, expected)
                    self.assertTrue(np.isnan(actual.q_reduced_anisotropy.values[2]))
                    self.assertFalse(actual.attrs['periodic_fit_used'])
                    self.assertFalse(actual.attrs['chi_resolved_companion_available'])
                    self.assertEqual(actual.attrs['q_range_requested'], [.01, .035])
                    self.assertEqual(actual.attrs['q_reduction'], reduction)
                    self.assertEqual(int(actual.valid_q_count.values[0]), 1)
                    xr.testing.assert_identical(source, before[pair])

    def test_ineligible_and_nonfinite_bins_and_complete_window(self):
        product, results = fixture()
        for source in results.values():
            source.eligible.values[1, 1] = False
            source.anisotropy.values[1, 2] = np.inf
        summary = anisotropy.summarize_energy_diagnostics(
            product['pointwise_anisotropy_results'], results, (.01, .035),
            q_reduction='sum', require_complete_q_range=True,
        )
        for pair, ds in summary['delongchamp'].items():
            self.assertTrue(np.isnan(ds.q_reduced_anisotropy).all())
            self.assertFalse(ds.q_window_complete.any())
            self.assertEqual(int(ds.valid_q_count[1]), 1)
            # Coverage is allowed to differ across the two methods.
            self.assertGreater(int(summary['pointwise']['half_ring'][pair].valid_q_count[1]), 1)

    def test_bad_options_sources_pairs_and_grids_are_rejected(self):
        product, results = fixture()
        pointwise = product['pointwise_anisotropy_results']
        for options in ({'q_reduction': 'integral'}, {'absolute_q_values': 1},
                        {'require_complete_q_range': 'yes'}):
            with self.assertRaises(ValueError):
                anisotropy.summarize_energy_diagnostics(pointwise, results, (.01, .035), **options)
        for bounds in ((.1, .2), (.035, .01), (-1, .01), (np.nan, .03)):
            with self.assertRaises(ValueError):
                anisotropy.summarize_energy_diagnostics(pointwise, results, bounds)
        for case in ('source', 'version', 'pairs', 'q_grid', 'energy_grid', 'eligible'):
            modified = copy.deepcopy(results)
            first = next(iter(modified.values()))
            if case == 'source': first.attrs['source_product'] = 'fit'
            if case == 'version': first.attrs['selection_version'] = 'pooled'
            if case == 'pairs': modified.pop(next(iter(modified)))
            if case == 'q_grid': modified[next(iter(modified))] = first.assign_coords(q=first.q + 1e-7)
            if case == 'energy_grid': modified[next(iter(modified))] = first.assign_coords(energy=first.energy + .1)
            if case == 'eligible': first['eligible'] = first.eligible.astype(int)
            with self.subTest(case=case), self.assertRaises(ValueError):
                anisotropy.summarize_energy_diagnostics(pointwise, modified, (.01, .035))

    def test_skipped_method_is_explicitly_absent(self):
        product, _ = fixture()
        summary = anisotropy.summarize_energy_diagnostics(product['pointwise_anisotropy_results'], None, (.01, .035))
        self.assertIsNone(summary['delongchamp'])


class PlotTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(plt.close, 'all')

    def plot(self, summary, **options):
        figures = []
        with patch.object(plotting, 'show_named_figure', side_effect=lambda fig, name: figures.append((fig, name))), redirect_stdout(io.StringIO()):
            plotting.plot_pointwise_energy_diagnostics(
                summary['pointwise'], energy_markers_ev=[284.8, 286.],
                delongchamp_summary_results=summary['delongchamp'],
                **options,
            )
        return figures

    def test_three_rows_two_columns_independent_axes_correct_values_and_markers(self):
        product, results = fixture()
        summary = anisotropy.summarize_energy_diagnostics(product['pointwise_anisotropy_results'], results, (.01, .035))
        figures = self.plot(summary)
        self.assertEqual(len(figures), 2)
        for (fig, name), (pair, pointwise) in zip(figures, summary['pointwise']['half_ring'].items()):
            self.assertEqual(name, 'anisotropy-method-energy-diagnostics')
            self.assertEqual(len(fig.axes), 6)
            np.testing.assert_allclose(fig.get_size_inches(), (24., 10.))
            axes = np.asarray(fig.axes).reshape(3, 2)
            for row in range(3):
                for col in range(2):
                    self.assertEqual(list(axes[row, col].get_subplotspec().rowspan), [row])
                    self.assertEqual(list(axes[row, col].get_subplotspec().colspan), [col])
            for a, b in zip(fig.axes, fig.axes[1:]):
                self.assertFalse(a.get_shared_x_axes().joined(a, b))
                self.assertFalse(a.get_shared_y_axes().joined(a, b))
            np.testing.assert_allclose(axes[0, 0].lines[0].get_ydata(), pointwise.q_reduced_chi_mean, equal_nan=True)
            np.testing.assert_allclose(axes[1, 0].lines[0].get_ydata(), pointwise.q_reduced_mean_abs, equal_nan=True)
            np.testing.assert_allclose(axes[0, 1].lines[0].get_ydata(), summary['delongchamp'][pair].q_reduced_anisotropy, equal_nan=True)
            self.assertFalse(axes[1, 1].axison)
            self.assertEqual(len(axes[1, 1].lines), 0)
            self.assertIn('No χ-resolved companion', axes[1, 1].texts[0].get_text())
            for ax in (axes[0, 0], axes[1, 0], axes[0, 1], axes[2, 0], axes[2, 1]):
                self.assertEqual([line.get_xdata()[0] for line in ax.lines[-2:]], [284.8, 286.])
                self.assertTrue(all(line.get_linestyle() == ':' for line in ax.lines[-2:]))

    def test_zoom_uses_visible_energy_values_for_all_curves_without_changing_summary(self):
        product, results = fixture()
        summary = anisotropy.summarize_energy_diagnostics(product['pointwise_anisotropy_results'], results, (.01, .035))
        before = copy.deepcopy(summary)
        for mode in summary['pointwise'].values():
            for source in mode.values():
                source.q_reduced_chi_mean.values[0] = 1e6  # Outside the window.
        for fig, _ in self.plot(summary, energy_range_ev=(284., 287.)):
            for index in (0, 1, 2, 4, 5):
                ax = fig.axes[index]
                self.assertEqual(ax.get_xlim(), (284., 287.))
                np.testing.assert_array_equal(ax.lines[0].get_xdata(), [284.8, 286.])
            self.assertLess(fig.axes[0].get_ylim()[1], 1.)
        for pair, source in summary['delongchamp'].items():
            xr.testing.assert_identical(source, before['delongchamp'][pair])
        for mode in summary['pointwise'].values():
            for source in mode.values():
                self.assertEqual(float(source.q_reduced_chi_mean.values[0]), 1e6)

    def test_empty_zoom_is_labeled_and_invalid_bounds_stop_before_plotting(self):
        product, results = fixture()
        summary = anisotropy.summarize_energy_diagnostics(product['pointwise_anisotropy_results'], results, (.01, .035))
        for fig, _ in self.plot(summary, energy_range_ev=(528., 538.)):
            for index in (0, 1, 2, 4, 5):
                ax = fig.axes[index]
                self.assertEqual(ax.get_xlim(), (528., 538.))
                self.assertEqual(len(ax.lines[0].get_xdata()), 0)
                self.assertIn('No measured energies', ax.texts[0].get_text())
        for bounds in ((290., 282.), (np.nan, 292.), (282.,), (282., 282.)):
            with self.subTest(bounds=bounds), patch.object(plt, 'subplots') as create, self.assertRaises(ValueError):
                self.plot(summary, energy_range_ev=bounds)
            create.assert_not_called()

    def test_mismatched_settings_stop_before_creating_figures(self):
        product, results = fixture()
        for key, wrong in (('q_range_requested', [.01, .02]), ('q_range_selected', [.01, .02]),
                           ('q_reduction', 'sum'), ('absolute_q_values', False),
                           ('require_complete_q_range', True), ('selected_q_bin_count', 99)):
            summary = anisotropy.summarize_energy_diagnostics(product['pointwise_anisotropy_results'], results, (.01, .035))
            next(iter(summary['delongchamp'].values())).attrs[key] = wrong
            with self.subTest(key=key), patch.object(plt, 'subplots') as create, self.assertRaisesRegex(ValueError, 'both methods must share'):
                self.plot(summary)
            create.assert_not_called()

    def test_skipped_method_does_not_display_zero_or_fake_companion(self):
        product, _ = fixture()
        summary = anisotropy.summarize_energy_diagnostics(product['pointwise_anisotropy_results'], None, (.01, .035))
        for fig, _ in self.plot(summary):
            for index in (1, 5):
                self.assertEqual(len(fig.axes[index].lines), 0)
                self.assertIn('not calculated', fig.axes[index].texts[0].get_text())


class NotebookTests(unittest.TestCase):
    def test_summary_cell_uses_shared_settings_and_plot_rejects_recomputed_source(self):
        book = json.loads((Path(__file__).resolve().parents[1] / 'notebooks/workup.ipynb').read_text())
        cells = {c['id']: ''.join(c['source']) for c in book['cells']}
        product, results = fixture()
        cfg = product['configuration']
        cfg['processing']['plotting'] = {'energies_ev': [284.8, 286.]}
        from test_anisotropy_display_controls import namespace as window_namespace
        namespace = window_namespace(product)
        cfg = namespace['configuration']
        namespace.update(dict(SCAN_SET_ID='synthetic', scan=namespace['scan'], workflow=workflow,
                         delongchamp_results=results, _processed_settings=workflow.numerical_configuration(cfg))
        )
        with patch('importlib.reload', side_effect=lambda module: module), patch.object(config, 'load_scan_set', return_value=cfg), \
                patch.object(delongchamp, 'calculate_delongchamp_anisotropy', side_effect=AssertionError('no recalculation')), \
                patch.object(plt, 'figure', side_effect=AssertionError('no summary plots')):
            exec(cells['aa9e0194'], namespace)
        for pair, ds in namespace['pointwise_energy_summary_results'].items():
            other = namespace['delongchamp_energy_summary_results'][pair]
            for setting in ('q_range_requested', 'q_reduction', 'absolute_q_values', 'require_complete_q_range'):
                self.assertEqual(ds.attrs[setting], other.attrs[setting])
        namespace['delongchamp_results'] = copy.deepcopy(results)  # A newly calculated version.
        with patch('importlib.reload', side_effect=lambda module: module), patch.object(config, 'load_scan_set', return_value=cfg), \
                patch.object(plotting, 'plot_pointwise_energy_diagnostics') as plot, redirect_stdout(io.StringIO()), \
                self.assertRaisesRegex(RuntimeError, 'summaries missing or stale'):
            exec(cells['9bf167b4'], namespace)
        plot.assert_not_called()


if __name__ == '__main__':
    unittest.main()
