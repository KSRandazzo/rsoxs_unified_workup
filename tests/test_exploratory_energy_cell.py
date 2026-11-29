"""Exploration reads measured chi means and draws only maps plus energy traces."""
import ast
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from rsoxs_unified_workup import config, plotting, workflow

NOTEBOOK = Path(__file__).resolve().parents[1] / 'notebooks/workup.ipynb'


def cell():
    book = json.loads(NOTEBOOK.read_text())
    return ''.join(next(c for c in book['cells'] if c['id'] == '9bf167b4')['source'])


def fixture(region='C', pairs=2, scan_type='long'):
    energies = np.array([282., 284.75, 286., 292.]) if region == 'C' else np.array([528., 532., 535., 538.])
    requested = [284.8, 286.] if region == 'C' else [532., 535.]
    cfg = {'scan_set': {'scan_set_id': 'example', 'energy_region': region, 'scan_type': scan_type},
           'scans': [], 'polarization_pairs': [], 'anisotropy_sectors': [],
           'processing': {'plotting': {'energies_ev': requested},
                          'beam_center_fit': {'fit_energy': float(energies[0])}}}
    maps = {}
    scans = {}
    for index in range(pairs):
        q = np.array([.01, .02, .03]) + index * 1e-5
        raw = np.array([[.02, .01, np.nan], [.09, -.07, np.nan],
                        [.03, -.01, .04], [-.02, 0., np.nan]]) + index * .001
        values = xr.DataArray(
            raw, dims=('energy', 'q'), coords={'energy': energies, 'q': q},
            attrs={'q_cap_applied': True, 'aggregation_method': 'mean_pointwise_anisotropy'})
        # One transposed source exercises dimension-order independence.
        maps[f'pair_{index}'] = {'anisotropy': values.transpose('q', 'energy') if index else values}
        scans[index] = {'scan_id': 42 + index, 'scan_type': scan_type,
                        'data': xr.DataArray(np.zeros(len(energies)), dims='energy', coords={'energy': energies})}
    return dict(configuration=cfg, scan=scans, SCAN_SET_ID='example', NORMALIZATION_MODE='half_ring',
                chi_averaged_pointwise_results={'half_ring': maps}, pointwise_energy_summary_results={}, workflow=workflow,
                _processed_settings=workflow.numerical_configuration(cfg), _anisotropy_review={'old': True})


def execute(ns, vmax=.07):
    tree = ast.parse(cell())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'VMAX' for t in node.targets):
            node.value = ast.Constant(vmax)
    ast.fix_missing_locations(tree)
    figures = []
    with patch('importlib.reload', side_effect=lambda module: module), \
            patch.object(config, 'load_scan_set', return_value=ns['configuration']) as loader, \
            patch.object(plotting, 'plot_pointwise_energy_diagnostics') as diagnostics, \
            patch.object(plt, 'show', side_effect=lambda: figures.append(plt.gcf())), \
            patch.object(plt, 'close'), redirect_stdout(io.StringIO()) as output:
        exec(compile(tree, str(NOTEBOOK), 'exec'), ns)
    loader.assert_called_once_with(ns['SCAN_SET_ID'])
    diagnostics.assert_called_once_with(ns['pointwise_energy_summary_results'],
                                       normalization_mode=ns['NORMALIZATION_MODE'],
                                       energy_markers_ev=ns['ENERGY_MARKERS_EV'],
                                       delongchamp_summary_results=ns.get('delongchamp_energy_summary_results'),
                                       energy_range_ev=ns['energy_range'])
    return figures, output.getvalue()


class ExploratoryEnergyCellTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_diagnostics_then_combined_maps_traces_correct_bounds_and_shared_bar(self):
        for region, bounds in [('C', (282., 292.)), ('O', (528., 538.))]:
            for pairs in (1, 2):
                with self.subTest(region=region, pairs=pairs):
                    ns = fixture(region, pairs)
                    before = deepcopy(ns['chi_averaged_pointwise_results'])
                    figures, output = execute(ns)
                    self.assertEqual(len(figures), 1)  # The diagnostics call is mocked separately.
                    self.assertEqual(len(figures[0].axes), 2 * pairs + 1)
                    for ax in figures[0].axes[:2 * pairs:2]:
                        self.assertEqual(ax.get_ylim(), bounds)
                        self.assertEqual(ax.collections[0].get_clim(), (-.07, .07))
                        markers = [float(line.get_ydata()[0]) for line in ax.lines]
                        self.assertEqual(markers, ns['ENERGY_MARKERS_EV'])
                        self.assertTrue(all(line.get_linestyle() == ':' for line in ax.lines))
                    for ax, (pair_id, result) in zip(figures[0].axes[1:2 * pairs:2], before['half_ring'].items()):
                        values = result['anisotropy'].transpose('energy', 'q').sortby('energy')
                        for line, requested in zip(ax.lines, ns['ENERGY_MARKERS_EV']):
                            index = int(np.argmin(abs(values.energy.values - requested)))
                            np.testing.assert_array_equal(line.get_xdata(), values.q.values)
                            np.testing.assert_array_equal(line.get_ydata(), values.isel(energy=index).values)
                        xr.testing.assert_identical(result['anisotropy'], ns['chi_averaged_pointwise_results']['half_ring'][pair_id]['anisotropy'])
                    for row in range(pairs):
                        map_ax, trace_ax = figures[0].axes[2 * row:2 * row + 2]
                        self.assertTrue(map_ax.get_shared_x_axes().joined(map_ax, trace_ax))
                        self.assertFalse(map_ax.get_shared_y_axes().joined(map_ax, trace_ax))
                        self.assertEqual(map_ax.get_subplotspec().rowspan.start, row)
                        self.assertEqual(trace_ax.get_subplotspec().rowspan.start, row)
                        self.assertEqual(map_ax.get_subplotspec().colspan.start, 0)
                        self.assertEqual(trace_ax.get_subplotspec().colspan.start, 1)
                    self.assertNotIn('_anisotropy_review', ns)
                    if region == 'C':
                        self.assertIn('requested 284.8 eV → selected 284.75 eV', output)
                    plt.close('all')

    def test_duplicate_removed_no_broad_refresh_or_calculations(self):
        src = cell()
        book = json.loads(NOTEBOOK.read_text())
        ids = [c['id'] for c in book['cells']]
        self.assertNotIn('shared-energy-selection', ids)
        self.assertEqual(ids[ids.index('9bf167b4') - 1], 'shared-energy-selection-notes')
        for forbidden in ('refresh_selected_energy_reviews',
                          'sector_anisotropy_results', 'global_intensity_ratio_results',
                          'saturation_masks',
                          'fit_', 'open_zarr', 'save_'):
            self.assertNotIn(forbidden, src)
        # A globals().get string may identify the source for a cheap stale
        # check, but the plot-only cell must not read the raw pointwise map.
        self.assertFalse(any(isinstance(node, ast.Name) and node.id == 'pointwise_anisotropy_results'
                             for node in ast.walk(ast.parse(src))))
        ns = fixture()
        self.assertEqual(len(execute(ns)[0]), 1)

    def test_current_settings_and_vmax_guard_before_plots(self):
        ns = fixture()
        ns['configuration']['processing']['normalization'] = {'changed': True}
        with patch.object(plt, 'subplots') as plots, self.assertRaisesRegex(RuntimeError, 'Numerical configuration changed'):
            execute(ns)
        plots.assert_not_called()
        ns = fixture()
        with patch.object(plt, 'subplots') as plots, self.assertRaisesRegex(ValueError, 'VMAX'):
            execute(ns, vmax=-.1)
        plots.assert_not_called()

    def test_outside_map_window_traces_still_shown(self):
        ns = fixture()
        ns['configuration']['processing']['plotting']['energies_ev'] = [299.]
        for record in ns['scan'].values():
            record['data'] = record['data'].assign_coords(energy=[282., 284.75, 286., 299.])
        for result in ns['chi_averaged_pointwise_results']['half_ring'].values():
            result['anisotropy'] = result['anisotropy'].assign_coords(energy=[282., 284.75, 286., 299.])
        figures, _ = execute(ns)
        pairs = len(ns['chi_averaged_pointwise_results']['half_ring'])
        for ax in figures[0].axes[:2 * pairs:2]:
            self.assertEqual(ax.get_ylim(), (282., 292.))
            self.assertEqual([float(line.get_ydata()[0]) for line in ax.lines], [282.])
        for ax in figures[0].axes[1:2 * pairs:2]:
            self.assertIn('299 eV', [line.get_label() for line in ax.lines])

    def test_missing_or_incompatible_map_is_rejected(self):
        ns = fixture()
        ns['chi_averaged_pointwise_results']['half_ring'] = {}
        with self.assertRaisesRegex(ValueError, 'No chi-averaged'):
            execute(ns)
        ns = fixture()
        for result in ns['chi_averaged_pointwise_results']['half_ring'].values():
            result['anisotropy'] = result['anisotropy'].assign_coords(energy=[280., 281., 282., 283.])
        with self.assertRaisesRegex(ValueError, 'outside the chi-averaged map'):
            execute(ns)

    def test_headings_describe_the_actual_calculation_and_plotting_cells(self):
        book = json.loads(NOTEBOOK.read_text())
        cells = {c['id']: ''.join(c['source']) for c in book['cells']}
        self.assertIn('Calculate q-window energy summaries (no plots)', cells['q-window-energy-summary-notes'])
        self.assertIn('It does not make any figures', cells['q-window-energy-summary-notes'])
        calls = [n for n in ast.walk(ast.parse(cells['aa9e0194'])) if isinstance(n, ast.Call)]
        self.assertFalse(any(isinstance(n.func, ast.Attribute) and n.func.attr.startswith('plot') for n in calls))
        self.assertIn('Plot energy diagnostics, maps, and A(q) traces', cells['shared-energy-selection-notes'])
        self.assertIn('on the left', cells['shared-energy-selection-notes'])
        self.assertIn('on the right', cells['shared-energy-selection-notes'])
        self.assertNotIn('map above', cells['shared-energy-selection-notes'])
        self.assertIn('does not calculate or plot', cells['c8b07b87'])
        self.assertNotIn('selected-energy refresh cell', cells['65761ab6'])


if __name__ == '__main__':
    unittest.main()
