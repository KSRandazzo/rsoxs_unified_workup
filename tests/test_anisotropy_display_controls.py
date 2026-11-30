"""Notebook grouping, current settings, and display-only symmetric A colors."""
import ast
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from rsoxs_unified_workup import anisotropy, config, intensity, plotting, workflow, normalization, delongchamp, classic_anisotropy
from test_multi_polarization import product_fixture

NOTEBOOK = Path(__file__).resolve().parents[1] / 'notebooks/workup.ipynb'
CALC_IDS = ('f5297fe7', '6ff9bd7e', '328801ea', '12b11c99',
            '81412a85', '0c85cf88', 'cd1245a8', '4741c599', 'aa9e0194')
MAP_IDS = ('6ff9bd7e', '328801ea', '12b11c99', '4741c599', '9bf167b4')


def source(cell_id):
    book = json.loads(NOTEBOOK.read_text())
    return ''.join(next(c for c in book['cells'] if c['id'] == cell_id)['source'])


def namespace(arguments):
    cfg = deepcopy(arguments['configuration'])
    cfg['processing']['plotting'] = {'energies_ev': [284.8, 286.]}
    ns = deepcopy(arguments)
    cfg['processing']['normalization'] = {'chi_start_degrees': 90., 'chi_end_degrees': 270.}
    for record in ns['scans'].values():
        record['normalization'] = normalization.normalize_scan(record, cfg['processing'])
        record['intensity'] = intensity.calculate_ring_mean_intensities(record, cfg['processing'])
    ns['pointwise_anisotropy_results'] = anisotropy.build_pointwise_anisotropy_maps(cfg, ns['scans'])
    ns['chi_averaged_pointwise_results'] = anisotropy.average_pointwise_anisotropy(ns['pointwise_anisotropy_results'])
    ns['sector_anisotropy_results'] = anisotropy.calculate_sector_anisotropies(cfg, ns['scans'])
    ns['sector_averaged_anisotropy_results'] = anisotropy.average_sector_anisotropy(ns['sector_anisotropy_results'])
    ns['global_intensity_ratio_results'] = anisotropy.calculate_global_intensity_ratio(ns['pointwise_anisotropy_results'])
    ns.update(configuration=cfg, SCAN_SET_ID=cfg['scan_set']['scan_set_id'],
              scan=ns['scans'], np=np, workflow=workflow, workup_config=config,
              workup_plotting=plotting, load_scan_set=lambda _: deepcopy(cfg),
              NORMALIZATION_LABEL='χ=90°–270°')
    ns['_integrated_settings'] = workflow.stage_configuration(cfg, 'integration')
    ns['_normalized_settings'] = workflow.stage_configuration(cfg, 'normalization')
    ns['_flux_settings'] = workflow.stage_configuration(cfg, 'flux')
    ns['_processed_settings'] = workflow.numerical_configuration(cfg)
    ns['pointwise_energy_summary_results'] = anisotropy.summarize_pointwise_energy(
        ns['pointwise_anisotropy_results'], (.01, .03))
    return ns


def execute(cell_id, ns, vmax=None):
    if cell_id == '4741c599':
        ns.setdefault('delongchamp_results', delongchamp.calculate_delongchamp_anisotropy(ns['configuration'], ns['scan']))
        if 'classic_results' not in ns:
            ns['classic_results'] = classic_anisotropy.calculate_classic_anisotropy(ns['configuration'], ns['scan'], ns['delongchamp_results'])
        ns.setdefault('method3_energy_range', (282, 292))
    tree = ast.parse(source(cell_id))
    if vmax is not None:
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'VMAX' for t in node.targets):
                node.value = ast.Constant(vmax)
        ast.fix_missing_locations(tree)
    with patch('importlib.reload', side_effect=lambda module: module), redirect_stdout(io.StringIO()) as output:
        exec(compile(tree, str(NOTEBOOK), 'exec'), ns)
    return output.getvalue()


def compare(a, b):
    if isinstance(a, xr.DataArray):
        xr.testing.assert_identical(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            compare(a[key], b[key])
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            compare(x, y)
    else:
        assert a == b


class AnisotropyDisplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with redirect_stdout(io.StringIO()):
            cls.arguments = product_fixture((0, 90, 45, 135))

    def tearDown(self):
        plt.close('all')

    def test_limits_validate_positive_finite_scalars(self):
        self.assertEqual(plotting.symmetric_anisotropy_limits(.07), (-.07, .07))
        self.assertEqual(plotting.symmetric_anisotropy_limits(np.float64(.2)), (-.2, .2))
        for value in (0, -.1, True, np.bool_(True), float('nan'), float('inf'), '0.15', [.15]):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'VMAX'):
                plotting.symmetric_anisotropy_limits(value)

    def test_every_A_map_cell_has_explicit_manual_control(self):
        for cell_id in MAP_IDS:
            tree = ast.parse(source(cell_id))
            assignments = [n for n in tree.body if isinstance(n, ast.Assign)
                           and any(isinstance(t, ast.Name) and t.id == 'VMAX' for t in n.targets)]
            self.assertEqual(len(assignments), 1, cell_id)
            self.assertIn('symmetric_anisotropy_limits(VMAX)', source(cell_id))

    def test_combined_cells_load_once_and_numerical_changes_block(self):
        plot_names = ('plot_ring_mean_intensity_review', 'plot_pointwise_anisotropy_review',
                      'plot_chi_averaged_pointwise_review', 'plot_sector_anisotropy_review',
                      'plot_anisotropy_sector_overlays', 'plot_sector_averaged_anisotropy_review',
                      'plot_global_intensity_ratio_review', 'plot_anisotropy_method_comparison',
                      'plot_anisotropy_robustness_overview')
        for cell_id in CALC_IDS:
            ns = namespace(self.arguments)
            changed = deepcopy(ns['configuration'])
            # Normalization changes are caught by intensity's stage checks
            # and by the anisotropy cells' full processed-settings check.
            changed['processing']['normalization']['half_ring_halfwidth_degrees'] = 80.
            with ExitStack() as stack:
                load = stack.enter_context(patch.object(config, 'load_scan_set', return_value=changed))
                plots = [stack.enter_context(patch.object(plotting, name)) for name in plot_names]
                with self.subTest(cell=cell_id), self.assertRaises(RuntimeError):
                    execute(cell_id, ns)
                load.assert_called_once_with(ns['SCAN_SET_ID'])
                for plot in plots:
                    plot.assert_not_called()

    def test_fresh_plot_energies_used_and_calculation_products_unchanged(self):
        products = {'6ff9bd7e': 'pointwise_anisotropy_results', '328801ea': 'chi_averaged_pointwise_results',
                    '12b11c99': 'sector_anisotropy_results', '0c85cf88': 'sector_averaged_anisotropy_results',
                    'cd1245a8': 'global_intensity_ratio_results'}
        plot_names = ('plot_ring_mean_intensity_review', 'plot_pointwise_anisotropy_review',
                      'plot_chi_averaged_pointwise_review', 'plot_sector_anisotropy_review',
                      'plot_anisotropy_sector_overlays', 'plot_sector_averaged_anisotropy_review',
                      'plot_global_intensity_ratio_review', 'plot_anisotropy_method_comparison',
                      'plot_anisotropy_robustness_overview')
        for cell_id in CALC_IDS[:-1]:
            ns = namespace(self.arguments)
            fresh = deepcopy(ns['configuration'])
            fresh['processing']['plotting']['energies_ev'] = [286.]
            expected = deepcopy(ns.get(products.get(cell_id)))
            expected_intensity = {pol: deepcopy(record['intensity']) for pol, record in ns['scan'].items()}
            with ExitStack() as stack:
                load = stack.enter_context(patch.object(config, 'load_scan_set', return_value=fresh))
                plots = {name: stack.enter_context(patch.object(plotting, name)) for name in plot_names}
                execute(cell_id, ns, vmax=.07 if cell_id in MAP_IDS else None)
                load.assert_called_once()
                self.assertIs(ns['configuration'], fresh)
                if cell_id in products:
                    compare(expected, ns[products[cell_id]])
                if cell_id == 'f5297fe7':
                    for pol, record in ns['scan'].items():
                        compare(expected_intensity[pol], record['intensity'])
                for plot in plots.values():
                    for call in plot.call_args_list:
                        if 'processing' in call.kwargs:
                            self.assertIs(call.kwargs['processing'], fresh['processing'])

    def test_robustness_maps_share_one_colorbar_and_do_not_clip_data(self):
        ns = namespace(self.arguments)
        before = deepcopy(ns['chi_averaged_pointwise_results'])
        figures = []
        with redirect_stdout(io.StringIO()), patch.object(plt, 'show', side_effect=lambda: figures.append(plt.gcf())), \
                patch.object(plt, 'close'):
            plotting.plot_anisotropy_robustness_overview(
                ns['chi_averaged_pointwise_results'], ns['sector_averaged_anisotropy_results'],
                ns['global_intensity_ratio_results'], anisotropy_limit=.001)
        self.assertEqual(len(figures), 2)
        for fig in figures:
            self.assertEqual(len(fig.axes), 4)  # Three A maps, one shared colorbar.
            for ax in fig.axes[:3]:
                self.assertEqual(ax.collections[0].get_clim(), (-.001, .001))
        compare(before, ns['chi_averaged_pointwise_results'])

    def test_pointwise_and_chi_average_limits_leave_other_quantities_separate(self):
        ns = namespace(self.arguments)
        for cell_id in ('6ff9bd7e', '328801ea', '12b11c99'):
            figures = []
            with patch.object(config, 'load_scan_set', return_value=ns['configuration']), \
                    patch.object(plt, 'show', side_effect=lambda: figures.append(plt.gcf())), patch.object(plt, 'close'):
                execute(cell_id, ns, vmax=.07)
            self.assertTrue(figures)
            for fig in figures:
                if cell_id == '6ff9bd7e':
                    self.assertEqual(fig.axes[3].collections[0].get_clim(), (-.07, .07))
                    self.assertEqual(fig.axes[2].collections[0].get_clim(), (-.15, .15))
                    self.assertNotEqual(fig.axes[0].collections[0].get_clim(), (-.07, .07))
                elif cell_id == '328801ea':
                    self.assertEqual(fig.axes[0].collections[0].get_clim(), (-.07, .07))
                    self.assertEqual(len(fig.axes), 4)
                else:
                    self.assertEqual(len(fig.axes), len(ns['sector_anisotropy_results']) + 1)
                    for ax in fig.axes[:-1]:
                        self.assertEqual(ax.collections[0].get_clim(), (-.07, .07))
            plt.close('all')

    def test_energy_window_cell_shares_colorbar_across_pairs_and_retains_markers(self):
        ns = namespace(self.arguments)
        ns['configuration']['scan_set']['energy_region'] = 'C'
        ns['_processed_settings'] = workflow.numerical_configuration(ns['configuration'])
        figures = []
        with patch.object(config, 'load_scan_set', return_value=ns['configuration']), \
                patch.object(plotting, 'plot_pointwise_energy_diagnostics'), \
                patch.object(plt, 'show', side_effect=lambda: figures.append(plt.gcf())), patch.object(plt, 'close'):
            execute('9bf167b4', ns, vmax=.07)
        self.assertEqual(len(figures), 1)
        self.assertEqual(len(figures[0].axes), 5)  # Two maps, two trace axes, one colorbar.
        for ax in figures[0].axes[:4:2]:  # Map is the left-hand panel in each pair's row.
            self.assertEqual(ax.collections[0].get_clim(), (-.07, .07))
            self.assertEqual(ax.get_ylim(), (282., 292.))
            self.assertEqual([float(line.get_ydata()[0]) for line in ax.lines], [284.8, 286.])

    def test_plot_only_refresh_passes_limit_without_numerical_calls(self):
        ns = namespace(self.arguments)
        names = ('plot_raw_frames', 'plot_saturation_overlays', 'plot_final_masked_frames', 'plot_integration_review',
                 'plot_dark_integration_review', 'plot_normalization_review', 'plot_flux_correction_review',
                 'plot_ring_mean_intensity_review', 'plot_pointwise_anisotropy_review',
                 'plot_chi_averaged_pointwise_review', 'plot_sector_anisotropy_review',
                 'plot_anisotropy_sector_overlays', 'plot_sector_averaged_anisotropy_review',
                 'plot_global_intensity_ratio_review', 'plot_anisotropy_method_comparison')
        with ExitStack() as stack:
            mocks = {name: stack.enter_context(patch.object(plotting, name)) for name in names}
            plotting.refresh_selected_energy_reviews(ns['configuration'], ns['scan'],
                ns['pointwise_anisotropy_results'], ns['chi_averaged_pointwise_results'],
                ns['sector_anisotropy_results'], ns['sector_averaged_anisotropy_results'],
                ns['global_intensity_ratio_results'], include_image_reviews=False, anisotropy_limit=.07)
        self.assertEqual(mocks['plot_pointwise_anisotropy_review'].call_args.kwargs['anisotropy_limit'], .07)
        self.assertEqual(mocks['plot_chi_averaged_pointwise_review'].call_args.kwargs['anisotropy_limit'], .07)
        self.assertEqual(mocks['plot_sector_anisotropy_review'].call_args.kwargs, {'vmin': -.07, 'vmax': .07})


if __name__ == '__main__':
    unittest.main()
