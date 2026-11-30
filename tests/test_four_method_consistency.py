"""Four-method review uses existing measured A without recalculation."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from rsoxs_unified_workup import delongchamp, plotting, classic_anisotropy
from test_multi_polarization import product_fixture
from test_anisotropy_display_controls import namespace, execute

class FourMethodTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_maps_four_panels_shared_limits_and_unchanged_cross_ratio(self):
        for pols in ((0, 90), (0, 90, 45, 135)):
            args = product_fixture(pols)
            results = delongchamp.calculate_delongchamp_anisotropy(args['configuration'], args['scans'])
            original = deepcopy(results)
            for mode in ('full_ring', 'half_ring'):
                figures = []
                with patch.object(plotting, 'show_named_figure', side_effect=lambda fig, name: figures.append(fig)):
                    plotting.plot_anisotropy_robustness_overview(
                        args['chi_averaged_pointwise_results'], args['sector_averaged_anisotropy_results'],
                        args['global_intensity_ratio_results'], normalization_mode=mode,
                        anisotropy_limit=.07, delongchamp_results=results)
                self.assertEqual(len(figures), len(results))
                for fig, (pair, data) in zip(figures, results.items()):
                    self.assertEqual(len(fig.axes), 5)
                    for ax in fig.axes[:4]:
                        self.assertEqual(ax.collections[0].get_clim(), (-.07, .07))
                    np.testing.assert_allclose(
                        np.ma.filled(fig.axes[3].collections[0].get_array(), np.nan).reshape(data['anisotropy'].shape),
                        data['anisotropy'].values, equal_nan=True)
                    self.assertIn('No ring normalization', fig.axes[3].get_title())
            for pair in results:
                xr.testing.assert_identical(results[pair], original[pair])

    def test_notebook_passes_existing_result_and_has_new_order(self):
        args = product_fixture((0, 90))
        ns = namespace(args)
        result = delongchamp.calculate_delongchamp_anisotropy(ns['configuration'], ns['scan'])
        ns['delongchamp_results'] = result
        ns['classic_anisotropy'] = classic_anisotropy
        ns['classic_results'] = {pair: {'3a': data} for pair, data in result.items()}
        ns['method3_energy_range'] = (282, 292)
        with patch.object(ns['workup_config'], 'load_scan_set', return_value=ns['configuration']), patch.object(classic_anisotropy, 'plot_consistency') as maps:
            execute('4741c599', ns)
        self.assertEqual(maps.call_count, 1)
        methods = maps.call_args.args[0]
        self.assertIs(methods[0][1], ns['chi_averaged_pointwise_results'])
        self.assertIs(methods[1][1], result)
        self.assertEqual([label.split(':')[0] for label, _ in methods], ['1a', '2', '3a'])
        book = json.loads((Path(__file__).resolve().parents[1] / 'notebooks/workup.ipynb').read_text())
        ids = [c['id'] for c in book['cells']]
        i = ids.index('4741c599')
        self.assertEqual(ids[i-2:i+3], ['classic-sector-consistency-review', 'c8b07b87', '4741c599', 'q-window-energy-summary-notes', 'aa9e0194'])
        self.assertLess(ids.index('method-1-consistency-review'), ids.index('delongchamp-method-review'))

    def test_curves_exact_existing_cross_ratio(self):
        args = product_fixture((0, 90))
        ns = namespace(args)
        result = delongchamp.calculate_delongchamp_anisotropy(ns['configuration'], ns['scan'])
        figures = []
        with patch.object(plotting, 'show_named_figure', side_effect=lambda fig, name: figures.append(fig)):
            plotting.plot_anisotropy_method_comparison(
                ns['scan'], ns['chi_averaged_pointwise_results'], ns['sector_averaged_anisotropy_results'],
                ns['global_intensity_ratio_results'],
                ns['configuration']['processing'], delongchamp_results=result)
        data = next(iter(result.values()))['anisotropy']
        for ax in figures[0].axes:
            energy = float(ax.get_title().split('=')[1].split()[0])
            self.assertIn('DeLongchamp', ax.lines[3].get_label())
            np.testing.assert_allclose(ax.lines[3].get_ydata(), data.sel(energy=energy).values, equal_nan=True)

    def test_wrong_source_rejected(self):
        args = product_fixture((0, 90))
        results = delongchamp.calculate_delongchamp_anisotropy(args['configuration'], args['scans'])
        next(iter(results.values())).attrs['source_product'] = 'fit'
        with self.assertRaisesRegex(ValueError, 'measured DeLongchamp'):
            plotting.plot_anisotropy_robustness_overview(
                args['chi_averaged_pointwise_results'], args['sector_averaged_anisotropy_results'],
                args['global_intensity_ratio_results'], delongchamp_results=results)
