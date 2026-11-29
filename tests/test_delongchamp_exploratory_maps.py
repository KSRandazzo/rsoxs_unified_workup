"""Separate direct DeLongchamp map/trace review without source recalculation."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from rsoxs_unified_workup import delongchamp
from test_exploratory_energy_cell import fixture, execute
from test_multi_polarization import product_fixture
from test_anisotropy_display_controls import namespace


def add_cross_ratio(ns):
    ns['delongchamp_results'] = {
        pair: xr.Dataset({'anisotropy': (-2 * data['anisotropy']).copy(deep=True)}, attrs={
            'source_product': 'integration.clean', 'aggregation_method': 'delongchamp_cross_ratio',
            'q_cap_applied': True,
        }) for pair, data in ns['chi_averaged_pointwise_results']['half_ring'].items()
    }
    return ns


class DeLongchampMapTraceTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_carbon_oxygen_separate_figures_native_grids_shared_own_bar_and_direct_traces(self):
        for region, bounds in (('C', (282., 292.)), ('O', (528., 538.))):
            for pairs in (1, 2):
                ns = add_cross_ratio(fixture(region, pairs))
                before = deepcopy(ns['delongchamp_results'])
                figures, output = execute(ns, vmax=.09)
                self.assertEqual(len(figures), 2)
                pointwise, cross_ratio = figures
                self.assertEqual(cross_ratio.get_label(), 'delongchamp-anisotropy-energy-map-and-q-traces')
                self.assertEqual(len(cross_ratio.axes), 2 * pairs + 1)
                self.assertIsNot(pointwise.axes[-1], cross_ratio.axes[-1])
                for row, (pair, source) in enumerate(before.items()):
                    values = source.anisotropy.transpose('energy', 'q').sortby('energy')
                    map_ax, trace_ax = cross_ratio.axes[row * 2:row * 2 + 2]
                    self.assertEqual(map_ax.get_ylim(), bounds)
                    self.assertEqual(map_ax.collections[0].get_clim(), (-.09, .09))
                    np.testing.assert_allclose(map_ax.collections[0].get_array().filled(np.nan), values.values, equal_nan=True)
                    self.assertTrue(map_ax.get_shared_x_axes().joined(map_ax, trace_ax))
                    self.assertFalse(map_ax.get_shared_y_axes().joined(map_ax, trace_ax))
                    self.assertIn('DeLongchamp A', map_ax.get_title())
                    self.assertEqual([line.get_ydata()[0] for line in map_ax.lines], ns['ENERGY_MARKERS_EV'])
                    for line, requested in zip(trace_ax.lines, ns['ENERGY_MARKERS_EV']):
                        index = int(np.argmin(abs(values.energy.values - requested)))
                        np.testing.assert_array_equal(line.get_xdata(), values.q.values)
                        np.testing.assert_allclose(line.get_ydata(), values.isel(energy=index), equal_nan=True)
                    xr.testing.assert_identical(ns['delongchamp_results'][pair], source)
                self.assertIn('no ring normalization', cross_ratio.axes[-1].get_ylabel())
                if region == 'C':
                    self.assertIn('DeLongchamp requested 284.8 eV → selected 284.75 eV', output)
                plt.close('all')

    def test_real_cross_ratio_result_is_used_without_recalculation(self):
        product = product_fixture((0, 90, 45, 135))
        ns = namespace(product)
        ns['delongchamp_results'] = delongchamp.calculate_delongchamp_anisotropy(
            product['configuration'], product['scans'])
        before = deepcopy(ns['delongchamp_results'])
        with patch.object(delongchamp, 'calculate_delongchamp_anisotropy', side_effect=AssertionError('no recalculation')):
            figures, _ = execute(ns)
        self.assertEqual(len(figures), 2)
        for row, (pair, result) in enumerate(before.items()):
            trace_ax = figures[-1].axes[row * 2 + 1]
            values = result.anisotropy.sortby('energy')
            for line, requested in zip(trace_ax.lines, ns['ENERGY_MARKERS_EV']):
                index = int(np.argmin(abs(values.energy.values - requested)))
                np.testing.assert_allclose(line.get_ydata(), values.isel(energy=index), equal_nan=True)
            xr.testing.assert_identical(ns['delongchamp_results'][pair], result)

    def test_skipped_method_does_not_create_additional_figure(self):
        ns = fixture()
        figures, output = execute(ns)
        self.assertEqual(len(figures), 1)
        self.assertIn('DeLongchamp not calculated', output)

    def test_markers_outside_display_window_still_have_traces(self):
        ns = add_cross_ratio(fixture())
        ns['configuration']['processing']['plotting']['energies_ev'] = [299.]
        energies = [282., 284.75, 286., 299.]
        for record in ns['scan'].values():
            record['data'] = record['data'].assign_coords(energy=energies)
        for result in ns['chi_averaged_pointwise_results']['half_ring'].values():
            result['anisotropy'] = result['anisotropy'].assign_coords(energy=energies)
        for pair, source in list(ns['delongchamp_results'].items()):
            ns['delongchamp_results'][pair] = source.assign_coords(energy=energies)
        figures, _ = execute(ns)
        for ax in figures[-1].axes[:4:2]:
            self.assertEqual(ax.get_ylim(), (282., 292.))
            self.assertEqual([line.get_ydata()[0] for line in ax.lines], [282.])
        for ax in figures[-1].axes[1:4:2]:
            self.assertIn('299 eV', [line.get_label() for line in ax.lines])


if __name__ == '__main__':
    unittest.main()
