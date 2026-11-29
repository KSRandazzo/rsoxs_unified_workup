"""Recorded single-wedge overlays, true q caps and independent pair figures."""
import ast
import copy
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
import numpy as np
import xarray as xr

from rsoxs_unified_workup import delongchamp, plotting
import test_multi_polarization as fixtures


def detector_fixture(pols=(0, 90), layout='within_run'):
    product = fixtures.product_fixture(pols, layout)
    y, x = np.indices((128, 128))
    radius = np.hypot(x - 63, y - 63)
    pixels = np.repeat((1000 * np.exp(-radius / 30))[None], 3, axis=0)
    pixels[:, radius < 6] = np.nan
    pixels[:, (abs(x - 63) < 2) & (y > 63)] = np.nan
    for pol, record in product['scans'].items():
        record['masked_data_final'] = xr.DataArray(pixels.copy(), dims=('energy', 'pix_y', 'pix_x'),
            coords={'energy': [280., 284.8, 286.]})
        record['integration']['beam_center_x'] = 63.5
        record['integration']['beam_center_y'] = 63.5
        record['final_mask'].attrs['beam_center'] = {'x': 63.5, 'y': 63.5}
        chi = record['integration']['clean'].chi.values
        q = np.linspace(0, .02, 21)
        values = np.broadcast_to(10 + np.cos(np.deg2rad(2 * (chi[None, :, None] - pol))), (3, 360, 21)).copy()
        record['integration']['clean'] = xr.DataArray(values, dims=('energy', 'chi', 'q'),
            coords={'energy': [280., 284.8, 286.], 'chi': chi, 'q': q})
        record['integration']['q_cap'] = xr.DataArray([.012, .009, .008], dims='energy',
            coords={'energy': [280., 284.8, 286.]})
    return product


class DetectorOverlayTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(plt.close, 'all')

    def plot(self, results, scans, **options):
        captured = []
        with patch.object(plotting, 'show_named_figure', side_effect=lambda fig, name: captured.append((fig, name))):
            plotting.plot_delongchamp_review(results, scans=scans, **options)
        self.assertEqual(len(captured), len(results))
        return captured

    def test_two_four_polarizations_shared_and_separate_runs(self):
        for pols in ((0, 90), (45, 135), (0, 90, 45, 135)):
            for layout in ('within_run', 'separate_runs'):
                product = detector_fixture(pols, layout)
                results = delongchamp.calculate_delongchamp_anisotropy(product['configuration'], product['scans'], overlay_energy_ev=284.8)
                figures = self.plot(results, product['scans'], anisotropy_limit=.07,
                    energy_markers_ev=[284.8, 286], energy_range_ev=(282, 292), detector_intensity_limits=(1, 1000))
                for (fig, name), (pair_id, result) in zip(figures, results.items()):
                    self.assertEqual(name, f'delongchamp-single-wedge-review-{pair_id}')
                    self.assertEqual(len(fig.axes), 6)
                    first, second, map_ax, trace_ax = fig.axes[:4]
                    for ax, row in zip((first, second), (0, 1)):
                        self.assertEqual(list(ax.get_subplotspec().rowspan), [row])
                        self.assertEqual(list(ax.get_subplotspec().colspan), [0])
                    for ax, column in ((map_ax, 1), (trace_ax, 2)):
                        self.assertEqual(list(ax.get_subplotspec().rowspan), [0, 1])
                        self.assertEqual(list(ax.get_subplotspec().colspan), [column])
                    self.assertEqual(map_ax.collections[0].get_clim(), (-.07, .07))
                    self.assertEqual(map_ax.get_ylim(), (282, 292))
                    self.assertTrue(trace_ax.get_shared_x_axes().joined(map_ax, trace_ax))
                    for ax, source in zip((first, second), result.attrs['source_provenance']):
                        pol = source['polarization_deg']
                        self.assertIn(f'pol={pol:g}°; 284.8 eV', ax.get_title())
                        self.assertFalse(any(isinstance(p, Wedge) for p in ax.patches))
                        self.assertEqual(ax.images[0].get_clim(), (1, 1000))
                        for image, axis in zip(ax.images[1:], ('h', 'v')):
                            np.testing.assert_array_equal(image.get_array()[..., 3] > 0,
                                result[f'detector_{axis}_selection'].sel(polarization=pol))
                    np.testing.assert_allclose(trace_ax.lines[0].get_ydata(), result.anisotropy.sel(energy=284.8), equal_nan=True)

    def test_apertures_have_true_q_cap_and_width_and_masks_keep_support_gaps(self):
        for halfwidth in (15., 45.):
            product = detector_fixture((0, 90, 45, 135))
            results = delongchamp.calculate_delongchamp_anisotropy(product['configuration'], product['scans'],
                chi_halfwidth=halfwidth, overlay_energy_ev=284.8)
            for result in results.values():
                self.assertEqual(result.attrs['overlay_q_cap'], .009)
                for index, pol in enumerate(result.polarization.values):
                    q, chi = delongchamp._pixel_q_chi((128, 128), result.attrs['overlay_geometry'][index], 284.8)
                    for axis in ('h', 'v'):
                        aperture = result[f'detector_{axis}_aperture'].sel(polarization=pol).values
                        selected = result[f'detector_{axis}_selection'].sel(polarization=pol).values
                        self.assertTrue(aperture.any())
                        self.assertTrue(np.all(q[aperture] <= .009))
                        relative = (chi - result.attrs[f'{axis}_chi_center_degrees'] + 180) % 360 - 180
                        self.assertTrue(np.all(abs(relative[aperture]) <= halfwidth + .5))
                        self.assertFalse(selected[~aperture].any())
                        self.assertFalse(selected[~np.isfinite(product['scans'][pol]['masked_data_final'].isel(energy=1))].any())

    def test_plot_uses_stored_masks_without_projection_or_calculation(self):
        product = detector_fixture()
        results = delongchamp.calculate_delongchamp_anisotropy(product['configuration'], product['scans'], overlay_energy_ev=284.8)
        before = copy.deepcopy(results)
        with patch.object(delongchamp, '_pixel_q_chi', side_effect=AssertionError('no reconstruction')), \
             patch.object(delongchamp, 'calculate_delongchamp_anisotropy', side_effect=AssertionError('no calculation')):
            self.plot(results, product['scans'])
        for key in results:
            xr.testing.assert_identical(results[key], before[key])

    def test_sources_unchanged_and_nearest_energy_recorded(self):
        product = detector_fixture()
        for record in product['scans'].values():
            record['masked_data_final'] = record['masked_data_final'].transpose('pix_x', 'energy', 'pix_y')
        before = copy.deepcopy(product['scans'])
        results = delongchamp.calculate_delongchamp_anisotropy(product['configuration'], product['scans'], overlay_energy_ev=284.7)
        figures = self.plot(results, product['scans'], detector_energy_ev=284.7)
        self.assertIn('284.8 eV (requested 284.7)', figures[0][0].axes[0].get_title())
        for pol in product['scans']:
            xr.testing.assert_identical(product['scans'][pol]['masked_data_final'], before[pol]['masked_data_final'])
            xr.testing.assert_identical(product['scans'][pol]['integration']['clean'], before[pol]['integration']['clean'])

    def test_bad_or_stale_overlays_stop_before_any_figure(self):
        for case in ('missing_pol', 'missing_image', 'changed_center', 'changed_mask',
                     'energy_changed', 'bad_limits', 'geometry', 'changed_overlay', 'changed_image', 'no_record'):
            product = detector_fixture((0, 90, 45, 135))
            scans = product['scans']
            results = delongchamp.calculate_delongchamp_anisotropy(product['configuration'], scans,
                overlay_energy_ev=None if case == 'no_record' else 284.8)
            options = {}
            if case == 'missing_pol': del scans[135]
            if case == 'missing_image': del scans[135]['masked_data_final']
            if case == 'changed_center': scans[135]['integration']['beam_center_x'] += 1
            if case == 'changed_mask': scans[135]['final_mask'].attrs['beam_center']['x'] += 1
            if case == 'energy_changed': options['detector_energy_ev'] = 286.
            if case == 'bad_limits': options['detector_intensity_limits'] = (-1, 10)
            if case == 'geometry': next(iter(results.values())).attrs['chi_halfwidth_degrees'] = 15.
            if case == 'changed_overlay': next(iter(results.values())).detector_h_selection.values[0, 0, 0] ^= True
            if case == 'changed_image': scans[135]['masked_data_final'].values[1, 0, 0] += 1
            with self.subTest(case=case), patch.object(plt, 'figure') as create, self.assertRaises(ValueError):
                self.plot(results, scans, **options)
            create.assert_not_called()

    def test_notebook_first_explicit_plotting_energy_and_override(self):
        from rsoxs_unified_workup import config, workflow
        root = Path(__file__).resolve().parents[1]
        book = json.loads((root / 'notebooks/workup.ipynb').read_text())
        source = ''.join(next(c['source'] for c in book['cells'] if c['id'] == 'delongchamp-method-review'))
        ast.parse(source)
        for override, expected in ((None, 284.8), (286., 286.)):
            product = detector_fixture()
            c = product['configuration']
            c['processing']['plotting'] = {'energies_ev': [284.8, 286.]}
            namespace = {'SCAN_SET_ID': 'synthetic', 'workflow': workflow,
                         '_processed_settings': {}, 'scan': product['scans']}
            with patch('importlib.reload', side_effect=lambda module: module), \
                 patch.object(config, 'load_scan_set', return_value=c), \
                 patch.object(workflow, 'assert_processing_current'), \
                 patch.object(workflow, 'validate_review_energies', return_value=[280., 284.8, 286.]), \
                 patch.object(plotting, 'plot_delongchamp_review') as review, redirect_stdout(io.StringIO()):
                exec(source.replace('OVERLAY_ENERGY_EV = None', f'OVERLAY_ENERGY_EV = {override!r}'), namespace)
            self.assertEqual(review.call_args.kwargs['detector_energy_ev'], expected)
            for result in namespace['delongchamp_results'].values():
                self.assertEqual(result.attrs['overlay_energy_ev'], expected)
                self.assertIn('detector_h_selection', result)


if __name__ == '__main__':
    unittest.main()
