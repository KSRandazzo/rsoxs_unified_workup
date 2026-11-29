"""Excluded-lobe invariance, explicit native support and portable selector exports."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import xarray as xr

from rsoxs_unified_workup import delongchamp, outputs, plotting
from test_delongchamp import analytic_fixture
from test_delongchamp_overlays import detector_fixture
import test_multi_polarization as fixtures


class SingleWedgeScienceTests(unittest.TestCase):
    def test_arbitrary_discarded_lobe_intensities_never_change_means_or_A(self):
        for pols in ((0, 90), (45, 135), (0, 90, 45, 135)):
            c, scans, _ = analytic_fixture(pols)
            before = delongchamp.calculate_delongchamp_anisotropy(c, scans)
            for pair_id, result in before.items():
                included = result.h_wedge_chi.values | result.v_wedge_chi.values
                for source in result.attrs['source_provenance']:
                    data = scans[source['polarization_deg']]['integration']['clean']
                    data.values[:, ~included, :] = np.resize([1e200, -1e200, np.nan, np.inf],
                        data.values[:, ~included, :].shape)
            after = delongchamp.calculate_delongchamp_anisotropy(c, scans)
            for pair_id, result in after.items():
                for name in (*delongchamp.MEAN_VARIABLES, 'anisotropy', 'log_cross_ratio', 'eligible'):
                    xr.testing.assert_identical(result[name], before[pair_id][name])
                excluded = ~(result.h_wedge_chi | result.v_wedge_chi)
                self.assertFalse(result.common_support.sel(chi=result.chi.values[excluded.values]).values.any())

    def test_exact_centers_and_widths_use_only_the_specified_half_ring(self):
        for halfwidth in (1.5, 15., 45.):
            c, scans, _ = analytic_fixture((0, 90, 45, 135))
            results = delongchamp.calculate_delongchamp_anisotropy(c, scans, chi_halfwidth=halfwidth)
            for result in results.values():
                reference = result.attrs['reference_polarization_deg']
                angles = result.chi.values
                for axis, center in (('h', reference + 180), ('v', reference + 90)):
                    relative = (angles - center + 180) % 360 - 180
                    expected = (relative >= -halfwidth) & (relative < halfwidth)
                    np.testing.assert_array_equal(result[f'{axis}_wedge_chi'], expected)
                    self.assertEqual(result.attrs[f'{axis}_chi_center_degrees'], center % 360)
                self.assertFalse((result.h_wedge_chi & result.v_wedge_chi).values.any())
                self.assertEqual(int((result.h_wedge_chi | result.v_wedge_chi).sum()), int(4 * halfwidth))

    def test_all_four_means_reproduce_the_recorded_native_selection(self):
        c, scans, _ = analytic_fixture((0, 90, 45, 135))
        for record in scans.values():
            record['integration']['clean'].values[1, 0, 0] = np.nan
            record['integration']['q_cap'].values[2] = .025
        results = delongchamp.calculate_delongchamp_anisotropy(c, scans)
        for result in results.values():
            first, second = [scans[p['polarization_deg']]['integration']['clean'] for p in result.attrs['source_provenance']]
            for axis, names in (('h', ('H_0', 'H_90')), ('v', ('V_0', 'V_90'))):
                indices = np.flatnonzero(result[f'{axis}_wedge_chi'].values)
                mask = result.common_support.isel(chi=indices)
                for data, name in zip((first, second), names):
                    expected = data.isel(chi=indices).where(mask).mean('chi', skipna=True)
                    np.testing.assert_allclose(result[name], expected, equal_nan=True)
                np.testing.assert_array_equal(result[f'valid_{axis}_chi_count'], mask.sum('chi'))
            self.assertFalse(result.common_support.isel(energy=2).sel(q=result.q.values > .025).values.any())

    def test_overlap_invalid_widths_and_obsolete_pooled_results_rejected(self):
        c, scans, _ = analytic_fixture()
        for width in (0, -1, 45.01, np.nan, np.inf, True):
            with self.subTest(width=width), self.assertRaises(ValueError):
                delongchamp.calculate_delongchamp_anisotropy(c, scans, chi_halfwidth=width)
        result = next(iter(delongchamp.calculate_delongchamp_anisotropy(c, scans).values()))
        result.attrs['combine_opposite_sectors'] = True
        with self.assertRaisesRegex(ValueError, 'single-wedge'):
            delongchamp.validate_recorded_selection(result)

    def test_recorded_overlay_excludes_missing_joint_integrated_support(self):
        product = detector_fixture()
        scans = product['scans']
        chi = scans[0]['integration']['clean'].chi.values
        hole = (chi > 70) & (chi < 110)
        scans[90]['integration']['clean'].values[1, hole, :] = np.nan
        result = next(iter(delongchamp.calculate_delongchamp_anisotropy(
            product['configuration'], scans, overlay_energy_ev=284.8).values()))
        for pol in (0, 90):
            aperture = result.detector_v_aperture.sel(polarization=pol).values
            selection = result.detector_v_selection.sel(polarization=pol).values
            self.assertLess(selection.sum(), aperture.sum())
            self.assertFalse(selection[~aperture].any())
        self.assertFalse(result.common_support.isel(energy=1).sel(chi=chi[hole]).values.any())

    def test_geometry_and_recorded_masks_are_tamper_evident(self):
        product = detector_fixture()
        result = next(iter(delongchamp.calculate_delongchamp_anisotropy(
            product['configuration'], product['scans'], overlay_energy_ev=284.8).values()))
        for field in ('h_wedge_chi', 'detector_h_aperture', 'chi_halfwidth_degrees', 'overlay_q_cap'):
            changed = copy.deepcopy(result)
            if field in changed:
                changed[field].values.flat[0] ^= True
            else:
                changed.attrs[field] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                delongchamp.validate_recorded_selection(changed)

    def test_native_selectors_and_overlays_survive_real_workup_zarr_export(self):
        product = fixtures.product_fixture((0, 90, 45, 135))
        results = delongchamp.calculate_delongchamp_anisotropy(product['configuration'], product['scans'], overlay_energy_ev=284.8)
        with patch.object(outputs, 'get_approved_beam_center', side_effect=lambda record, processing: record['_approved']):
            datasets = outputs.build_pair_workup_datasets(**product, delongchamp_results=results)
            with tempfile.TemporaryDirectory() as root:
                saved = outputs.save_workup_results(**product, aggregate_anisotropy_results=None,
                    delongchamp_results=results, output_root=root, overwrite=False)
                manifest = json.loads(Path(saved['manifest']).read_text())
                for pair_id, result in results.items():
                    group = f'pairs/{pair_id}/delongchamp_anisotropy'
                    self.assertIn(group, manifest['zarr_groups'])
                    with xr.open_zarr(saved['zarr_store'], group=group, consolidated=True, chunks=None) as actual:
                        xr.testing.assert_identical(actual.load(), outputs._prepare_zarr_dataset(datasets[group]))
                        self.assertEqual(actual.anisotropy.dims, ('energy', 'q'))
                        self.assertEqual(actual.common_support.dims, ('energy', 'chi', 'q'))
                        self.assertEqual(actual.detector_h_selection.dtype, bool)


if __name__ == '__main__':
    unittest.main()
