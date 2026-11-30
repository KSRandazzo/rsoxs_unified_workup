"""Exact final-mask and explicit fitted-median exports; synthetic inputs only."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import xarray as xr

from rsoxs_unified_workup import beam_center, config, outputs
from test_multi_polarization import product_fixture
from test_beam_review_cell import fake_search
from test_anisotropy_summary_notebook import NS


def refresh_pass_provenance(args):
    for record in args['scans'].values():
        for section in ('integration', 'dark_integration', 'intensity'):
            record[section]['beam_center_pass_id'] = record['beam_center_approval']['pass_id']


def fitted_fixture(pols=(0, 90), layout='within_run'):
    args = product_fixture(pols, layout)
    processing = args['configuration']['processing']
    processing['beam_center_fit'] = {'fit_energy': 284.8, 'fine_step': .1}
    def search(*call_args, **kwargs):
        result = fake_search(*call_args, **kwargs)
        offsets = {0: (.02, .02), 90: (.04, .06), 45: (-.02, .02), 135: (-.04, .04)}
        x, y = offsets[kwargs['polarization']]
        result['fine_best'].update(x=.5+x, y=.5+y)
        return result
    pairs = config.get_mask_pairs(args['configuration'])
    with patch.object(beam_center, 'fit_scan_beam_center', side_effect=search):
        beam_center.fit_scan_set_beam_centers(args['scans'], processing, pairs)
    for pair_id in pairs:
        beam_center.approve_beam_center(args['scans'], processing, pairs, pair_id=pair_id, approve=True)
    refresh_pass_provenance(args)
    return args


def detector_fixture():
    index = pd.MultiIndex.from_arrays([[284.8, 286.0, 289.0]], names=['energy'])
    data = xr.DataArray(np.arange(60, dtype=np.int32).reshape(3, 4, 5),
                        dims=('system', 'pix_y', 'pix_x'),
                        coords=xr.Coordinates.from_pandas_multiindex(index, 'system'))
    data = data.assign_coords(pix_y=[2, 3, 4, 5], pix_x=[10, 11, 12, 13, 14])
    mask = xr.zeros_like(data, dtype=bool)
    mask.values[0, 0, 0] = True
    mask.values[1, :2, :2] = True
    mask.values[2, :3, :3] = True
    mask.name = 'final_mask'
    mask.attrs = {'mask_pair_id': 'pair', 'mask_id': 'actual-mask',
                  'mask_pair_polarizations': [0, 90], 'beam_center': {'x': 12., 'y': 3.},
                  'center_mask_settings': {'outer_usable_radius': 99.},
                  'center_mask_summaries': [{'energy': 284.8}, {'energy': 286.}, {'energy': 289.}]}
    return {'data': data, 'final_mask': mask, 'scan_id': 123, 'polarization_deg': 0,
            'beam_center_approval': {'pass_id': 'selected-pass'}}


class FinalMaskExportTests(unittest.TestCase):
    def test_exact_energy_dependent_bool_mask_coordinates_and_reconstruction(self):
        record = detector_fixture()
        before = deepcopy(record)
        datasets = {key: outputs.build_detector_image_dataset(record, key) for key in ('data', 'final_mask')}
        self.assertEqual(datasets['final_mask'].final_mask.dtype, bool)
        self.assertEqual(datasets['final_mask'].attrs['original_multi_indexes'], {'system': ['energy']})
        self.assertIn('True = excluded', datasets['final_mask'].final_mask.attrs['mask_semantics'])
        with tempfile.TemporaryDirectory() as directory:
            for i, (group, dataset) in enumerate(datasets.items()):
                outputs._prepare_zarr_dataset(dataset).to_zarr(
                    directory, group=group, mode='w' if i == 0 else 'a',
                    consolidated=True, encoding=outputs._zarr_encoding(dataset))
            with xr.open_zarr(directory, group='data', consolidated=True, chunks=None) as raw, \
                    xr.open_zarr(directory, group='final_mask', consolidated=True, chunks=None) as masked:
                mask = masked.final_mask.load()
                self.assertEqual(mask.dtype, bool)
                self.assertFalse(bool(mask.isnull().any()))
                np.testing.assert_array_equal(mask.values, before['final_mask'].values)
                np.testing.assert_array_equal(mask.energy.values, [284.8, 286., 289.])
                actual = raw.data.load().where(~mask)
                expected = before['data'].where(~before['final_mask']).reset_index('system')
                xr.testing.assert_equal(actual, expected.rename('data'))
        xr.testing.assert_identical(record['data'], before['data'])
        xr.testing.assert_identical(record['final_mask'], before['final_mask'])

    def test_rejects_nonboolean_wrong_dimensions_and_misaligned_coordinates(self):
        changes = (
            lambda r: r.update(final_mask=r['final_mask'].astype(np.int8)),
            lambda r: r.update(final_mask=r['final_mask'].isel(system=0, drop=True)),
            lambda r: r.update(final_mask=r['final_mask'].assign_coords(pix_x=np.arange(5))),
            lambda r: r.update(final_mask=r['final_mask'].isel(system=[2, 1, 0])),
        )
        for change in changes:
            with self.subTest(change=change):
                record = detector_fixture()
                change(record)
                with self.assertRaises(ValueError):
                    outputs.build_detector_image_dataset(record, 'final_mask')

    def test_permuted_native_dimension_order_is_preserved(self):
        record = detector_fixture()
        record['final_mask'] = record['final_mask'].transpose('pix_x', 'system', 'pix_y')
        saved = outputs.build_detector_image_dataset(record, 'final_mask')
        self.assertEqual(saved.final_mask.dims, ('pix_x', 'system', 'pix_y'))
        np.testing.assert_array_equal(saved.final_mask.values, record['final_mask'].values)

    def test_mixed_run_masks_are_separate_and_match_the_actual_scan_masks(self):
        for pols in ((0, 90), (45, 135), (0, 90, 45, 135)):
            args = product_fixture(pols)
            datasets = outputs.build_pair_workup_datasets(**args)
            masks = {name: ds for name, ds in datasets.items() if name.endswith('/final_mask')}
            self.assertEqual(len(masks), len(pols))
            for pair_id, pair in config.get_mask_pairs(args['configuration']).items():
                for pol in pair:
                    group = f'pairs/{pair_id}/scans/42/polarizations/{pol}/final_mask'
                    saved = masks[group].final_mask
                    actual = args['scans'][pol]['final_mask']
                    np.testing.assert_array_equal(saved, actual)
                    np.testing.assert_array_equal(saved.energy, actual.energy)
                    self.assertEqual(saved.attrs['mask_id'], actual.attrs['mask_id'])


class FittedMedianExportTests(unittest.TestCase):
    def test_current_fitted_median_is_distinct_from_used_center_and_roundtrips(self):
        args = fitted_fixture((0, 90, 45, 135), 'separate_runs')
        before = deepcopy(args)
        datasets = outputs.build_pair_workup_datasets(**args)
        manifest = outputs.build_manifest(args['configuration'], datasets)
        expected = {'synthetic_pair_0_90': {'x': .53, 'y': .54},
                    'synthetic_pair_45_135': {'x': .47, 'y': .53}}
        self.assertEqual(manifest['schema_version'], 10)
        for pair_id, median in expected.items():
            review = manifest['beam_center_reviews'][pair_id]
            self.assertEqual(review['used_center'], {'x': .5, 'y': .5})
            np.testing.assert_allclose(list(review['fitted_median'].values()), list(median.values()))
            self.assertEqual(review['fit_pass_id'], review['selection_pass_id'])
            self.assertEqual(datasets[f'pairs/{pair_id}/scan_products'].attrs['beam_center_review'], review)
        with tempfile.TemporaryDirectory() as directory:
            saved = outputs.save_workup_results(**args, aggregate_anisotropy_results=None, output_root=directory)
            self.assertEqual(json.loads(saved['manifest'].read_text())['beam_center_reviews'], manifest['beam_center_reviews'])
            for pair_id in expected:
                with xr.open_zarr(saved['zarr_store'], group=f'pairs/{pair_id}/scan_products', consolidated=True) as ds:
                    self.assertEqual(ds.attrs['beam_center_review'], manifest['beam_center_reviews'][pair_id])
            table = NS['enrich_summary_catalog'](NS['build_results_catalog'](directory), read_archived_fit_centers=False)
            self.assertEqual(set(table.fitted_center_source), {'exported fit metadata'})
            np.testing.assert_allclose(table.fitted_median_x, [.53, .47])
        self.assertEqual(args['configuration'], before['configuration'])
        for pol in args['scans']:
            self.assertEqual(args['scans'][pol]['beam_center_fit']['history'], before['scans'][pol]['beam_center_fit']['history'])

    def test_skipped_fit_is_null_even_with_old_fit_results_in_memory(self):
        args = fitted_fixture()
        processing = args['configuration']['processing']
        beam_center.approve_configured_beam_centers(args['scans'], processing,
                                                   config.get_mask_pairs(args['configuration']), approve=True)
        refresh_pass_provenance(args)
        datasets = outputs.build_pair_workup_datasets(**args)
        review = outputs.build_manifest(args['configuration'], datasets)['beam_center_reviews']['synthetic_pair_0_90']
        self.assertEqual(review['selection_method'], 'configured_no_fit')
        self.assertIsNone(review['fitted_median'])
        self.assertIsNone(review['fit_pass_id'])

    def test_latest_fit_used_not_an_old_history_entry_or_cached_suggestion(self):
        args = fitted_fixture()
        for record in args['scans'].values():
            latest = record['beam_center_fit']['history'][-1]
            latest['median_center_suggestion'] = {'x': 900., 'y': 900.}
            old = deepcopy(latest)
            old['fine_best'] = {'x': 900., 'y': 900.}
            record['beam_center_fit']['history'].insert(0, old)
        review = outputs.build_manifest(args['configuration'], outputs.build_pair_workup_datasets(**args))['beam_center_reviews']['synthetic_pair_0_90']
        np.testing.assert_allclose(list(review['fitted_median'].values()), [.53, .54])

    def test_stale_pass_fit_settings_or_nonfinite_fit_rejected(self):
        changes = (
            lambda a: a['scans'][90]['beam_center_fit']['history'][-1].update(pass_id='old-pass'),
            lambda a: a['configuration']['processing']['beam_center_fit'].update(fine_step=.05),
            lambda a: a['scans'][0]['beam_center_fit']['history'][-1]['fine_best'].update(x=np.nan),
        )
        for change in changes:
            args = fitted_fixture()
            change(args)
            with self.assertRaises(ValueError):
                outputs.build_pair_workup_datasets(**args)

    def test_mixed_pairs_can_be_fitted_or_configured_independently(self):
        args = fitted_fixture((0, 90, 45, 135))
        processing, pairs = args['configuration']['processing'], config.get_mask_pairs(args['configuration'])
        beam_center.approve_configured_beam_centers(args['scans'], processing, pairs, approve=True)
        beam_center.approve_beam_center(args['scans'], processing, pairs,
                                      pair_id='synthetic_pair_0_90', approve=True)
        refresh_pass_provenance(args)
        review = outputs.build_manifest(args['configuration'], outputs.build_pair_workup_datasets(**args))['beam_center_reviews']
        self.assertIsNotNone(review['synthetic_pair_0_90']['fitted_median'])
        self.assertIsNone(review['synthetic_pair_45_135']['fitted_median'])

    def test_summary_rejects_changed_explicit_metadata_without_archive_fallback(self):
        args = fitted_fixture()
        with tempfile.TemporaryDirectory() as directory:
            saved = outputs.save_workup_results(**args, aggregate_anisotropy_results=None, output_root=directory)
            manifest = json.loads(saved['manifest'].read_text())
            manifest['beam_center_reviews']['synthetic_pair_0_90']['fitted_median']['x'] = 99.
            saved['manifest'].write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'disagree'):
                NS['enrich_summary_catalog'](NS['build_results_catalog'](directory))


if __name__ == '__main__':
    unittest.main()
