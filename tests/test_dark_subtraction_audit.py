"""Exercise the installed SST1 loader offline, not a rewritten subtraction."""
from copy import deepcopy
import io
from contextlib import redirect_stdout
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import xarray as xr
from PyHyperScattering.SST1RSoXSDB import SST1RSoXSDB

from rsoxs_unified_workup import dark_audit, loading, outputs, darks
from test_multi_polarization import configuration, product_fixture


class Node(dict):
    def read(self):
        return xr.Dataset(self)


class Run(dict):
    def __init__(self, primary, dark, uid='offline-test'):
        super().__init__(primary={'data': primary}, dark={'data': dark})
        self.start = {'uid': uid, 'num_points': primary['Wide Angle CCD Detector_image'].sizes['time'],
                      'plan_name': 'custom_rsoxs_scan', 'time': 990.}
        self.metadata = {'start': self.start}


class OfflineSST(SST1RSoXSDB):
    def __init__(self, runs, metadata, pedestal=0):
        # No network, constructor, catalog search, or beamline authentication.
        self.c = runs
        self.md = metadata
        self.corr_mode = 'none'
        self.dark_subtract = True
        self.dark_pedestal = pedestal
        self.exposure_offset = 0
        self.use_chunked_loading = False
        self.md_calls = 0

    def loadMd(self, run):
        self.md_calls += 1
        return deepcopy(self.md[id(run)])

    def loadMonitors(self, run, **kwargs):
        times = run['primary']['data']['Wide Angle CCD Detector_image'].time.values
        return xr.Dataset({'RSoXS Au Mesh Current': ('time', np.full(len(times), 10.))}, coords={'time': times})


def offline_fixture(pols=(0, 90), layout='within_run', subframes=2, pedestal=0):
    c = configuration(pols, layout, shared_id=layout == 'within_run')
    runs, metadata = {}, {}
    for run_id in dict.fromkeys(row['scan_id'] for row in c['scans']):
        members = [r['polarization_deg'] for r in c['scans'] if r['scan_id'] == run_id]
        energies = np.repeat([280., 284.8, 286.], len(members))
        measured = np.tile(members, 3)
        n = len(energies)
        times = 1000. + np.arange(n) * 10
        pixels = np.arange(n * subframes * 6, dtype=np.uint16).reshape(n, subframes, 2, 3) + 5
        raw = xr.DataArray(pixels, dims=('time', 'dim_0', 'dim_1', 'dim_2'),
                           coords={'time': times, 'dim_0': np.arange(subframes), 'dim_1': [0, 1], 'dim_2': [0, 1, 2]},
                           attrs={'units': 'ADU'})
        dark = xr.DataArray(np.stack([np.full((1, 2, 3), 20, dtype=np.uint16), np.full((1, 2, 3), 25, dtype=np.uint16)]),
                            dims=('time', 'dim_0', 'dim_1', 'dim_2'),
                            coords={'time': [999., 1025.], 'dim_0': [0], 'dim_1': [0, 1], 'dim_2': [0, 1, 2]})
        run = Run(Node({'Wide Angle CCD Detector_image': raw,
                        'Wide Angle CCD Detector_acquire_time': xr.DataArray(np.full(n, .2), dims='time', coords={'time': times})}),
                  Node({'Wide Angle CCD Detector_image': dark,
                        'Wide Angle CCD Detector_acquire_time': xr.DataArray([.2, .2], dims='time', coords={'time': dark.time})}),
                  uid=f'offline-{run_id}')
        runs[run_id] = run
        metadata[id(run)] = {'detector': 'Wide Angle CCD Detector', 'energy': energies,
                             'polarization': measured if layout == 'within_run' else float(members[0]),
                             'exposure': np.full(n, .2), 'RSoXS Au Mesh Current': np.full(n, 10.),
                             'sdd': 39.19, 'pixel1': 6e-5, 'meas_time': 'offline', 'start': run.start}
    return OfflineSST(runs, metadata, pedestal), c


class ActualLoaderCaptureTests(unittest.TestCase):
    def test_actual_loader_numerics_negative_pixels_and_inputs_are_unchanged(self):
        loader, c = offline_fixture()
        raw = loader.c[42]['primary']['data']['Wide Angle CCD Detector_image']
        original = raw.copy(deep=True)
        expected = loader.loadRun(42, dims=['energy', 'polarization'])
        actual, audit = dark_audit.load_run_with_dark_audit(loader, 42, dims=['energy', 'polarization'])
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual.energy, expected.energy)
        np.testing.assert_array_equal(actual.dark_id, [0, 0, 0, 1, 1, 1])
        self.assertTrue((actual.values < 0).any())
        np.testing.assert_array_equal(audit['data_before_dark'], original.mean('dim_0', keepdims=True).astype(int).sum('dim_0'))
        xr.testing.assert_identical(raw, original)
        self.assertTrue(loader.dark_subtract)
        self.assertEqual(loader.corr_mode, 'none')
        self.assertTrue(audit['dark_subtraction'].attrs['reconstruction_passed'])
        np.testing.assert_array_equal(audit['dark_subtraction'].reconstruction_max_abs_error, 0)
        self.assertEqual(audit['dark_subtraction'].attrs['provenance']['numeric_conversion'], 'astype(int) after subframe mean, before dark subtraction')
        self.assertEqual(audit['dark_subtraction'].attrs['provenance']['detector_operating_metadata']['primary']['fields']['Wide Angle CCD Detector_acquire_time']['values'], [.2]*6)

    def test_one_real_loader_pass_per_physical_run_and_both_layouts(self):
        for layout in ('within_run', 'separate_runs'):
            for pols in ((0, 90), (45, 135), (0, 90, 45, 135)):
                with self.subTest(layout=layout, pols=pols):
                    loader, c = offline_fixture(pols, layout)
                    records = loading.load_scans(loader, c, capture_dark_audit=True)
                    self.assertEqual(loader.md_calls, 1 if layout == 'within_run' else len(pols))
                    for pol, record in records.items():
                        table = dark_audit.validate_dark_subtraction(record)
                        self.assertEqual(record['data_before_dark'].dims, record['data'].dims)
                        self.assertEqual(record['data_before_dark'].shape, (3, 2, 3))
                        self.assertEqual(record['darks'].shape, (2, 2, 3))
                        self.assertEqual(table.sizes, {'system': 3})
                        self.assertEqual(table.attrs['polarization_selection'], record['polarization_selection'])

    def test_pedestal_is_recorded_and_required_for_identity(self):
        loader, c = offline_fixture(pedestal=.25)
        record = loading.load_scans(loader, c, capture_dark_audit=True)[0]
        np.testing.assert_array_equal(record['dark_subtraction'].pedestal_per_pixel, .25)
        expected = record['data_before_dark'] + record['dark_subtraction'].pedestal_per_pixel - dark_audit.applied_dark(record)
        np.testing.assert_array_equal(expected, record['data'])
        record['dark_subtraction'].pedestal_per_pixel.values[:] = 0
        with self.assertRaisesRegex(ValueError, 'reconstruction mismatch'):
            dark_audit.validate_dark_subtraction(record)

    def test_sanity_check_does_not_claim_dark_is_physically_correct(self):
        loader, c = offline_fixture()
        loader.c[42]['dark']['data']['Wide Angle CCD Detector_image'].values[:] = 10000
        records = loading.load_scans(loader, c, capture_dark_audit=True)
        self.assertTrue((records[0]['data'].values < 0).all())
        self.assertTrue(records[0]['dark_subtraction'].attrs['reconstruction_passed'])
        self.assertIn('does not establish physical', records[0]['dark_subtraction'].attrs['provenance']['comparison_scope'])

    def test_timestamp_boundary_uses_strictly_earlier_actual_selection(self):
        loader, c = offline_fixture()
        dark = loader.c[42]['dark']['data']['Wide Angle CCD Detector_image']
        loader.c[42]['dark']['data']['Wide Angle CCD Detector_image'] = dark.assign_coords(time=[999., 1000.])
        _, record = dark_audit.load_run_with_dark_audit(loader, 42, dims=['energy', 'polarization'])
        np.testing.assert_array_equal(record['dark_subtraction'].dark_frame_index, [0, 1, 1, 1, 1, 1])

    def test_no_valid_dark_and_unsupported_modes_are_rejected(self):
        loader, c = offline_fixture()
        for attr, value in (('dark_subtract', False), ('corr_mode', 'i0'), ('dark_pedestal', np.nan)):
            old = getattr(loader, attr)
            setattr(loader, attr, value)
            with self.subTest(attr=attr), self.assertRaises(ValueError):
                dark_audit.load_run_with_dark_audit(loader, 42, dims=['energy', 'polarization'])
            setattr(loader, attr, old)
        dark = loader.c[42]['dark']['data']['Wide Angle CCD Detector_image']
        loader.c[42]['dark']['data']['Wide Angle CCD Detector_image'] = dark.assign_coords(time=[2000., 2010.])
        with self.assertRaisesRegex(ValueError, 'no valid dark'):
            dark_audit.load_run_with_dark_audit(loader, 42, dims=['energy', 'polarization'])

    def test_changed_arrays_mapping_coordinates_and_missing_capture_rejected(self):
        changes = (
            lambda r: r['data_before_dark'].values.__setitem__((0, 0, 0), 5000),
            lambda r: r['darks'].values.__setitem__((0, 0, 0), 5000),
            lambda r: r['dark_subtraction'].dark_frame_index.values.__setitem__(0, 1),
            lambda r: r.update(data_before_dark=r['data_before_dark'].isel(system=[1, 0, 2])),
            lambda r: r.pop('data_before_dark'),
        )
        for change in changes:
            loader, c = offline_fixture()
            record = loading.load_scans(loader, c, capture_dark_audit=True)[0]
            change(record)
            with self.subTest(change=change), self.assertRaises(ValueError):
                dark_audit.validate_dark_subtraction(record)

    def test_plot_uses_signed_data_actual_dark_and_named_figure(self):
        loader, c = offline_fixture()
        records = loading.load_scans(loader, c, capture_dark_audit=True)
        processing = {'plotting': {'energies_ev': [284.8]}, 'beam_center_fit': {'fit_energy': 284.8}}
        figures = []
        with patch('rsoxs_unified_workup.figures.show_named_figure', side_effect=lambda fig, name: figures.append((fig, name))):
            dark_audit.plot_dark_subtraction_review(records, processing)
        self.assertEqual(len(figures), 2)
        for fig, name in figures:
            self.assertEqual(name, 'dark-subtraction-operands-and-reconstruction-review')
            self.assertEqual(fig.axes[2].collections[0].cmap.name, 'coolwarm')
            self.assertEqual(fig.axes[3].get_title(), 'Reconstruction residual')
            self.assertIn('Actual dark frame', fig._suptitle.get_text())

    def test_changed_loader_algorithm_is_refused_before_reading_images(self):
        class ChangedLoader(OfflineSST):
            def loadRun(self, run, **kwargs):
                return super().loadRun(run, **kwargs)
        loader, c = offline_fixture()
        changed = ChangedLoader(loader.c, loader.md)
        with self.assertRaisesRegex(ValueError, 'algorithm changed'):
            dark_audit.load_run_with_dark_audit(changed, 42, dims=['energy', 'polarization'])
        self.assertEqual(changed.md_calls, 0)

    def test_refetch_must_match_actual_subtracted_dark_stack(self):
        loader, c = offline_fixture()
        records = loading.load_scans(loader, c, capture_dark_audit=True)
        darks.load_dark_frames(loader, records)
        loader.c[42]['dark']['data']['Wide Angle CCD Detector_image'].values[0, 0, 0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'differ'):
            darks.load_dark_frames(loader, records)


def audited_products(pols=(0, 90), layout='within_run'):
    args = product_fixture(pols, layout)
    loader, c = offline_fixture(pols, layout)
    captured = loading.load_scans(loader, c, capture_dark_audit=True)
    for pol, record in args['scans'].items():
        attrs = deepcopy(record['final_mask'].attrs)
        record.update({key: captured[pol][key] for key in ('data', 'data_before_dark', 'darks', 'dark_subtraction')})
        record['final_mask'] = xr.zeros_like(record['data'], dtype=bool)
        record['final_mask'].attrs = attrs
    return args


class AuditExportTests(unittest.TestCase):
    def test_manifest_per_frame_mapping_and_real_zarr_reconstruction(self):
        args = audited_products((0, 90, 45, 135))
        with tempfile.TemporaryDirectory() as directory:
            saved = outputs.save_workup_results(**args, aggregate_anisotropy_results=None, output_root=directory)
            manifest = json.loads(saved['manifest'].read_text())
            self.assertEqual(manifest['schema_version'], 11)
            self.assertEqual(len(manifest['dark_subtraction_audits']), 4)
            for pol, record in args['scans'].items():
                pair_id = record['final_mask'].attrs['mask_pair_id']
                base = f'pairs/{pair_id}/scans/42/polarizations/{pol}'
                reopened = {}
                for key in ('data', 'data_before_dark', 'darks', 'dark_subtraction'):
                    with xr.open_zarr(saved['zarr_store'], group=f'{base}/{key}', consolidated=True, chunks=None) as ds:
                        reopened[key] = ds.load() if key == 'dark_subtraction' else ds[key].load()
                table = reopened['dark_subtraction']
                self.assertEqual(table.dark_frame_index.dtype.kind, 'i')
                self.assertFalse(bool(table.dark_frame_index.isnull().any()))
                np.testing.assert_array_equal(table.dark_frame_index, record['dark_subtraction'].dark_frame_index)
                np.testing.assert_array_equal(reopened['data_before_dark'], record['data_before_dark'])
                dark_audit.validate_dark_subtraction(reopened)
                mapping = manifest['dark_subtraction_audits'][f'{base}/dark_subtraction']
                self.assertEqual(mapping['frames']['dark_frame_index'], table.dark_frame_index.values.tolist())
                self.assertEqual(mapping['provenance'], table.attrs['provenance'])
                self.assertTrue(mapping['reconstruction_passed'])

    def test_separate_runs_use_member_specific_audits_without_duplicate_paths(self):
        args = audited_products((0, 90, 45, 135), 'separate_runs')
        datasets = outputs.build_pair_workup_datasets(**args)
        audit_groups = [name for name in datasets if name.endswith('/dark_subtraction')]
        self.assertEqual(len(audit_groups), 4)
        self.assertTrue(all('/polarizations/' not in name for name in audit_groups))

    def test_partial_or_corrupted_capture_prevents_save(self):
        for change in (lambda r: r.pop('data_before_dark'),
                       lambda r: r['data'].values.__setitem__((0, 0, 0), 10000)):
            args = audited_products()
            change(args['scans'][0])
            with self.subTest(change=change), self.assertRaises(ValueError):
                outputs.build_pair_workup_datasets(**args)

    def test_legacy_exports_do_not_invent_before_dark_data_or_audit_metadata(self):
        args = product_fixture()
        datasets = outputs.build_pair_workup_datasets(**args)
        self.assertFalse(any(name.endswith('/dark_subtraction') or name.endswith('/data_before_dark') for name in datasets))
        manifest = outputs.build_manifest(args['configuration'], datasets)
        self.assertEqual(manifest['schema_version'], 10)
        self.assertEqual(manifest['dark_subtraction_audits'], {})


class NotebookAuditTests(unittest.TestCase):
    def test_section_before_masks_sources_parse_and_existing_analysis_is_unchanged(self):
        root = Path(__file__).resolve().parents[1]
        notebook = json.loads((root/'notebooks/workup.ipynb').read_text())
        original = json.loads((root.parent/'original/notebooks/workup.ipynb').read_text()) if (root.parent/'original').exists() else None
        cells = notebook['cells']
        ids = [c['id'] for c in cells]
        self.assertLess(ids.index('dark-subtraction-bookkeeping-review'), ids.index('c1e13930'))
        loading_cell = ''.join(next(c for c in cells if c['id'] == 'b4fd037e')['source'])
        self.assertIn('capture_dark_audit=True', loading_cell)
        review = ''.join(next(c for c in cells if c['id'] == 'dark-subtraction-bookkeeping-review')['source'])
        self.assertIn('validate_dark_subtraction', review)
        import ast
        for cell in cells:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))
        if original:
            allowed = {'c9c0fa19', 'b4fd037e'}
            current = {c['id']: c for c in cells}
            for cell in original['cells']:
                if cell['id'] not in allowed:
                    self.assertEqual(''.join(current[cell['id']]['source']), ''.join(cell['source']))


if __name__ == '__main__':
    unittest.main()
