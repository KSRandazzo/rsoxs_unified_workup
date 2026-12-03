"""Annotation snapshots and identity mapping never change scientific data."""
from copy import deepcopy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from rsoxs_unified_workup import config, loading, outputs, workflow, catalog, figures, figure_data
from test_multi_polarization import configuration, source_array, FakeLoader, product_fixture


def notes(cfg, status='draft', **warnings):
    cfg['processing']['workup'] = {'status': status, 'warnings': warnings}
    return cfg


class AnnotationConfigTests(unittest.TestCase):
    def test_defaults_missing_none_and_na(self):
        cfg = configuration((0, 90, 45, 135))
        baseline = deepcopy(cfg)
        metadata = config.get_workup_metadata(cfg)
        self.assertEqual(metadata['workup_status'], 'draft')
        self.assertFalse(metadata['status_recorded'])
        self.assertFalse(metadata['warnings_recorded'])
        self.assertFalse(metadata['has_warnings'])
        self.assertTrue(all(item['warnings'] == 'none' for item in metadata['scans']))
        self.assertEqual(cfg, baseline)
        notes(cfg, ' FINAL ', pol0=' ', pol90='N/A', pol45='none', pol135=' low intensity ')
        metadata = config.get_workup_metadata(cfg)
        self.assertEqual(metadata['workup_status'], 'draft')
        self.assertFalse(metadata['status_recorded'])
        self.assertEqual(config.get_workup_metadata(cfg, include_status=True)['workup_status'], 'final')
        self.assertTrue(metadata['has_warnings'])
        self.assertEqual([item['warnings'] for item in metadata['scans']],
                         ['none', 'none', 'none', 'low intensity'])

    def test_shared_run_and_separate_runs_preserve_each_polarization_identity(self):
        for layout in ('within_run', 'separate_runs'):
            cfg = configuration((0, 90, 45, 135), layout, shared_id=layout == 'within_run')
            notes(cfg, pol0='0 note', pol90='90 note', pol45='45 note', pol135='135 note')
            saved = config.get_workup_metadata(cfg)['scans']
            self.assertEqual([(item['scan_id'], item['polarization_deg']) for item in saved],
                             [config.scan_identity(item) for item in cfg['scans']])
            self.assertEqual([item['warnings'] for item in saved], ['0 note', '90 note', '45 note', '135 note'])

    def test_invalid_keys_statuses_types_and_unused_notes_fail_before_download(self):
        settings = [None, {'status': True}, {'status': 'approved'}, {'status': 'bad'},
                    {'status': 'final', 'typo': ''}, {'warnings': 'text'},
                    {'warnings': {'pol9': ''}}, {'warnings': {'pol90': ['bad']}},
                    {'warnings': {'pol90': 1}}, {'warnings': {'pol45': 'unused'}}]
        for value in settings:
            with self.subTest(value=value):
                cfg = configuration()
                cfg['processing']['workup'] = value
                loader = FakeLoader({42: source_array()})
                with self.assertRaises(ValueError):
                    loading.load_scans(loader, cfg)
                self.assertEqual(loader.calls, [])
        cfg = notes(configuration(), pol45='', pol135='n/a')
        self.assertFalse(config.get_workup_metadata(cfg)['has_warnings'])

    def test_scan_annotation_refresh_is_atomic_and_does_not_touch_arrays(self):
        cfg = notes(configuration(), 'final', pol90='faint fringes')
        scans = {pol: {'scan_id': 42, 'polarization_deg': pol,
                       'data': xr.DataArray(np.arange(3.))} for pol in (0, 90)}
        before = deepcopy(scans)
        scans[90]['scan_id'] = 99
        with self.assertRaises(ValueError):
            config.apply_workup_metadata(cfg, scans)
        self.assertNotIn('warnings', scans[0])
        scans[90]['scan_id'] = 42
        config.apply_workup_metadata(cfg, scans)
        self.assertEqual(scans[90]['warnings'], 'faint fringes')
        self.assertEqual(scans[0]['warnings'], 'none')
        for pol in scans:
            xr.testing.assert_identical(scans[pol]['data'], before[pol]['data'])

    def test_loaded_data_and_loader_metadata_are_unchanged(self):
        cfg = notes(configuration((0, 90, 45, 135)), pol45='Incomplete chi coverage')
        source = source_array((0, 90, 45, 135))
        before = source.copy(deep=True)
        loader = FakeLoader({42: source})
        scans = loading.load_scans(loader, cfg)
        self.assertEqual(len(loader.calls), 1)
        self.assertEqual(scans[45]['warnings'], 'Incomplete chi coverage')
        self.assertEqual(scans[135]['warnings'], 'none')
        xr.testing.assert_identical(source, before)

    def test_status_is_available_locally_but_cannot_change_export_annotations(self):
        cfg = notes(configuration(), 'draft', pol90='low intensity')
        exported = config.get_workup_metadata(cfg)
        cfg['processing']['workup']['status'] = 'final'
        self.assertEqual(config.get_workup_metadata(cfg), exported)
        self.assertFalse(exported['status_recorded'])
        with redirect_stdout(io.StringIO()) as stream:
            local = config.print_workup_metadata(cfg)
        self.assertEqual(local['workup_status'], 'final')
        self.assertIn('TOML-only bookkeeping', stream.getvalue())

    def test_annotations_do_not_invalidate_numeric_stage_or_anisotropy_review(self):
        cfg = configuration()
        numeric = workflow.numerical_configuration(cfg)
        stages = {stage: workflow.stage_configuration(cfg, stage) for stage in workflow.STAGE_SETTINGS}
        source = object()
        cfg['processing']['plotting'] = {'energies_ev': [284.8, 286.]}
        token = workflow.mark_anisotropy_reviewed(cfg, source, (.01, .04))
        notes(cfg, 'final', pol90='low intensity')
        workflow.assert_processing_current(numeric, cfg)
        for stage, snapshot in stages.items():
            workflow.assert_stage_current(snapshot, cfg, stage)
        workflow.require_anisotropy_review(token, cfg, source, (.01, .04))
        with self.assertRaises(RuntimeError):
            workflow.require_anisotropy_review(None, cfg, source, (.01, .04))
        cfg['processing']['normalization']['half_ring_center_degrees'] = 90
        with self.assertRaises(RuntimeError):
            workflow.assert_processing_current(numeric, cfg)

    def test_setup_prints_real_scan_ids_and_no_warning_label(self):
        cfg = notes(configuration(), pol90='low intensity')
        with redirect_stdout(io.StringIO()) as stream:
            config.print_workup_metadata(cfg)
        text = stream.getvalue()
        self.assertIn('not scientific approval', text)
        self.assertIn('Scan 42; pol=90°: warnings: low intensity', text)
        self.assertIn('pol=0°: warnings: none', text)

    def test_active_configs_have_editable_blocks_and_load(self):
        paths = sorted((config.DEFAULT_CONFIG_DIR / 'processing').glob('*.toml'))
        self.assertGreater(len(paths), 44)
        for path in paths:
            with self.subTest(path=path.name):
                settings = tomllib.loads(path.read_text())
                self.assertIn('workup', settings)
                self.assertEqual(set(settings['workup']['warnings']), {'pol0', 'pol90', 'pol45', 'pol135'})
                config.get_workup_metadata(config.load_scan_set(path.stem))


class AnnotationExportTests(unittest.TestCase):
    def test_legacy_minimal_manifest_does_not_invent_scan_annotations(self):
        manifest = outputs.build_manifest({'scan_set': {'scan_set_id': 'legacy'}}, {})
        self.assertNotIn('workup_metadata', manifest)
        self.assertEqual(catalog._workup_annotations(manifest)['workup_status'], 'not_recorded')

    def test_late_notes_use_current_configuration_and_preserve_all_scientific_values(self):
        args = product_fixture((0, 90, 45, 135))
        old = outputs.build_pair_workup_datasets(**args)
        notes(args['configuration'], 'final', pol90='low intensity', pol45='mask concern')
        # Loaded notes deliberately stale: export must use the current TOML snapshot.
        args['scans'][90]['warnings'] = 'stale note'
        current = outputs.build_pair_workup_datasets(**args)
        self.assertEqual(set(old), set(current))
        for name, dataset in current.items():
            self.assertEqual(dataset.attrs['workup_status'], 'draft')
            self.assertFalse(dataset.attrs['workup_status_recorded'])
            for key in dataset.variables:
                np.testing.assert_array_equal(dataset[key], old[name][key])
            if '/polarizations/90/' in name:
                self.assertEqual(dataset.attrs['warnings'], 'low intensity')
            if '/polarizations/0/' in name:
                self.assertEqual(dataset.attrs['warnings'], 'none')
        self.assertEqual(args['scans'][90]['warnings'], 'stale note')
        manifest = outputs.build_manifest(args['configuration'], current)
        self.assertEqual(manifest['schema_version'], 12)
        self.assertEqual(manifest['review_status'], 'draft')
        self.assertEqual(manifest['workup_metadata'], config.get_workup_metadata(args['configuration']))

    def test_real_zarr_metadata_and_catalog_roundtrip_are_immutable_snapshots(self):
        args = product_fixture((0, 90, 45, 135))
        notes(args['configuration'], 'final', pol90='low intensity')
        with tempfile.TemporaryDirectory() as directory:
            saved = outputs.save_workup_results(**args, aggregate_anisotropy_results=None, output_root=directory)
            manifest_bytes = saved['manifest'].read_bytes()
            manifest = json.loads(manifest_bytes)
            groups = manifest['zarr_groups']
            group = next(name for name in groups if name.endswith('/polarizations/90/final_mask'))
            with xr.open_zarr(saved['zarr_store'], group=group, consolidated=True, chunks=None) as dataset:
                self.assertEqual(dataset.attrs['warnings'], 'low intensity')
                self.assertEqual(dataset.attrs['workup_status'], 'draft')
                self.assertFalse(dataset.attrs['workup_status_recorded'])
                self.assertTrue(dataset.attrs['has_warning'])
            notes(args['configuration'], 'draft', pol90='different note')
            row = catalog.build_results_catalog(directory).iloc[0]
            self.assertEqual(row['workup_status'], 'not_recorded')
            self.assertTrue(row['has_warnings'])
            self.assertIn('Scan 42; pol=90°: low intensity', row['scan_warnings'])
            self.assertNotIn('different note', row['scan_warnings'])
            self.assertEqual(row['review_status'], 'draft')
            self.assertEqual(saved['manifest'].read_bytes(), manifest_bytes)

    def test_status_filter_and_legacy_unknown_are_not_approval_or_no_warning(self):
        cfg = notes(configuration(), 'final', pol90='Check dark')
        # Historical exports can still carry their original status labels.
        manifest = {'configuration': cfg, 'workup_metadata': config.get_workup_metadata(cfg, include_status=True)}
        self.assertEqual(catalog._workup_annotations(manifest)['workup_status'], 'final')
        self.assertIsNone(catalog._workup_annotations({})['has_warnings'])
        self.assertEqual(catalog._workup_annotations({})['workup_status'], 'not_recorded')
        broken = deepcopy(manifest)
        broken['workup_metadata']['scans'][0]['scan_id'] = 999
        self.assertEqual(catalog._workup_annotations(broken)['workup_status'], 'unknown')
        manifest['workup_metadata']['has_warnings'] = False
        self.assertEqual(catalog._workup_annotations(manifest)['workup_status'], 'unknown')
        import pandas as pd
        rows = []
        for timestamp, status in [('2026-11-01', 'final'), ('2026-11-02', 'draft')]:
            row = dict.fromkeys(catalog.CATALOG_COLUMNS)
            row.update(scan_set_id='same', sample_description='sample', review_status='draft',
                       workup_status=status, saved_at_utc=pd.Timestamp(timestamp, tz='UTC'), manifest_path=timestamp)
            rows.append(row)
        table = pd.DataFrame(rows, columns=catalog.CATALOG_COLUMNS)
        self.assertEqual(catalog.select_results(table).iloc[0]['workup_status'], 'draft')
        self.assertEqual(catalog.select_results(table, workup_status='final').iloc[0]['workup_status'], 'final')
        self.assertTrue(catalog.select_results(table, review_status='approved').empty)

    def test_html_carries_saved_warnings_as_text_and_does_not_read_current_tomls(self):
        args = product_fixture()
        warning = 'Low intensity </script><script>evil()</script>'
        notes(args['configuration'], 'final', pol90=warning)
        self.addCleanup(figure_data.stop_capture)
        self.addCleanup(plt.close, 'all')
        with tempfile.TemporaryDirectory() as directory:
            saved = outputs.save_workup_results(**args, aggregate_anisotropy_results=None, output_root=directory)
            figure_data.start_capture('synthetic')
            fig, ax = plt.subplots(figsize=(3, 2))
            ax.plot([.01, .02], [.01, -.02])
            with patch.object(plt, 'show'):
                figures.show_named_figure(fig, 'anisotropy')
            figure_data.save_figure_data(saved, args['configuration'])
            notes(args['configuration'], 'draft', pol90='new note')
            html = Path(directory) / 'report.html'
            figure_data.build_figure_report([saved['output_directory']], html)
            source = html.read_text()
            self.assertNotIn('<script>evil()', source)
            payload = json.loads(source.split('<script id="figure-data" type="application/json">', 1)[1].split('</script>', 1)[0])
            annotation = payload['figures'][0]['annotations']
            self.assertEqual(annotation['workup_status'], 'not_recorded')
            self.assertIn(warning, annotation['scan_warnings'])
            self.assertNotIn('new note', annotation['scan_warnings'])
            self.assertIn("warning.textContent=", source)

    def test_notebook_save_refreshes_annotations_before_export_and_embedded_catalogs_match(self):
        root = Path(__file__).resolve().parents[1]
        book = json.loads((root / 'notebooks/workup.ipynb').read_text())
        save = ''.join(next(c for c in book['cells'] if c.get('id') == '1736de4e')['source'])
        self.assertLess(save.index('load_scan_set('), save.index('save_workup_results('))
        self.assertLess(save.index('apply_workup_metadata('), save.index('save_workup_results('))
        self.assertIn('workflow.assert_processing_current', save)
        for name, identifier in [('browse_results', 'portable-reader-setup'),
                                 ('summarize_anisotropy', 'summary-portable-reader')]:
            notebook = json.loads((root / f'notebooks/{name}.ipynb').read_text())
            namespace = {'__name__': '__main__'}
            exec(''.join(next(c for c in notebook['cells'] if c['id'] == identifier)['source']), namespace)
            self.assertEqual(namespace['CATALOG_COLUMNS'], catalog.CATALOG_COLUMNS)
            self.assertEqual(namespace['_workup_annotations']({}), catalog._workup_annotations({}))


if __name__ == '__main__':
    unittest.main()
