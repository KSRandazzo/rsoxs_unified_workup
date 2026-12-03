"""Explicit revisions preserve scientific files, identities, history and portable readers."""
import ast
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt

from rsoxs_unified_workup import catalog, config, metadata, outputs, presentation, figure_data
from test_portable_results_browser import blocked_imports

ROOT = Path(__file__).resolve().parents[1]
SCAN = 'ksr216_2026apr_repeats_01'


def fingerprints(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob('*') if path.is_file()}


class MetadataUpdateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cfg = self.root / 'config'
        shutil.copytree(ROOT / 'config', self.cfg)
        self.export = self.root / 'results/runs/save' / SCAN
        store = self.export / 'workup.zarr'
        store.mkdir(parents=True)
        (store / '.zgroup').write_text('{}')
        (store / '.zmetadata').write_text('{}')
        (store / 'untouched-data').write_bytes(b'original numerical array bytes')
        configuration = outputs._json_ready(config.load_scan_set(SCAN, config_dir=self.cfg))
        self.manifest = dict(scan_set_id=SCAN, generated_at_utc='2026-12-01T00:00:00Z',
                             review_status='draft', zarr_store='workup.zarr',
                             zarr_groups={'scans/0/clean': ['clean']}, configuration=configuration,
                             workup_metadata=config.get_workup_metadata(configuration))
        self.path = self.export / 'manifest.json'
        self.path.write_text(json.dumps(self.manifest, allow_nan=False))
        self.before = fingerprints(self.export)

    def sample_edit(self, **fields):
        path = self.cfg / 'samples.csv'
        with path.open(newline='') as file:
            reader = csv.DictReader(file)
            names, rows = reader.fieldnames, list(reader)
        for row in rows:
            if row['sample_id'] == 'ksr216':
                row.update({key: str(value) if value is not None else '' for key, value in fields.items()})
        with path.open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=names)
            writer.writeheader(); writer.writerows(rows)

    def warning_edit(self):
        path = self.cfg / 'processing' / (SCAN + '.toml')
        text = path.read_text().replace('status = "draft"', 'status = "final"').replace('pol0 = ""', 'pol0 = "Low intensity"')
        path.write_text(text)

    def preview(self):
        return metadata.preview_metadata_update(self.export, config_dir=self.cfg)

    def publish(self):
        return metadata.publish_metadata_update(self.preview(), updated_by='tester', note='Descriptor correction', confirm=True)

    def assert_scientific_unchanged(self):
        actual = fingerprints(self.export)
        for name, digest in self.before.items():
            self.assertEqual(actual[name], digest, name)

    def test_csv_and_toml_edits_alone_have_no_retroactive_effect(self):
        original = catalog._catalog_row(self.path)
        self.sample_edit(mw_g_mol=999999, specimen_description='Corrected sample')
        self.warning_edit()
        after = catalog._catalog_row(self.path)
        self.assertEqual(after['mw_g_mol'], original['mw_g_mol'])
        self.assertEqual(after['workup_status'], original['workup_status'])
        self.assertEqual(after['metadata_update_status'], 'original')
        self.assert_scientific_unchanged()

    def test_preview_is_read_only_and_publish_updates_only_whitelisted_metadata(self):
        self.sample_edit(mw_g_mol=900000, notes='New observation', specimen_description='Corrected specimen')
        self.warning_edit()
        previous = fingerprints(self.root)
        preview = self.preview()
        self.assertEqual(previous, fingerprints(self.root))
        fields = {c['field'] for c in preview['changes']}
        self.assertIn('sample.mw_g_mol', fields)
        self.assertNotIn('workup.workup_status', fields)
        self.assertNotIn('workup.status_recorded', fields)
        self.assertTrue(any('pol=0°' in field for field in fields))
        result = metadata.publish_metadata_update(preview, updated_by='tester', confirm=True)
        event = json.loads(Path(result['metadata_record']).read_text())
        self.assertEqual(event['manifest_sha256'], hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(event['sample_id'], 'ksr216')
        self.assertIn('samples', event['sources'])
        self.assertIn('processing', event['sources'])
        row = catalog._catalog_row(self.path)
        self.assertEqual(row['mw_g_mol'], 900000)
        self.assertEqual(row['workup_status'], 'not_recorded')
        self.assertIn('Low intensity', row['scan_warnings'])
        self.assertEqual(row['review_status'], 'draft')
        effective = catalog.read_export_metadata(self.path)['effective_manifest']
        self.assertEqual(effective['configuration']['processing'], self.manifest['configuration']['processing'])
        self.assertEqual(effective['configuration']['scans'], self.manifest['configuration']['scans'])
        self.assert_scientific_unchanged()

    def test_toml_status_only_is_not_a_metadata_change(self):
        path = self.cfg / 'processing' / (SCAN + '.toml')
        path.write_text(path.read_text().replace('status = "draft"', 'status = "final"'))
        preview = self.preview()
        self.assertEqual(preview['changes'], [])
        self.assertFalse(preview['source_processing_differs'])
        self.assertFalse(preview['snapshot']['workup_metadata']['status_recorded'])
        with self.assertRaisesRegex(ValueError, 'No metadata changes'):
            metadata.publish_metadata_update(preview, updated_by='tester', confirm=True)
        self.assertFalse((self.export / 'metadata_updates').exists())

    def test_old_final_label_survives_new_warning_revision(self):
        old = deepcopy(self.manifest)
        old['workup_metadata']['workup_status'] = 'final'
        old['workup_metadata']['status_recorded'] = True
        self.path.write_text(json.dumps(old))
        self.warning_edit()
        preview = self.preview()
        self.assertFalse(any(c['field'].startswith('workup.status') or c['field'] == 'workup.workup_status'
                             for c in preview['changes']))
        result = metadata.publish_metadata_update(preview, updated_by='tester', confirm=True)
        self.assertEqual(json.loads(Path(result['metadata_record']).read_text())['schema_version'], 2)
        self.assertEqual(catalog._catalog_row(self.path)['workup_status'], 'final')
        self.assertIn('Low intensity', catalog._catalog_row(self.path)['scan_warnings'])

    def test_legacy_status_revision_is_readable_and_next_revision_preserves_it(self):
        self.sample_edit(notes='First')
        result = self.publish()
        path = Path(result['metadata_record'])
        event = json.loads(path.read_text())
        event['schema_version'] = 1
        event['snapshot']['workup_metadata'].update(workup_status='final', status_recorded=True)
        effective = catalog._validate_metadata_snapshot(self.manifest, event['snapshot'])
        event['changes'] = catalog._metadata_changes(self.manifest, effective)
        path.write_text(json.dumps(event))
        self.assertEqual(catalog._catalog_row(self.path)['workup_status'], 'final')
        self.sample_edit(notes='Second')
        self.publish()
        self.assertEqual(catalog._catalog_row(self.path)['workup_status'], 'final')
        self.assertEqual(catalog.read_export_metadata(self.path)['metadata_update_count'], 2)

    def test_new_revision_cannot_smuggle_a_status_change(self):
        self.sample_edit(notes='Updated')
        result = self.publish()
        path = Path(result['metadata_record'])
        event = json.loads(path.read_text())
        event['snapshot']['workup_metadata'].update(workup_status='final', status_recorded=True)
        path.write_text(json.dumps(event))
        with self.assertRaisesRegex(ValueError, 'TOML-only bookkeeping'):
            catalog.read_export_metadata(self.path)

    def test_explicit_confirmation_author_and_no_change_guards(self):
        self.sample_edit(notes='note')
        with self.assertRaisesRegex(ValueError, 'confirm'):
            metadata.publish_metadata_update(self.preview(), updated_by='tester')
        with self.assertRaisesRegex(ValueError, 'username'):
            metadata.publish_metadata_update(self.preview(), updated_by='', confirm=True)
        self.publish()
        with self.assertRaisesRegex(ValueError, 'No metadata changes'):
            self.publish()

    def test_stale_source_history_manifest_or_tampered_preview_is_rejected(self):
        self.sample_edit(notes='First')
        preview = self.preview()
        self.sample_edit(notes='Second')
        with self.assertRaisesRegex(ValueError, 'changed since preview'):
            metadata.publish_metadata_update(preview, updated_by='tester', confirm=True)
        preview = self.preview()
        self.publish()
        with self.assertRaisesRegex(ValueError, 'changed since preview'):
            metadata.publish_metadata_update(preview, updated_by='tester', confirm=True)
        self.sample_edit(notes='Third')
        preview = self.preview()
        preview['snapshot']['sample']['mw_g_mol'] = 1
        with self.assertRaisesRegex(ValueError, 'changed since preview'):
            metadata.publish_metadata_update(preview, updated_by='tester', confirm=True)
        preview = self.preview()
        self.path.write_text(self.path.read_text() + '\n')
        with self.assertRaises(ValueError):
            metadata.publish_metadata_update(preview, updated_by='tester', confirm=True)

    def test_history_is_append_only_and_relocatable_and_allows_corrections(self):
        self.sample_edit(notes='First')
        first = self.publish()
        raw = Path(first['metadata_record']).read_bytes()
        self.sample_edit(notes='Second')
        self.publish()
        self.assertEqual(Path(first['metadata_record']).read_bytes(), raw)
        saved = catalog.read_export_metadata(self.path)
        self.assertEqual(saved['metadata_update_count'], 2)
        self.assertEqual(saved['effective_manifest']['configuration']['sample']['notes'], 'Second')
        destination = self.root / 'relocated'
        shutil.copytree(self.export, destination)
        moved = catalog.read_export_metadata(destination / 'manifest.json')
        self.assertEqual(moved['revision_sha256'], saved['revision_sha256'])
        self.assertEqual(moved['effective_manifest'], saved['effective_manifest'])
        self.assert_scientific_unchanged()

    def test_invalid_history_keeps_latest_export_but_is_flagged_and_not_applied(self):
        self.sample_edit(mw_g_mol=900000)
        result = self.publish()
        event = Path(result['metadata_record'])
        record = json.loads(event.read_text())
        record['snapshot']['sample']['mw_g_mol'] = 800000
        event.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'change log'):
            catalog.read_export_metadata(self.path)
        row = catalog._catalog_row(self.path)
        self.assertEqual(row['metadata_update_status'], 'invalid')
        self.assertEqual(row['mw_g_mol'], self.manifest['configuration']['sample']['mw_g_mol'])
        view = catalog.select_results(catalog.build_results_catalog(self.root / 'results'), latest_only=True)
        self.assertEqual(len(view), 1)
        self.assertEqual(view.iloc[0]['metadata_update_status'], 'invalid')

    def test_prohibited_fields_wrong_warning_identity_and_invalid_numbers(self):
        self.sample_edit(notes='note')
        preview = self.preview()
        for key, value in [('beam_center', {'x': 3}), ('sample_id', 'another'), ('mw_g_mol', -4), ('pdi', True)]:
            snapshot = deepcopy(preview['snapshot'])
            snapshot['sample'][key] = value
            with self.assertRaises(ValueError):
                catalog._validate_metadata_snapshot(self.manifest, snapshot)
        snapshot = deepcopy(preview['snapshot'])
        snapshot['workup_metadata']['scans'][0]['scan_id'] = 999999
        with self.assertRaisesRegex(ValueError, 'identities'):
            catalog._validate_metadata_snapshot(self.manifest, snapshot)

    def test_changed_run_id_is_rejected_not_matched_by_polarization_alone(self):
        path = self.cfg / 'scan_sets.csv'
        scan_id = self.manifest['configuration']['scans'][0]['scan_id']
        path.write_text(path.read_text().replace(str(scan_id), '999999'))
        with self.assertRaisesRegex(ValueError, 'run/polarization'):
            self.preview()

    def test_current_processing_changes_are_explicitly_ignored(self):
        self.sample_edit(notes='Metadata only')
        path = self.cfg / 'processing' / (SCAN + '.toml')
        path.write_text(path.read_text().replace('reflection_mode = "none"', 'reflection_mode = "fourfold"'))
        preview = self.preview()
        self.assertTrue(preview['source_processing_differs'])
        self.publish()
        saved = catalog.read_export_metadata(self.path)
        self.assertEqual(saved['effective_manifest']['configuration']['processing'], self.manifest['configuration']['processing'])

    def test_concurrent_lock_and_failed_atomic_publication_leave_no_partial_record(self):
        self.sample_edit(notes='note')
        history = self.export / 'metadata_updates'
        history.mkdir(); lock = history / '.metadata.lock'; lock.touch()
        with self.assertRaises(RuntimeError):
            self.publish()
        lock.unlink()
        with patch.object(metadata.os, 'link', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.publish()
        self.assertEqual(list(history.iterdir()), [])
        self.assert_scientific_unchanged()

    def test_broken_chain_and_symlink_records_fail_closed(self):
        self.sample_edit(notes='one'); first = self.publish()
        self.sample_edit(notes='two'); second = self.publish()
        Path(first['metadata_record']).unlink()
        with self.assertRaisesRegex(ValueError, 'chain'):
            catalog.read_export_metadata(self.path)
        Path(second['metadata_record']).unlink()
        (self.export / 'metadata_updates' / 'fake.json').symlink_to(self.path)
        with self.assertRaisesRegex(ValueError, 'symbolic'):
            catalog.read_export_metadata(self.path)

    def test_portable_notebook_reader_uses_revision_without_processing_imports(self):
        self.sample_edit(mw_g_mol=900000); self.publish()
        for name, identifier in [('browse_results', 'portable-reader-setup'), ('summarize_anisotropy', 'summary-portable-reader')]:
            notebook = json.loads((ROOT / 'notebooks' / (name + '.ipynb')).read_text())
            source = ''.join(next(c for c in notebook['cells'] if c['id'] == identifier)['source'])
            ns = {}
            with blocked_imports({'xarray', 'zarr'}):
                exec(compile(source, identifier, 'exec'), ns)
                row = ns['_catalog_row'](self.path)
            self.assertEqual(row['mw_g_mol'], 900000)
            self.assertEqual(row['metadata_update_status'], 'updated')

    def test_editing_cells_default_to_no_writes_and_clear_stale_preview(self):
        notebook = json.loads((ROOT / 'notebooks/browse_results.ipynb').read_text())
        ns = {'_metadata_preview': 'stale'}
        with blocked_imports():
            for identifier in ('metadata-update-preview', 'metadata-update-confirm'):
                source = ''.join(next(c for c in notebook['cells'] if c['id'] == identifier)['source'])
                exec(compile(source, identifier, 'exec'), ns)
        self.assertNotIn('_metadata_preview', ns)
        self.assertFalse((self.export / 'metadata_updates').exists())

    def test_approval_is_not_created_or_changed_by_metadata_bookkeeping(self):
        from rsoxs_unified_workup.review import set_export_review_status
        set_export_review_status(self.export, 'approved', reviewer='human', note='Reviewed original data', confirm=True)
        before = fingerprints(self.export / 'reviews')
        self.warning_edit(); self.publish()
        self.assertEqual(before, fingerprints(self.export / 'reviews'))
        self.assertEqual(catalog._catalog_row(self.path)['review_status'], 'approved')

    def test_report_build_uses_revision_and_keeps_scientific_archive_intact(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            store = figure_data.ArrayStore(folder / 'arrays')
            old_sample = self.manifest['configuration']['sample']
            title = catalog.sample_details(old_sample)
            fig, ax = plt.subplots(figsize=(7, 4)); self.addCleanup(plt.close, fig)
            fig.suptitle(title); ax.plot([.01, .02], [-.01, .02])
            record = figure_data._snapshot(fig, dict(name='anisotropy-review', context=title), store)
            archive = self.export / 'figure_data'; archive.mkdir()
            shutil.copytree(store.directory, archive / 'arrays')
            index = dict(schema_version=1, scan_set_id=SCAN, arrays=store.entries, figures=[record],
                         export_manifest_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest())
            (archive / 'figure_data_manifest.json').write_text(json.dumps(index))
            before = fingerprints(archive)
            self.sample_edit(mw_g_mol=900000)
            published = self.publish()
            report = self.root / 'report.html'
            figure_data.build_figure_report([self.export], report)
            payload = json.loads(report.read_text().split('<script id="figure-data" type="application/json">')[1].split('</script>')[0])
            shown = payload['figures'][0]
            self.assertEqual(shown['metadata_update']['metadata_revision'], published['metadata_revision'])
            self.assertIn('900 kDa', shown['sample_description'])
            self.assertIn('900 kDa', shown['svg'])
            self.assertEqual(shown['artists'], record['artists'])
            self.assertEqual(shown['layers'], record['layers'])
            self.assertEqual(before, fingerprints(archive))
            self.assert_scientific_unchanged()

    def test_history_latest_timestamp_does_not_change_latest_scientific_save(self):
        older = self.root / 'results/runs/older' / SCAN
        shutil.copytree(self.export, older)
        manifest = deepcopy(self.manifest); manifest['generated_at_utc'] = '2026-11-01T00:00:00Z'
        (older / 'manifest.json').write_text(json.dumps(manifest))
        self.sample_edit(notes='Correct an old label')
        metadata.publish_metadata_update(metadata.preview_metadata_update(older, config_dir=self.cfg), updated_by='tester', confirm=True)
        view = catalog.select_results(catalog.build_results_catalog(self.root / 'results'), latest_only=True)
        self.assertEqual(view.iloc[0]['manifest_path'], str(self.path.resolve()))

    def test_missing_store_and_wrong_source_sample_are_rejected(self):
        path = self.cfg / 'scan_sets.csv'
        text = path.read_text()
        lines = text.splitlines()
        for index, line in enumerate(lines):
            if line.startswith(SCAN + ','):
                lines[index] = line.replace(',ksr216,', ',ksr215,', 1)
        path.write_text('\n'.join(lines) + '\n')
        with self.assertRaisesRegex(ValueError, 'sample identity'):
            self.preview()
        (self.export / 'workup.zarr/.zmetadata').unlink()
        with self.assertRaisesRegex(ValueError, 'finalized'):
            self.preview()


class PresentationRevisionTests(unittest.TestCase):
    def test_vector_titles_change_without_numeric_data_or_geometry_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            fig, ax = plt.subplots(figsize=(7, 4))
            self.addCleanup(plt.close, fig)
            old = dict(sample_name='Original sample', polymer='PS', mw_g_mol=100000, diameter_nm=20)
            new = dict(old, sample_name='Renamed sample', mw_g_mol=200000)
            title = old['sample_name'] + ' | ' + catalog.sample_details(old)
            fig.suptitle(title)
            ax.plot([1, 2], [3, 4], label='scientific curve'); ax.set_title('pol=0°')
            store = figure_data.ArrayStore(Path(folder) / 'arrays')
            captured = figure_data._snapshot(fig, {'name': 'test', 'context': title}, store)
            original = deepcopy(captured)
            presented = presentation.present_figure(captured, old, new)
            self.assertIn('Renamed sample', presented['svg'])
            self.assertIn('200 kDa', presented['svg'])
            self.assertEqual(presented['metadata_relabel_count'], 1)
            self.assertEqual(captured, original)
            for key in ('artists', 'axes', 'layers', 'size_inches'):
                self.assertEqual(presented[key], original[key])
            # Scientific curve paths, clip paths and shared glyph defs survive.
            a = ET.fromstring(captured['svg']); b = ET.fromstring(presented['svg'])
            ns = '{http://www.w3.org/2000/svg}'
            before = {g.attrib.get('id'): ET.tostring(g) for g in a.iter(ns+'g') if g.attrib.get('id','').startswith('line2d_')}
            after = {g.attrib.get('id'): ET.tostring(g) for g in b.iter(ns+'g') if g.attrib.get('id','').startswith('line2d_')}
            self.assertEqual(before, after)
            self.assertEqual(len(list(a.iter(ns+'defs'))), len(list(b.iter(ns+'defs'))))

    def test_unrecognized_or_unchanged_labels_are_not_guessed(self):
        figure = dict(context='Historical unknown', svg='<svg xmlns="http://www.w3.org/2000/svg"></svg>', layers=[], artists=[])
        old = dict(polymer='PS', mw_g_mol=100000)
        self.assertEqual(presentation.present_figure(figure, old, old)['svg'], figure['svg'])
        self.assertEqual(presentation.present_figure(figure, old, dict(old, mw_g_mol=200000))['svg'], figure['svg'])

    def test_metadata_is_plain_text_not_html_or_math_and_stays_valid_xml(self):
        with tempfile.TemporaryDirectory() as folder:
            fig, ax = plt.subplots(); self.addCleanup(plt.close, fig)
            old = dict(sample_name='Original')
            fig.suptitle('Original')
            source = figure_data._snapshot(fig, dict(name='test', context='Original'), figure_data.ArrayStore(folder))
            updated = presentation.present_figure(source, old, dict(sample_name='<script> -- $not_math'))
            ET.fromstring(updated['svg'])
            self.assertNotIn('<script>', updated['svg'])
            self.assertIn('&lt;script&gt;', updated['svg'])

    def test_numeric_sample_name_does_not_relabel_axis_ticks_or_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            fig, ax = plt.subplots(); self.addCleanup(plt.close, fig)
            fig.suptitle('1'); ax.plot([0, 1], [0, 1]); ax.set_xlabel('1'); ax.set_ylabel('1')
            source = figure_data._snapshot(fig, dict(name='test', context='1'), figure_data.ArrayStore(folder))
            updated = presentation.present_figure(source, dict(sample_name='1'), dict(sample_name='Renamed'))
            before = ET.fromstring(source['svg']); after = ET.fromstring(updated['svg'])
            ns = '{http://www.w3.org/2000/svg}'
            axis_before = [ET.tostring(g) for g in before.iter(ns+'g') if g.get('id','').startswith('matplotlib.axis_')]
            axis_after = [ET.tostring(g) for g in after.iter(ns+'g') if g.get('id','').startswith('matplotlib.axis_')]
            self.assertEqual(axis_before, axis_after)
            self.assertEqual(updated['metadata_relabel_count'], 1)
