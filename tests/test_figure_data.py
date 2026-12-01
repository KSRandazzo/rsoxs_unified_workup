"""Numerical capture, scientific nonmutation, archive guards and browser recipes."""
import copy
import base64
import gzip
import io
import json
import tempfile
import shutil
import subprocess
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm
import numpy as np
import xarray as xr

from rsoxs_unified_workup import figure_data as fd, figures, plotting
import test_figure_archive as png_fixtures


def array(store, key):
    entry = store.entries[key]
    return np.frombuffer(gzip.decompress((store.directory / entry['filename']).read_bytes()),
                         dtype=entry['dtype']).reshape(entry['shape'])


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = fd.ArrayStore(Path(self.temp.name) / 'arrays')
        self.addCleanup(fd.stop_capture)
        self.addCleanup(plt.close, 'all')

    def test_lossless_arrays_masks_nan_and_content_deduplication(self):
        for values in (np.array([1., np.nan, -0., np.inf]), np.array([2**60], dtype=np.int64),
                       np.array([True, False]), np.array([1, 2], dtype=np.uint32)):
            key = self.store.put(values)
            self.assertEqual(key, self.store.put(values.copy()))
            np.testing.assert_array_equal(array(self.store, key), values)
        masked = np.ma.array([3., 4.], mask=[True, False])
        saved = self.store.masked(masked)
        np.testing.assert_array_equal(array(self.store, saved['values']), masked.data)
        np.testing.assert_array_equal(array(self.store, saved['mask']), masked.mask)
        with self.assertRaises(TypeError):
            self.store.put(np.array(['not scientific data']))

    def test_images_mesh_lines_histograms_scatter_geometry_and_original_values(self):
        fig, axes = plt.subplots(2, 3, figsize=(10, 6), constrained_layout=True)
        image = np.arange(16, dtype=float).reshape(4, 4) + 1
        im = axes[0, 0].imshow(image, origin='lower', norm=LogNorm(1, 16), cmap='jet')
        rgba = np.zeros((4, 4, 4), dtype=np.float32); rgba[1, 2] = [1, 0, .5, .6]
        axes[0, 0].imshow(rgba, origin='lower')
        source = np.ma.array([[.1, .2], [.3, -.4]], mask=[[0, 1], [0, 0]])
        mesh = axes[0, 1].pcolormesh([.01, .03], [284.8, 286], source, vmin=-.5, vmax=.5)
        fig.colorbar(mesh, ax=axes[0, 1])
        axes[0, 2].plot([.01, .02, .03], [.1, np.nan, -.1], label='measured curve')
        axes[0, 2].axvline(.02, linestyle=':'); axes[0, 2].legend()
        axes[1, 0].hist(np.arange(10), bins=5)
        scatter_x = (np.arange(3000) % 100).astype(float); scatter_x[-1] = np.nan
        axes[1, 1].scatter(scatter_x, np.arange(3000) // 100, s=2, alpha=.3)
        axes[1, 2].imshow(image, interpolation='none', origin='upper', norm=SymLogNorm(1))
        fig.canvas.draw()
        dpi = fig.dpi
        positions = [ax.get_position().bounds for ax in fig.axes]
        data_before = im.get_array().copy()
        result = fd._snapshot(fig, {'name': 'data-review', 'context': 'test'}, self.store)
        xml = ET.fromstring(result['svg'])
        for group in xml.iter('{http://www.w3.org/2000/svg}g'):
            if 'matrix(' in group.get('transform', '') and any(e.tag.endswith('canvas') for e in group.iter()):
                self.assertFalse(any('clip-path' in e.attrib for e in group.iter()))
        self.assertNotIn('<image', result['svg'])
        self.assertNotIn('data:image/', result['svg'])
        self.assertIn('foreignObject', result['svg'])
        self.assertEqual(fig.dpi, dpi)
        for ax, bounds in zip(fig.axes, positions):
            np.testing.assert_allclose(ax.get_position().bounds, bounds)
        np.testing.assert_array_equal(im.get_array(), data_before)
        self.assertNotIn('draw', im.__dict__)
        images = [a for a in result['artists'] if a and a['artist_type'] == 'AxesImage']
        np.testing.assert_array_equal(array(self.store, images[0]['array']['values']), image)
        self.assertEqual(images[0]['norm']['type'], 'LogNorm')
        self.assertEqual(images[0]['origin'], 'lower')
        lines = [a for a in result['artists'] if a and a['label'] == 'measured curve']
        np.testing.assert_array_equal(array(self.store, lines[0]['y']['values']), [.1, np.nan, -.1])
        meshes = [a for a in result['artists'] if a and a['artist_type'] == 'QuadMesh']
        np.testing.assert_array_equal(array(self.store, meshes[0]['array']['values']), source.data)
        np.testing.assert_array_equal(array(self.store, meshes[0]['array']['mask']), source.mask)
        self.assertTrue(any(l['kind'] in ('markers', 'paths') for l in result['layers']))
        for layer in result['layers']:
            if layer['kind'] == 'markers':
                self.assertTrue(np.isfinite(array(self.store, layer['points'])).all())
        self.assertTrue(all(l['rectilinear'] for l in result['layers'] if l['kind'] == 'mesh'))
        bars = [a for a in result['artists'] if a and a['artist_type'] == 'Rectangle' and a.get('axes_title') == axes[1, 0].get_title()]
        self.assertTrue(any(a['rectangle'][3] == 2 for a in bars))

    def test_nonuniform_log_mesh_and_cropped_axes_geometry(self):
        fig, ax = plt.subplots()
        ax.pcolormesh([.001, .01, .03], [280, 284, 287], np.ones((2, 2)))
        ax.set(xscale='log', xlim=(.005, .02), ylim=(282, 286))
        result = fd._snapshot(fig, {'name': 'zoom', 'context': ''}, self.store)
        self.assertEqual(result['axes'][0]['xscale'], 'log')
        self.assertEqual(result['axes'][0]['ylim'], [282, 286])
        layer = result['layers'][0]
        x = array(self.store, layer['x'])
        self.assertGreater(x[1] - x[0], x[2] - x[1])
        self.assertIn('clip-path', result['svg'])

    def test_capture_disabled_keeps_ordinary_display_and_data(self):
        fig, ax = plt.subplots(); ax.plot([1, 2], [3, 4])
        with patch.object(plt, 'show') as show, patch.object(fd, '_snapshot') as snapshot:
            figures.show_named_figure(fig, 'disabled')
        show.assert_called_once(); snapshot.assert_not_called()

    def test_capture_failure_restores_artists_and_normal_display_proceeds(self):
        fig, ax = plt.subplots(); image = ax.imshow(np.ones((3, 3)))
        image.set_rasterized(True)
        ax.pcolormesh(np.ones((3, 3)), edgecolors='black')
        fd.start_capture('synthetic')
        with patch.object(plt, 'show') as show, self.assertWarns(RuntimeWarning):
            figures.show_named_figure(fig, 'unsupported-edges')
        show.assert_called_once(); self.assertTrue(image.get_rasterized())
        self.assertNotIn('draw', image.__dict__)
        self.assertTrue(fd._session.failures)

    def test_same_saved_cell_rerun_replaces_its_records_other_cells_remain(self):
        notebook = Path(self.temp.name) / 'workup.ipynb'
        notebook.write_text(json.dumps({'cells': [
            {'cell_type': 'code', 'id': 'a', 'source': ['plot_a()']},
            {'cell_type': 'code', 'id': 'b', 'source': ['plot_b()']}]}))
        session = fd.CaptureSession('sample', notebook)
        self.addCleanup(session.temporary.cleanup)
        fig, ax = plt.subplots(); ax.plot([1, 2], [3, 4])
        for code, name in [('plot_a()', 'old'), ('plot_b()', 'other'), ('plot_a()', 'new')]:
            session.begin_cell(SimpleNamespace(raw_cell=code))
            session.capture(fig, {'name': name, 'context': ''})
        names = [json.loads(p.read_text())['name'] for records in session.records.values() for p in records]
        self.assertEqual(names, ['other', 'new'])
        session.end_cell(SimpleNamespace(error_in_exec=ValueError(), error_before_exec=None))
        self.assertIn('a', session.failures)
        session.begin_cell(SimpleNamespace(raw_cell='plot_a()'))
        self.assertNotIn('a', session.failures)
        # VS Code/Jupyter cell identities survive edits made before saving.
        shell = SimpleNamespace(kernel=SimpleNamespace(get_parent=lambda: {'metadata': {'cellId': 'stable-cell'}}))
        with patch('IPython.get_ipython', return_value=shell):
            session.begin_cell(SimpleNamespace(raw_cell='VMAX = .1; plot_a()'))
            session.capture(fig, {'name': 'before-edit', 'context': ''})
            session.begin_cell(SimpleNamespace(raw_cell='VMAX = .2; plot_a()'))
            session.capture(fig, {'name': 'after-edit', 'context': ''})
        self.assertEqual(len(session.records['kernel:stable-cell']), 1)

    def test_png_render_and_source_arrays_unchanged_after_capture(self):
        fig, ax = plt.subplots(figsize=(4, 3)); ax.plot([1, 2, 3], [2, 3, 1]); ax.set_title('Data')
        im = ax.imshow(np.arange(16).reshape(4, 4), extent=(0, 4, 0, 4), alpha=.2)
        before = io.BytesIO(); fig.savefig(before, format='png')
        fd._snapshot(fig, {'name': 'unchanged', 'context': ''}, self.store)
        after = io.BytesIO(); fig.savefig(after, format='png')
        self.assertEqual(before.getvalue(), after.getvalue())

    def test_actual_javascript_decoder_canvas_and_full_ui_syntax(self):
        node = shutil.which('node')
        if not node:
            candidates = list((Path('/homes/ksr2/.vscode-server/cli/servers')).glob('*/server/node'))
            node = str(candidates[0]) if candidates else None
        if not node:
            self.skipTest('Node unavailable; Python numerical/recipe tests still run')
        fig, axes = plt.subplots(1, 3)
        axes[0].imshow(np.arange(16).reshape(4, 4), origin='lower')
        axes[1].imshow(np.arange(16).reshape(4, 4), origin='upper', interpolation='none')
        axes[2].pcolormesh(np.ma.array([[.1, .2], [.3, .4]], mask=[[0, 1], [0, 0]]))
        figure = fd._snapshot(fig, {'name': 'browser-test', 'context': ''}, self.store)
        float_key = self.store.put(np.array([.1, np.nan, -0.]))
        int_key = self.store.put(np.array([2**60], dtype=np.int64))
        packed = {key: dict(entry, data=base64.b64encode((self.store.directory / entry['filename']).read_bytes()).decode())
                  for key, entry in self.store.entries.items()}
        payload = json.dumps(dict(figure=figure, arrays=packed, float_key=float_key, int_key=int_key))
        script = Path(__file__).with_name('figure_data_browser_check.js')
        template = Path(fd.__file__).with_name('figure_data_viewer.html')
        result = subprocess.run([node, str(script), str(template)], input=payload,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class ArchiveTests(unittest.TestCase):
    setUp = png_fixtures.FigureArchiveTests.setUp
    write_notebook = png_fixtures.FigureArchiveTests.write_notebook

    def capture(self):
        self.addCleanup(fd.stop_capture)
        self.addCleanup(plt.close, 'all')
        fd.start_capture('synthetic', notebook_path=self.notebook_path)
        fig, ax = plt.subplots(); ax.plot([.1, .2], [-.02, .03], label='real measured data')
        with patch.object(plt, 'show'):
            figures.show_named_figure(fig, 'measured-curve')

    def test_archive_keeps_scientific_files_and_no_png_or_executed_snapshot(self):
        self.capture()
        before = {p.relative_to(self.export): p.read_bytes() for p in self.export.rglob('*') if p.is_file()}
        result = fd.save_figure_data(self.summary, self.configuration)
        index, packed = fd.load_archive(self.export)
        self.assertEqual(result['figure_count'], 1)
        self.assertTrue(packed)
        self.assertEqual(index['figures'][0]['name'], 'measured-curve')
        folder = self.export / 'figure_data'
        self.assertFalse(list(folder.rglob('*.png')))
        self.assertTrue((folder / 'figure_data_viewer.html').is_file())
        notebook = json.loads((folder / 'workup_sources.ipynb').read_text())
        self.assertFalse(any(c.get('outputs') for c in notebook['cells']))
        for relative, data in before.items(): self.assertEqual((self.export / relative).read_bytes(), data)
        with self.assertRaises(FileExistsError): fd.save_figure_data(self.summary, self.configuration)

    def test_changed_configuration_wrong_scan_incomplete_and_capture_error_rejected(self):
        self.capture()
        changed = copy.deepcopy(self.configuration); changed['processing']['different'] = True
        with self.assertRaises(ValueError): fd.save_figure_data(self.summary, changed)
        fd._session.scan_set_id = 'other'
        with self.assertRaises(ValueError): fd.save_figure_data(self.summary, self.configuration)
        fd._session.scan_set_id = 'synthetic'; fd._session.failures['a'] = 'failure'
        with self.assertRaises(RuntimeError): fd.save_figure_data(self.summary, self.configuration)
        fd._session.failures.clear(); (self.export / 'workup.zarr' / '.zmetadata').unlink()
        with self.assertRaises(ValueError): fd.save_figure_data(self.summary, self.configuration)
        self.assertFalse((self.export / 'figure_data').exists())

    def test_failed_publication_and_concurrent_lock_leave_no_archive(self):
        self.capture()
        with patch.object(fd.shutil, 'copyfile', side_effect=OSError('disk full')), self.assertRaises(OSError):
            fd.save_figure_data(self.summary, self.configuration)
        self.assertFalse((self.export / 'figure_data').exists())
        self.assertFalse(list(self.export.glob('.figure-data.incomplete-*')))
        self.assertFalse((self.export / '.figure-data.lock').exists())
        (self.export / '.figure-data.lock').touch()
        with self.assertRaises(FileExistsError): fd.save_figure_data(self.summary, self.configuration)

    def test_integrity_paths_and_source_snapshots_verified(self):
        self.capture(); fd.save_figure_data(self.summary, self.configuration)
        path = self.export / 'figure_data' / 'figure_data_manifest.json'
        original = path.read_bytes(); index = json.loads(original)
        key = next(iter(index['arrays'])); index['arrays'][key]['filename'] = '../manifest.json'
        path.write_text(json.dumps(index))
        with self.assertRaises(ValueError): fd.load_archive(self.export)
        path.write_bytes(original)
        header = json.loads(original)
        float_key = next(k for k, e in header['arrays'].items() if e['dtype'] == '<f8')
        header['arrays'][float_key]['dtype'] = '<i8'
        path.write_text(json.dumps(header))
        with self.assertRaises(ValueError): fd.load_archive(self.export)
        path.write_bytes(original)
        data = self.export / 'figure_data' / 'arrays' / (key + '.bin.gz')
        data.write_bytes(b'changed')
        with self.assertRaises(ValueError): fd.load_archive(self.export)

    def test_html_offline_payload_no_png_sources_and_no_old_fallback(self):
        self.capture(); fd.save_figure_data(self.summary, self.configuration)
        output = self.root / 'reports' / 'numeric.html'
        result = fd.build_figure_report([self.export, self.root / 'missing-latest'], output)
        html = output.read_text()
        self.assertEqual(result['figure_count'], 1)
        self.assertNotIn('data:image/png', html)
        self.assertNotIn('fetch(', html)
        self.assertIn('DecompressionStream', html)
        self.assertIn('DOMParser', html)
        self.assertIn('older exports are not substituted', html)
        with self.assertRaises(ValueError): fd.build_figure_report([self.root / 'missing-latest'], output)
        self.assertEqual(output.read_text(), html)

    def test_changed_manifest_rejects_report_without_overwriting(self):
        self.capture(); fd.save_figure_data(self.summary, self.configuration)
        output = self.root / 'report.html'; output.write_text('keep me')
        self.summary['manifest'].write_text('{}')
        with self.assertRaises(ValueError): fd.build_figure_report([self.export], output)
        self.assertEqual(output.read_text(), 'keep me')


class ScientificPlotCoverageTests(unittest.TestCase):
    setUp = CaptureTests.setUp
    def test_real_beam_center_review_includes_cost_grids_and_fit_curves(self):
        q = np.linspace(.01, .03, 15)
        fine = xr.DataArray([[.3, .1], [.2, .4]], dims=('y', 'x'), coords={'x': [10., 10.1], 'y': [11., 11.1]})
        coarse = fine.copy(deep=True) * 10
        selected = xr.DataArray(np.ones((1, 32, 32)) * 100, dims=('energy', 'pix_y', 'pix_x'))
        fit = {'fit_settings': {'q_target': .02, 'q_window_halfwidth': .005},
               'fine_best': {'x': 10., 'y': 11.}, 'coarse_best': {'x': 10., 'y': 11.},
               'selected_remesh': xr.DataArray(np.ones((8, 15)), dims=('chi', 'q'), coords={'chi': np.arange(8)*45, 'q': q}),
               'selected_data': selected, 'coarse_grid': coarse, 'fine_grid': fine,
               'polarization_deg': 0, 'actual_fit_energy': 284.8,
               'intensity_curves': {90: {'q': q, 'intensity': np.arange(15)+1.}},
               'fit_curves': {90: {'q_fit': q, 'intensity_fit': np.arange(15)+1.,
                                 'q_smooth': q, 'intensity_smooth': np.arange(15)+1.5}}}
        fd.start_capture('synthetic')
        with patch.object(plt, 'show'):
            plotting.plot_beam_center_fit(fit, {'scan_id': 42, 'sample_name': 'sample', 'base_description': 'test'})
        self.assertFalse(fd._session.failures)
        record = json.loads(next(iter(fd._session.records.values()))[0].read_text())
        actual = [array(fd._session.store, a['array']['values']) for a in record['artists'] if a and a['artist_type'] == 'QuadMesh']
        self.assertTrue(any(np.array_equal(x, fine.values) for x in actual))
        self.assertTrue(any(np.array_equal(x, coarse.values) for x in actual))
        line = next(a for a in record['artists'] if a and a['label'] == '90° fit')
        np.testing.assert_array_equal(array(fd._session.store, line['y']['values']), fit['fit_curves'][90]['intensity_smooth'])

    def test_actual_pointwise_normalization_intensity_and_sector_review_plots(self):
        from test_ring_window import window_product
        from rsoxs_unified_workup import normalized_intensity_review
        product = window_product((0, 90, 45, 135))
        cfg, scans = product['configuration'], product['scans']
        fd.start_capture('synthetic')
        with patch.object(plt, 'show'):
            plotting.plot_chi_averaged_pointwise_review(scans, product['pointwise_anisotropy_results'],
                product['chi_averaged_pointwise_results'], cfg['processing'])
            plotting.plot_ring_mean_intensity_review(scans, cfg['processing'])
            plotting.plot_normalization_review(scans, cfg['processing'])
            normalized_intensity_review.plot_normalized_intensity_chi(cfg, scans, [284.8, 286], q_value=.02, q_bins=1)
        self.assertFalse(fd._session.failures)
        self.assertGreater(sum(map(len, fd._session.records.values())), 4)

    def test_actual_delongchamp_rgba_mask_overlays_and_dark_audit(self):
        from test_delongchamp_overlays import detector_fixture
        from test_dark_subtraction_audit import offline_fixture
        from rsoxs_unified_workup import delongchamp, dark_audit, loading
        product = detector_fixture((0, 90, 45, 135))
        results = delongchamp.calculate_delongchamp_anisotropy(product['configuration'], product['scans'], overlay_energy_ev=284.8)
        fd.start_capture('synthetic')
        with patch.object(plt, 'show'):
            plotting.plot_delongchamp_review(results, scans=product['scans'], energy_markers_ev=[284.8, 286])
            loader, cfg = offline_fixture()
            scans = loading.load_scans(loader, cfg, capture_dark_audit=True)
            dark_audit.plot_dark_subtraction_review(scans, {'plotting': {'energies_ev': [284.8]}, 'beam_center_fit': {'fit_energy': 284.8}})
        self.assertFalse(fd._session.failures)
        self.assertEqual(sum(map(len, fd._session.records.values())), 4)

    def test_actual_angular_fit_classic_and_integration_review_families(self):
        from test_review_first_workflow import fixture
        from test_delongchamp_overlays import detector_fixture
        from test_ring_window import window_product
        from rsoxs_unified_workup import angular_fit, workflow, delongchamp, normalization
        from rsoxs_unified_workup import classic_anisotropy as classic
        fd.start_capture('synthetic')
        cfg, scans, data = fixture()
        reviews = angular_fit.fit_review_energy_waveforms(cfg, scans, data)
        maps = angular_fit.fit_scan_set_angular_maps(cfg, scans, data, progress=False)
        with patch.object(plt, 'show'):
            plotting.plot_review_energy_waveforms(reviews)
            plotting.plot_angular_anisotropy_map_review(maps,
                slice_fits=workflow.map_references_from_energy_reviews(reviews),
                energy_range_ev=(284., 287.), energy_markers_ev=[284.8, 286.])
            product = detector_fixture((0, 90))
            cfg, scans = product['configuration'], product['scans']
            cfg['processing']['normalization'] = dict(chi_start_degrees=90., chi_end_degrees=270.)
            for record in scans.values():
                record['integration']['clean_uncapped_q'] = record['integration']['clean']
                record['normalization'] = normalization.normalize_scan(record, cfg['processing'])
            selected = delongchamp.calculate_delongchamp_anisotropy(cfg, scans, overlay_energy_ev=284.8)
            results = classic.calculate_classic_anisotropy(cfg, scans, selected)
            classic.plot_classic_review(results, scans, energy_markers_ev=[284.8])
            p = window_product()
            record = p['scans'][0]
            record['integration']['remeshed_mask'] = xr.ones_like(record['integration']['remeshed'])
            record['integration']['remeshed_ones'] = xr.ones_like(record['integration']['remeshed'])
            record['integration']['postmask_threshold'] = .5
            plotting.plot_integration_review(record, p['configuration']['processing'])
        self.assertFalse(fd._session.failures)
        names = [json.loads(path.read_bytes())['name'] for records in fd._session.records.values() for path in records]
        self.assertIn('angular-sinusoid-parameter-and-quality-maps', names)
        self.assertIn('final-integration-review', names)


if __name__ == '__main__':
    unittest.main()
