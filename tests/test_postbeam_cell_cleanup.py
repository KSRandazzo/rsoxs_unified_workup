"""Regression tests for the four combined processing/review cells."""
import ast
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import xarray as xr

from rsoxs_unified_workup import config, integration, normalization, plotting, workflow

NOTEBOOK = Path(__file__).resolve().parents[1] / 'notebooks/workup.ipynb'
IDS = ('ae63603c', '93334033', '91caf388', 'd3d8c651')


def source(cell_id):
    book = json.loads(NOTEBOOK.read_text())
    return ''.join(next(c for c in book['cells'] if c['id'] == cell_id)['source'])


def run(cell_id, namespace):
    output = io.StringIO()
    with patch('importlib.reload', side_effect=lambda module: module), redirect_stdout(output):
        exec(compile(source(cell_id), str(NOTEBOOK), 'exec'), namespace)
    return output.getvalue()


def fixture(pols=(0, 90), shared=False):
    energies = [280., 284.8, 286.]
    values = xr.DataArray(np.arange(36, dtype=float).reshape(3, 4, 3) + 1,
                         dims=('energy', 'chi', 'q'),
                         coords={'energy': energies, 'chi': [-135., -45., 45., 135.],
                                 'q': [.01, .02, .03]})
    records = {}
    for i, pol in enumerate(pols):
        clean = values.copy(deep=True) * (i + 1)
        records[pol] = {'scan_set_id': 'example', 'scan_id': 100 if shared else 100 + i,
                        'scan_type': 'long', 'polarization_deg': pol,
                        'integration': {'clean': clean, 'clean_uncapped_q': clean.copy(deep=True)},
                        'au_mesh_current': xr.DataArray([2., 4., 5.], dims='energy',
                                                       coords={'energy': energies})}
    cfg = {'scan_set': {'scan_set_id': 'example'},
           'scans': [{'scan_id': r['scan_id'], 'polarization_deg': p} for p, r in records.items()],
           'processing': {'integration': {'postmask_threshold': 1.},
                          'plotting': {'energies_ev': [284.8, 286.]},
                          'normalization': {'chi_start_degrees': 90.,
                                            'chi_end_degrees': 270.},
                          'flux_correction': {'enabled': True}}}
    ns = {'scan': records, 'SCAN_SET_ID': 'example', 'configuration': deepcopy(cfg),
          'workflow': workflow, 'np': np,
          '_integrated_settings': workflow.stage_configuration(cfg, 'integration'),
          '_anisotropy_review': object(), 'angular_anisotropy_map_results': object()}
    return cfg, records, ns


class PostBeamCellTests(unittest.TestCase):
    def test_four_chunks_one_reload_per_module_before_calculation(self):
        book = json.loads(NOTEBOOK.read_text())
        ids = [c['id'] for c in book['cells']]
        positions = [next(i for i, c in enumerate(book['cells']) if c['id'] == cell_id) for cell_id in IDS]
        self.assertEqual(positions[:3], list(range(positions[0], positions[0] + 3)))
        self.assertEqual(positions[3], positions[2] + 3)
        self.assertEqual(ids[positions[2]+1:positions[3]],
                         ['normalized-intensity-chi-notes', 'normalized-intensity-chi-review'])
        for cell_id in IDS:
            tree = ast.parse(source(cell_id))
            names = []
            for node in tree.body:
                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                    call = node.value
                    if isinstance(call.func, ast.Name) and call.func.id == 'reload':
                        names.append(call.args[0].id)
            expected = 'integration' if cell_id in IDS[:2] else 'normalization'
            self.assertEqual(names, ['workup_config', expected, 'workup_plotting'])
            last_reload = max(node.lineno for node in tree.body if isinstance(node, ast.Expr)
                              and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                              and node.value.func.id == 'reload')
            first_loop = min(node.lineno for node in tree.body if isinstance(node, ast.For))
            self.assertLess(last_reload, first_loop)

    def test_integration_and_dark_review_each_polarization_once(self):
        for pols in ((0, 90), (0, 90, 45, 135)):
            for shared in (False, True):
                with self.subTest(pols=pols, shared=shared), ExitStack() as stack:
                    cfg, records, ns = fixture(pols, shared)
                    load = stack.enter_context(patch.object(config, 'load_scan_set', side_effect=lambda _: deepcopy(cfg)))
                    integrate = stack.enter_context(patch.object(integration, 'integrate_scan',
                        side_effect=lambda scan_record, processing: scan_record['integration']))
                    dark = stack.enter_context(patch.object(integration, 'integrate_dark_scan',
                        side_effect=lambda scan_record, processing: {'dark_frame_index': 0,
                                                                   'darks_clean': scan_record['integration']['clean']}))
                    review = stack.enter_context(patch.object(plotting, 'plot_integration_review'))
                    dark_review = stack.enter_context(patch.object(plotting, 'plot_dark_integration_review'))
                    run(IDS[0], ns)
                    self.assertNotIn('_anisotropy_review', ns)
                    self.assertIsNone(ns['angular_anisotropy_map_results'])
                    run(IDS[1], ns)
                    self.assertEqual(integrate.call_count, len(pols))
                    self.assertEqual(dark.call_count, len(pols))
                    self.assertEqual(review.call_count, len(pols))
                    self.assertEqual(dark_review.call_count, len(pols))
                    self.assertEqual(load.call_count, 2)
                    self.assertEqual([call.kwargs['scan_record']['polarization_deg']
                                      for call in dark_review.call_args_list], list(pols))
                    self.assertTrue(all(call.kwargs['processing'] is ns['configuration']['processing']
                                        for call in dark.call_args_list + dark_review.call_args_list))

    def test_real_normalization_unchanged_and_snapshot_before_plot(self):
        cfg, records, ns = fixture()
        expected = {pol: normalization.normalize_scan(record, cfg['processing']) for pol, record in records.items()}
        def review(scans, processing):
            self.assertEqual(ns['_normalized_settings'], workflow.stage_configuration(ns['configuration'], 'normalization'))
        with patch.object(config, 'load_scan_set', return_value=deepcopy(cfg)) as load, \
                patch.object(plotting, 'plot_normalization_review', side_effect=review) as plot:
            output = run(IDS[2], ns)
        load.assert_called_once_with('example')
        plot.assert_called_once()
        self.assertIn('maximum deviation=', output)
        self.assertNotIn('_anisotropy_review', ns)
        self.assertIsNone(ns['angular_anisotropy_map_results'])
        for pol in records:
            for key in ('ring_normalized',):
                xr.testing.assert_identical(records[pol]['normalization'][key], expected[pol][key])

    def test_fresh_plot_energies_used_in_dark_and_flux_reruns(self):
        for cell_id in (IDS[1], IDS[3]):
            cfg, records, ns = fixture()
            cfg['processing']['plotting']['energies_ev'] = [280., 286.]
            def dark_result(scan_record, processing):
                self.assertEqual(processing['plotting']['energies_ev'], [280., 286.])
                return {'dark_frame_index': 0, 'darks_clean': scan_record['integration']['clean']}
            with patch.object(config, 'load_scan_set', side_effect=lambda _: deepcopy(cfg)) as load, \
                    patch.object(integration, 'integrate_dark_scan', side_effect=dark_result), \
                    patch.object(plotting, 'plot_dark_integration_review') as dark_plot, \
                    patch.object(plotting, 'plot_flux_correction_review') as flux_plot:
                output = run(cell_id, ns)
            load.assert_called_once_with('example')
            selected_plot = dark_plot if cell_id == IDS[1] else flux_plot
            self.assertEqual(selected_plot.call_args.kwargs['processing']['plotting']['energies_ev'], [280., 286.])
            if cell_id == IDS[3]:
                self.assertIn('review energies=[280. 286.]', output)

    def test_changed_integration_stops_dark_normalization_and_flux_before_work(self):
        for cell_id in IDS[1:]:
            cfg, records, ns = fixture()
            cfg['processing']['integration']['postmask_threshold'] = .9
            with ExitStack() as stack:
                stack.enter_context(patch.object(config, 'load_scan_set', return_value=cfg))
                calls = [stack.enter_context(patch.object(module, name)) for module, name in (
                    (integration, 'integrate_dark_scan'), (normalization, 'normalize_scan'),
                    (normalization, 'flux_correct_scan'), (plotting, 'plot_dark_integration_review'),
                    (plotting, 'plot_normalization_review'), (plotting, 'plot_flux_correction_review'))]
                with self.subTest(cell=cell_id), self.assertRaisesRegex(RuntimeError, 'integration settings changed'):
                    run(cell_id, ns)
                for call in calls:
                    call.assert_not_called()

    def test_real_flux_values_and_quiet_validated_energy_selection(self):
        cfg, records, ns = fixture()
        with patch.object(config, 'load_scan_set', return_value=deepcopy(cfg)), \
                patch.object(plotting, 'review_energy_indices', wraps=plotting.review_energy_indices) as select, \
                patch.object(plotting, 'plot_flux_correction_review') as review:
            output = run(IDS[3], ns)
        self.assertEqual(select.call_count, 2)
        self.assertTrue(all(call.kwargs['report_selection'] is False for call in select.call_args_list))
        self.assertNotIn('requested', output)
        self.assertIn('Au mesh current=', output)
        self.assertIn('Flux ratio (284.8/286 eV)=0.800000', output)
        review.assert_called_once()
        self.assertEqual(ns['_flux_settings'], workflow.stage_configuration(cfg, 'flux'))
        for record in records.values():
            xr.testing.assert_allclose(record['flux_correction']['flux_corrected'],
                                       record['integration']['clean'] / record['au_mesh_current'])

    def test_disabled_flux_and_invalid_energy_are_not_silently_changed(self):
        cfg, records, ns = fixture()
        cfg['processing']['flux_correction']['enabled'] = False
        with patch.object(config, 'load_scan_set', return_value=cfg), \
                patch.object(plotting, 'plot_flux_correction_review'), \
                patch.object(plotting, 'review_energy_indices') as select:
            output = run(IDS[3], ns)
        select.assert_not_called()
        self.assertEqual(output.count('flux correction disabled'), 2)
        self.assertTrue(all(record['flux_correction'] == {} for record in records.values()))
        cfg['processing']['flux_correction']['enabled'] = True
        cfg['processing']['plotting']['energies_ev'] = [500.]
        with patch.object(config, 'load_scan_set', return_value=cfg), \
                patch.object(plotting, 'plot_flux_correction_review') as review:
            with self.assertRaises(ValueError):
                run(IDS[3], ns)
        review.assert_not_called()


if __name__ == '__main__':
    unittest.main()
