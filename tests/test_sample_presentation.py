"""Presentation-only metadata and outline changes preserve scientific inputs."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import numpy as np
import pandas as pd
import xarray as xr

from rsoxs_unified_workup import catalog, config, loading, outputs, plotting, workflow
from test_multi_polarization import configuration, source_array, FakeLoader
from test_anisotropy_summary_notebook import NS as summary
from test_ksr_reports import builder

ROOT = Path(__file__).resolve().parents[1]


class SamplePresentationTests(unittest.TestCase):
    def test_composite_and_polymer_only_labels_describe_only_known_properties(self):
        sample = dict(diameter_nm=50, polymer='PS', mw_g_mol=259000, wash_state='unwashed')
        self.assertEqual(loading.build_base_description(sample), 'NPs (D=50 nm), PS (Mw=259 kDa), unwashed')
        self.assertEqual(loading.build_base_description(dict(sample, diameter_nm=None)), 'PS (Mw=259 kDa), unwashed')
        for text in (loading.build_base_description(sample), catalog.sample_details(sample)):
            self.assertNotIn('SiNP', text)
            self.assertNotIn('Nanocomposite', text)
        self.assertNotIn('NP=', summary['_summary_sample_label'](dict(sample, sample_id='polymer', diameter_nm=None)))

    def test_bare_is_explicit_and_metadata_is_not_modified(self):
        sample = dict(sample_id='control', diameter_nm=20, polymer=' NONE ', notes='bare_baked',
                      mw_g_mol=np.nan, wash_state=pd.NA, np_vendor='Any vendor')
        before = deepcopy(sample)
        self.assertTrue(catalog.sample_is_bare(sample))
        self.assertEqual(loading.build_base_description(sample), 'Bare NPs (D=20 nm), baked')
        label = summary['_summary_sample_label'](sample)
        self.assertIn('Bare NPs', label)
        self.assertIn('NP=20 nm', label)
        self.assertIn('baked', label)
        self.assertNotIn('Mw=', label)
        for key in sample:
            if isinstance(sample[key], float) and np.isnan(sample[key]):
                self.assertTrue(np.isnan(before[key]))
            elif sample[key] is pd.NA:
                self.assertIs(before[key], pd.NA)
            else:
                self.assertEqual(sample[key], before[key])
        for unknown in (None, np.nan, pd.NA, '', 'N/A', 'NaN', '<NA>'):
            row = dict(sample, polymer=unknown)
            self.assertFalse(catalog.sample_is_bare(row))
            text = loading.build_base_description(row)
            self.assertNotIn('Bare', text)
            self.assertNotIn('baked', text)
            self.assertNotIn('nan', text.casefold())
        self.assertFalse(catalog.sample_is_bare(dict(polymer='none', diameter_nm=None)))

    def test_missing_text_numbers_and_fallback_names(self):
        for value in (None, pd.NA, np.nan, '', ' N/A ', 'none', 'NaN', '<NA>'):
            self.assertEqual(catalog.sample_text(value), '')
        for value in (None, pd.NA, True, False, np.bool_(True), np.inf, -10, 0, 'NaN'):
            self.assertIsNone(catalog.sample_number(value))
        self.assertEqual(catalog.sample_display_name({'sample_name': np.nan, 'sample_id': 'control'}), 'control')
        self.assertEqual(loading.build_base_description({'sample_name': 'Blank'}), 'Blank')
        self.assertEqual(loading.build_base_description({}), 'Sample')
        self.assertEqual(catalog.sample_description({'base_description': 'Historical description'}), 'Historical description')
        self.assertEqual(catalog.sample_preparation_label({'polymer': 'PS', 'diameter_nm': 50, 'notes': 'bare_baked'}), '')

    def test_existing_six_bare_controls_and_ds_unknown_descriptors(self):
        samples = pd.read_csv(ROOT / 'config/samples.csv').set_index('sample_id')
        for sample_id in ('ksr209', 'ksr210', 'ksr211', 'ksr212', 'ksr213', 'ksr214'):
            sample = dict(samples.loc[sample_id], sample_id=sample_id)
            label = loading.build_base_description(sample)
            self.assertIn('Bare NPs', label)
            self.assertNotIn('Mw=', label)
            self.assertNotIn('SiNP', label)
            self.assertIn('unbaked' if sample_id in ('ksr209', 'ksr210', 'ksr211') else 'baked', label)
        ds = dict(samples.loc['DS_EB1A'], sample_id='DS_EB1A')
        self.assertEqual(loading.build_base_description(ds), 'Nanocomposite with PS/PMMA blend and SiNPs')
        self.assertFalse(catalog.sample_is_bare(ds))

    def test_ds_blends_record_only_known_descriptors_and_keep_unknown_quantities(self):
        samples = pd.read_csv(ROOT / 'config/samples.csv').set_index('sample_id')
        for name in ('DS_EB1A', 'DS_EB1B', 'DS_EB2A', 'DS_EB2B', 'DS_EB2C'):
            sample = dict(samples.loc[name], sample_id=name)
            label = loading.build_base_description(sample)
            self.assertIn('Nanocomposite with PS/PMMA blend', label)
            self.assertIn('SiNPs', label)
            self.assertEqual('chlorotrimethylsilane-passivated' in label, name.startswith('DS_EB2'))
            self.assertNotIn('Mw=', label)
            self.assertNotIn('diameter=', label)
            self.assertEqual(sample['polymer'], 'PS/PMMA blend')
            for key in ('diameter_nm', 'mw_g_mol', 'mn_g_mol', 'pdi'):
                self.assertTrue(pd.isna(sample[key]))
        sample = dict(sample_id='blend', specimen_description='PS/PMMA blend on SiNPs',
                      polymer='PS/PMMA blend', diameter_nm=50)
        self.assertEqual(catalog.sample_details(sample), 'PS/PMMA blend on SiNPs, NP diameter=50 nm')
        for unknown in (None, np.nan, 'N/A', ''):
            sample = dict(polymer='PS', mw_g_mol=259000, specimen_description=unknown)
            self.assertEqual(catalog.sample_details(sample), 'PS (Mw=259 kDa)')

    def test_loading_preserves_arrays_and_manifest_keeps_full_sample_metadata(self):
        cfg = configuration()
        cfg['sample'] = dict(sample_id='control', sample_name='Bare control', diameter_nm=80,
                             polymer='none', notes='bare_unbaked', mw_g_mol=np.nan, mn_g_mol=np.nan,
                             pdi=np.nan, wash_state='N/A', np_vendor='Example vendor')
        numerical = workflow.numerical_configuration(cfg)
        image = source_array()
        saved = image.copy(deep=True)
        scans = loading.load_scans(FakeLoader({42: image}), cfg)
        xr.testing.assert_identical(image, saved)
        for scan in scans.values():
            self.assertIn('Bare NPs (D=80 nm), unbaked', scan['description'])
            self.assertEqual(scan['notes'], 'bare_unbaked')
        manifest = outputs.build_manifest(cfg, {})
        sample = manifest['configuration']['sample']
        self.assertEqual(sample['polymer'], 'none')
        self.assertEqual(sample['notes'], 'bare_unbaked')
        self.assertEqual(sample['np_vendor'], 'Example vendor')
        self.assertIsNone(sample['mw_g_mol'])
        self.assertIsNone(sample['mn_g_mol'])
        self.assertIsNone(sample['pdi'])
        self.assertEqual(workflow.numerical_configuration(cfg), numerical)

    def test_static_outline_cyan_actual_vertices_and_fresh_title(self):
        data = xr.DataArray(np.arange(12).reshape(2, 2, 3) + 10, dims=('system', 'pix_y', 'pix_x'),
                            coords={'energy': ('system', [284.8, 286.])})
        mask = xr.DataArray(np.array([[False, True, False], [False, False, False]]), dims=('pix_y', 'pix_x'))
        record = dict(sample_name='Control', sample_id='control', scan_id=42, polarization_deg=0,
                      diameter_nm=50, polymer='none', notes='bare_baked', data=data,
                      base_description='Nanocomposite with D=50nm SiNPs')
        vertices = np.array([[0., 0.], [1., 0.], [1., 1.]])
        before_data, before_mask, before_vertices = data.copy(deep=True), mask.copy(deep=True), vertices.copy()
        figures = []
        with patch.object(plotting, 'show_named_figure', side_effect=lambda fig, name: figures.append((fig, name))):
            plotting.plot_static_mask_overlays({0: record}, {0: mask}, vertices)
        fig, name = figures[0]
        self.assertEqual(name, 'static-detector-mask-review')
        line = fig.axes[0].lines[0]
        self.assertEqual(to_rgba(line.get_color()), to_rgba('cyan'))
        np.testing.assert_array_equal(line.get_xdata(), [0, 1, 1, 0])
        np.testing.assert_array_equal(line.get_ydata(), [0, 0, 1, 0])
        self.assertIn('Bare NPs', fig._suptitle.get_text())
        self.assertNotIn('Nanocomposite', fig._suptitle.get_text())
        xr.testing.assert_identical(data, before_data)
        xr.testing.assert_identical(mask, before_mask)
        np.testing.assert_array_equal(vertices, before_vertices)
        plt.close(fig)

    def test_all_plot_titles_use_fresh_metadata_not_cached_nanocomposite_strings(self):
        source = (ROOT / 'src/rsoxs_unified_workup/plotting.py').read_text()
        ast.parse(source)
        self.assertNotIn("['base_description']", source)
        self.assertNotIn("['description']", source)
        self.assertNotIn("['sample_name']", source)

    def test_portable_catalog_formats_old_saved_metadata_without_changing_exports(self):
        from test_portable_results_browser import PortableReaderTests, fingerprints, blocked_imports
        fixture = PortableReaderTests('test_standalone_catalog_module_has_no_processing_dependency')
        fixture.setUp()
        try:
            directory, _ = fixture.save_export('control')
            path = directory / 'manifest.json'
            manifest = json.loads(path.read_text())
            manifest['configuration']['sample'].update(polymer='none', diameter_nm=20, mw_g_mol=None,
                                                       notes='bare_unbaked', wash_state='N/A')
            path.write_text(json.dumps(manifest))
            before = fingerprints(fixture.results)
            with blocked_imports():
                fixture.browse()
            row = fixture.namespace['catalog'].iloc[0]
            self.assertIn('Bare NPs (D=20 nm), unbaked', row['sample_description'])
            self.assertNotIn('N/A', row['sample_description'])
            self.assertEqual(row['sample_notes'], 'bare_unbaked')
            self.assertEqual(row['polymer'], 'none')
            self.assertEqual(fingerprints(fixture.results), before)
            self.assertEqual(summary['sample_details'](manifest['configuration']['sample']), catalog.sample_details(manifest['configuration']['sample']))
        finally:
            fixture.doCleanups()

    def test_report_metadata_and_javascript_bare_labels_are_not_id_specific(self):
        for sample_id in ('ksr209', 'ksr213', 'another_control'):
            meta = builder.metadata(dict(sample_id=sample_id, polymer='none', diameter_nm=50,
                                         sample_notes='bare_baked', mw_g_mol=np.nan))
            self.assertTrue(meta['bareNP'])
            self.assertIsNone(meta['mw'])
            self.assertEqual(meta['sampleNotes'], 'bare_baked')
        self.assertFalse(builder.metadata(dict(sample_id='ksr213', polymer='PS', diameter_nm=50))['bareNP'])
        nodes = list(Path('/homes/ksr2/.vscode-server/cli/servers').glob('*/server/node'))
        if not nodes:
            self.skipTest('Node unavailable')
        template = (ROOT / 'scripts/ksr_reports/stories.html').read_text()
        lines = [line for line in template.splitlines() if line.startswith(('const isBare=', 'const bareLabel=', 'const mw=', 'function sampleLabel('))]
        script = "const assert=require('assert');const activeStory=()=> 'Chemistry';\n" + '\n'.join(lines)
        script += "\nconst bare={id:'ksr999',polymer:'none',diameter:20,mw:null,sampleNotes:'bare_unbaked'};assert(isBare(bare));assert(!isBare({id:'ksr213',polymer:'PS',diameter:50}));assert(!isBare({id:'unknown',polymer:'',diameter:50}));assert(!isBare({polymer:'none',diameter:null}));assert(sampleLabel(bare).includes('Bare NPs, unbaked'));assert(!sampleLabel(bare).includes('Mw'));"
        result = subprocess.run([str(nodes[0]), '-e', script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
