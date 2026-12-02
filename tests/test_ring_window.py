"""Scientific and schema regressions for one configurable normalization window."""
from copy import deepcopy
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import xarray as xr
from rsoxs_unified_workup import normalization, intensity, anisotropy, angular_fit, outputs, plotting, delongchamp
from rsoxs_unified_workup.ring_window import validate_window, select_window, active
from test_multi_polarization import product_fixture

def settings(start=90., end=270.):
    return {'normalization': {'chi_start_degrees': start, 'chi_end_degrees': end}}

def window_product(pols=(0,90), start=90., end=270., layout='within_run'):
    product = product_fixture(pols, layout)
    cfg, scans = product['configuration'], product['scans']
    cfg['processing']['normalization'] = settings(start,end)['normalization']
    cfg['processing']['plotting'] = {'energies_ev':[284.8,286.]}
    for record in scans.values():
        record['normalization'] = normalization.normalize_scan(record,cfg['processing'])
        record['intensity'] = intensity.calculate_ring_mean_intensities(record,cfg['processing'])
    product['sector_anisotropy_results'] = anisotropy.calculate_sector_anisotropies(cfg,scans)
    product['pointwise_anisotropy_results'] = anisotropy.build_pointwise_anisotropy_maps(cfg,scans)
    product['chi_averaged_pointwise_results'] = anisotropy.average_pointwise_anisotropy(product['pointwise_anisotropy_results'])
    product['sector_averaged_anisotropy_results'] = anisotropy.average_sector_anisotropy(product['sector_anisotropy_results'])
    product['global_intensity_ratio_results'] = anisotropy.calculate_global_intensity_ratio(product['pointwise_anisotropy_results'])
    return product

def export_product(p):
    # Existing fixtures use fake fitted-center approvals; mock only that guard.
    with patch.object(outputs,'get_approved_beam_center', side_effect=lambda record, processing:
                      {'x':record['integration']['beam_center_x'],'y':record['integration']['beam_center_y']}):
        return outputs.build_pair_workup_datasets(**p)

class RingWindowTests(unittest.TestCase):
    def test_bounds_and_wrapping_half_open_selection(self):
        data = xr.DataArray(np.arange(360),dims='chi',coords={'chi':np.arange(360)})
        for start,end in ((90,270),(-90,90),(270,450),(0,360),(90,450)):
            self.assertEqual(validate_window(settings(start,end)), (start,end))
            selected = select_window(data,settings(start,end))
            expected = data if end-start==360 else data.isel(chi=np.flatnonzero(((data.chi.values-start)%360)<180))
            xr.testing.assert_identical(selected,expected)
            self.assertEqual(selected.size,end-start)
        for start,end in ((0,0),(0,90),(0,540),(270,90),(0,179.9),(True,181),(0,np.nan),(0,np.inf),(0,'360'),(1j,180)):
            with self.subTest(start=start,end=end), self.assertRaises(ValueError):
                validate_window(settings(start,end))
        for processing in ({},{'normalization':{}},{'normalization':{'chi_start_degrees':90}}):
            with self.assertRaisesRegex(ValueError,'requires'):
                validate_window(processing)

    def test_normalization_manual_mean_outside_data_preserved_zero_missing(self):
        values = np.arange(2*360*3,dtype=float).reshape(2,360,3)+1
        values[0,90:270,1]=0
        values[1,90:270,2]=np.nan
        data=xr.DataArray(values,dims=('energy','chi','q'),coords={'energy':[280,286],'chi':np.arange(360),'q':[.01,.02,.03]})
        record={'integration':{'clean':data,'clean_uncapped_q':data.copy()}}
        for start,end in ((90,270),(270,450),(0,360)):
            result=normalization.normalize_scan(record,settings(start,end))
            expected=select_window(data,settings(start,end)).mean('chi',skipna=True)
            np.testing.assert_allclose(result['ring_mean'],expected,equal_nan=True)
            np.testing.assert_allclose(result['ring_normalized'],data/expected.where(expected!=0),equal_nan=True)
            self.assertEqual(result['ring_normalized'].sizes['chi'],360)
            self.assertNotIn('half_ring_normalized',result)
            self.assertNotIn('full_ring_normalized',result)

    def test_legacy_90_270_numerical_equivalence_flat_schema_and_no_mutation(self):
        original=product_fixture((0,90,45,135))
        before=deepcopy(original)
        new=window_product((0,90,45,135))
        for name in ('pointwise_anisotropy_results','chi_averaged_pointwise_results','sector_averaged_anisotropy_results','global_intensity_ratio_results'):
            self.assertEqual(set(new[name]),set(original[name]['half_ring']))
            for pair,result in new[name].items():
                np.testing.assert_allclose(result['anisotropy'],original[name]['half_ring'][pair]['anisotropy'],equal_nan=True)
                self.assertEqual(result['anisotropy'].attrs['chi_start_degrees'],90.)
        for pol,record in new['scans'].items():
            expected=select_window(record['flux_correction']['flux_corrected'],new['configuration']['processing'])
            cap=record['integration']['q_cap']
            expected=expected.where(np.isfinite(expected)&(expected.q<=cap))
            np.testing.assert_allclose(record['intensity']['ring_mean'],expected.mean('chi',skipna=True),equal_nan=True)
            np.testing.assert_array_equal(record['intensity']['ring_valid_chi_count'],expected.count('chi'))
            xr.testing.assert_identical(original['scans'][pol]['integration']['clean'],before['scans'][pol]['integration']['clean'])
        self.assertFalse(active())

    def test_flat_exports_real_zarr_and_stale_window_rejection(self):
        for pols,layout in (((0,90),'within_run'),((0,90,45,135),'separate_runs')):
            p=window_product(pols,layout=layout)
            datasets=export_product(p)
            self.assertTrue(datasets)
            manifest=outputs.build_manifest(p['configuration'],datasets)
            self.assertEqual(manifest['schema_version'],10)
            for name,dataset in datasets.items():
                self.assertNotIn('normalization_mode',dataset.dims)
                if name.endswith('/scan_products'):
                    self.assertIn('ring_normalized',dataset)
                    self.assertNotIn('half_ring_normalized',dataset)
                if name.endswith('/chi_averaged_pointwise_anisotropy'):
                    self.assertEqual(dataset.attrs['chi_start_degrees'],90.)
                    with tempfile.TemporaryDirectory() as directory:
                        outputs._prepare_zarr_dataset(dataset).to_zarr(directory,mode='w',consolidated=True)
                        with xr.open_zarr(directory,consolidated=True,chunks=None) as saved:
                            np.testing.assert_allclose(saved.anisotropy,dataset.anisotropy,equal_nan=True)
                            self.assertNotIn('normalization_mode',saved.dims)
            p['configuration']['processing']['normalization']['chi_start_degrees']=270.
            p['configuration']['processing']['normalization']['chi_end_degrees']=450.
            with self.assertRaisesRegex(ValueError,'stale'):
                export_product(p)

    def test_half_full_width_fit_and_energy_summaries_are_flat(self):
        for start,end in ((90,270),(270,450),(0,360)):
            p=window_product(start=start,end=end)
            cfg=p['configuration']
            cfg['processing']['angular_anisotropy_fit']={'q_bins':1,'q_value':.02,'period_degrees':90,'harmonics':1}
            cross=delongchamp.calculate_delongchamp_anisotropy(cfg,p['scans'])
            summary=anisotropy.summarize_energy_diagnostics(p['pointwise_anisotropy_results'],cross,(.01,.03))
            self.assertEqual(set(summary['pointwise']),set(cross))
            fit=angular_fit.fit_scan_set_angular_maps(cfg,p['scans'],p['pointwise_anisotropy_results'],progress=False)
            self.assertEqual(set(fit),set(cross))
            p['angular_anisotropy_map_results']=fit
            exported=export_product(p)
            self.assertTrue(any(name.endswith('/angular_anisotropy_fit') for name in exported))
            self.assertTrue(all('normalization_mode' not in ds.dims for ds in exported.values()))
            self.assertFalse(active())

    def test_stale_normalization_cannot_be_relabelled_as_new_window(self):
        p=window_product()
        p['configuration']['processing']['normalization']=settings(270,450)['normalization']
        for function in (anisotropy.calculate_sector_anisotropies,anisotropy.build_pointwise_anisotropy_maps):
            with self.assertRaisesRegex(ValueError,'Stale'):
                function(p['configuration'],p['scans'])
        self.assertFalse(active())

    def test_delongchamp_values_unchanged_by_normalization_window(self):
        p=window_product()
        first=delongchamp.calculate_delongchamp_anisotropy(p['configuration'],p['scans'])
        p['configuration']['processing']['normalization']=settings(0,360)['normalization']
        second=delongchamp.calculate_delongchamp_anisotropy(p['configuration'],p['scans'])
        for pair in first:
            np.testing.assert_allclose(first[pair].anisotropy,second[pair].anisotropy,equal_nan=True)

    def test_early_notebook_validation_runs_before_data_loading(self):
        from rsoxs_unified_workup import config
        root=Path(__file__).resolve().parents[1]
        book=json.loads((root/'notebooks/workup.ipynb').read_text())
        source=next(''.join(c['source']) for c in book['cells'] if c['cell_type']=='code')
        with patch.object(config,'load_scan_set',return_value={'processing':settings(0,90)}), self.assertRaisesRegex(ValueError,'180 or 360'):
            exec(source,{})

    def test_tomls_first_cell_and_catalog_only_browser(self):
        root=Path(__file__).resolve().parents[1]
        import tomllib
        for path in (root/'config/processing').glob('*.toml'):
            cfg=tomllib.loads(path.read_text())
            self.assertEqual(validate_window(cfg),(90.,270.))
            self.assertNotIn('half_ring_center_degrees',cfg['normalization'])
        book=json.loads((root/'notebooks/workup.ipynb').read_text())
        first=next(''.join(c['source']) for c in book['cells'] if c['cell_type']=='code')
        self.assertIn('validate_window(configuration["processing"])',first)
        code='\n'.join(''.join(c['source']) for c in book['cells'] if c['cell_type']=='code')
        self.assertNotIn('NORMALIZATION_MODE',code)
        self.assertNotIn('half_ring',code)
        self.assertNotIn('full_ring',code)
        browser=json.loads((root/'notebooks/browse_results.ipynb').read_text())
        browser_code='\n'.join(''.join(c['source']) for c in browser['cells'] if c['cell_type']=='code')
        self.assertNotIn('def plot_saved_anisotropy',browser_code)
        self.assertIn('OPEN_DATASET = False',browser_code)
