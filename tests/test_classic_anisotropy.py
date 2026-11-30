"""Classic estimator science, recorded selections, plots and exports."""
from copy import deepcopy
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from rsoxs_unified_workup import classic_anisotropy as classic, delongchamp, normalization, outputs
from test_delongchamp import analytic_fixture
from test_delongchamp_overlays import detector_fixture
from test_ring_window import window_product, export_product


def normalized_fixture(pols=(0,90), start=90., end=270.):
    cfg, scans, expected = analytic_fixture(pols)
    cfg['processing']['normalization'] = dict(chi_start_degrees=start, chi_end_degrees=end)
    for record in scans.values():
        record['integration']['clean_uncapped_q'] = record['integration']['clean'].copy()
        record['normalization'] = normalization.normalize_scan(record,cfg['processing'])
    return cfg, scans, expected


class ClassicTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_manual_chi_only_and_dimension_order_and_invalid_denominators(self):
        values = np.arange(24,dtype=float).reshape(2,4,3)+1
        coords={'E':[284.,286.], 'chi':[0,90,180,270], 'q':[.01,.02,.03]}
        p=xr.DataArray(values,dims=('E','chi','q'),coords=coords)
        s=p*2
        selector=xr.DataArray([False,True,True,False],dims='chi',coords={'chi':p.chi})
        original=p.copy(deep=True)
        result=classic.sector_difference(p.transpose('q','E','chi'),s.transpose('chi','q','E'),selector)
        self.assertEqual(result.anisotropy.dims,('E','q'))
        xr.testing.assert_allclose(result.parallel_intensity,p.isel(chi=[1,2]).mean('chi'))
        np.testing.assert_allclose(result.anisotropy,-1/3)
        xr.testing.assert_identical(p,original)
        self.assertTrue(classic.sector_difference(p,-p,selector).anisotropy.isnull().all())
        self.assertTrue(classic.sector_difference(p,s*float('nan'),selector).anisotropy.isnull().all())
        with self.assertRaises(ValueError):
            classic.sector_difference(p,s.assign_coords(q=[.1,.2,.3]),selector)

    def test_roles_formula_shared_support_and_no_mutation(self):
        for pols in ((0,90),(45,135),(0,90,45,135)):
            cfg,scans,expected=normalized_fixture(pols)
            originals={pol:record['integration']['clean'].copy(deep=True) for pol,record in scans.items()}
            selected=delongchamp.calculate_delongchamp_anisotropy(cfg,scans,chi_halfwidth=25)
            result=classic.calculate_classic_anisotropy(cfg,scans,selected)
            for pair,sectors in result.items():
                for sector,axis in (('3a','v'),('3b','h')):
                    r=sectors[sector]
                    p=scans[r.attrs['parallel_polarization']]['normalization']['ring_normalized']
                    s=scans[r.attrs['perpendicular_polarization']]['normalization']['ring_normalized']
                    mask=r.wedge_chi
                    pp=p.where(r.common_support).isel(chi=np.flatnonzero(mask)).mean('chi')
                    ss=s.where(r.common_support).isel(chi=np.flatnonzero(mask)).mean('chi')
                    xr.testing.assert_allclose(r.anisotropy,(pp-ss)/(pp+ss))
                    xr.testing.assert_identical(r.wedge_chi,selected[pair][f'{axis}_wedge_chi'].rename('wedge_chi'))
                    self.assertEqual(r.attrs['parallel_polarization'],(selected[pair].attrs['orthogonal_polarization_deg'] if axis=='v' else selected[pair].attrs['reference_polarization_deg']))
                    self.assertEqual(r.anisotropy.dims,('energy','q'))
                    self.assertEqual(r.attrs['aggregation_method'],classic.METHOD)
            for pol in scans:
                xr.testing.assert_identical(scans[pol]['integration']['clean'],originals[pol])

    def test_masked_support_caps_excluded_wedges(self):
        cfg,scans,_=normalized_fixture()
        source=scans[0]['integration']['clean']
        affected=np.flatnonzero((source.chi.values>=100.5)&(source.chi.values<=109.5))
        source.values[:,affected,1]=np.nan
        for record in scans.values():
            record['integration']['q_cap'].values[1]=.025
            record['normalization']=normalization.normalize_scan(record,cfg['processing'])
        selected=delongchamp.calculate_delongchamp_anisotropy(cfg,scans,chi_halfwidth=20)
        result=classic.calculate_classic_anisotropy(cfg,scans,selected)
        for pair,sectors in result.items():
            for r in sectors.values():
                self.assertFalse(r.common_support.where(~r.wedge_chi,False).any())
                self.assertTrue(r.anisotropy.isel(energy=1).where(r.q>.025).isnull().all())
                self.assertFalse(r.common_support.sel(chi=slice(100.5,109.5),q=.02).any())

    def test_normalization_window_changes_estimator_and_stale_rejected(self):
        cfg,scans,_=normalized_fixture()
        selection=delongchamp.calculate_delongchamp_anisotropy(cfg,scans)
        result=classic.calculate_classic_anisotropy(cfg,scans,selection)
        for record in scans.values():
            record['normalization']['ring_normalized'].values[0,0,0]+=1
        with self.assertRaises(AssertionError):
            classic.calculate_classic_anisotropy(cfg,scans,selection)
        cfg,scans,_=normalized_fixture()
        cfg['processing']['normalization']['chi_end_degrees']=450
        cfg['processing']['normalization']['chi_start_degrees']=270
        with self.assertRaisesRegex(ValueError,'stale'):
            classic.calculate_classic_anisotropy(cfg,scans,selection)

    def test_exports_reject_changed_data_and_roundtrip(self):
        product=window_product((0,90,45,135))
        selected=delongchamp.calculate_delongchamp_anisotropy(product['configuration'],product['scans'])
        result=classic.calculate_classic_anisotropy(product['configuration'],product['scans'],selected)
        original=export_product(product)
        datasets=export_product(dict(product,delongchamp_results=selected,classic_results=result))
        for group,data in original.items():
            xr.testing.assert_identical(data,datasets[group])
        for pair,sectors in result.items():
            for sector in sectors:
                key=f'pairs/{pair}/classic_sector_anisotropy_{sector}'
                self.assertIn(key,datasets)
                with tempfile.TemporaryDirectory() as directory:
                    outputs._prepare_zarr_dataset(datasets[key]).to_zarr(directory,mode='w',consolidated=True,zarr_format=2)
                    with xr.open_zarr(directory,consolidated=True,chunks=None) as saved:
                        xr.testing.assert_allclose(saved.anisotropy,result[pair][sector].anisotropy)
        next(iter(result.values()))['3a']['anisotropy'].values[0,0]+=1
        with self.assertRaises(AssertionError):
            export_product(dict(product,delongchamp_results=selected,classic_results=result))

    def test_real_overlays_and_review_layout(self):
        for pols in ((0,90),(45,135)):
            product=detector_fixture(pols,'within_run')
            cfg,scans=product['configuration'],product['scans']
            cfg['processing']['normalization']=dict(chi_start_degrees=90.,chi_end_degrees=270.)
            for record in scans.values():
                record['integration']['clean_uncapped_q']=record['integration']['clean']
                record['normalization']=normalization.normalize_scan(record,cfg['processing'])
            selected=delongchamp.calculate_delongchamp_anisotropy(cfg,scans,chi_halfwidth=20.,overlay_energy_ev=284.8)
            results=classic.calculate_classic_anisotropy(cfg,scans,selected)
            captured=[]
            with patch('rsoxs_unified_workup.figures.show_named_figure',side_effect=lambda fig,name:captured.append((fig,name))):
                classic.plot_classic_review(results,scans,energy_markers_ev=[284.8],energy_range_ev=(282,292))
            self.assertEqual(len(captured),2)
            pair=next(iter(results))
            for (fig,name),sector in zip(captured,('3a','3b')):
                r=results[pair][sector]
                self.assertEqual(fig.axes[2].get_ylim(),(282,292))
                self.assertEqual(list(fig.axes[2].get_subplotspec().colspan),[1])
                self.assertEqual(list(fig.axes[3].get_subplotspec().colspan),[2])
                self.assertIn(sector,name)
                for ax,pol in zip(fig.axes[:2],r.detector_selection.polarization.values):
                    np.testing.assert_array_equal(ax.images[1].get_array()[...,3]>0,r.detector_selection.sel(polarization=pol))
                    role='Parallel' if pol==r.attrs['parallel_polarization'] else 'Perpendicular'
                    self.assertEqual(ax.get_legend().texts[0].get_text(),role)

    def test_consistency_trace_y_limits_shared_only_within_each_figure(self):
        for count in (2, 3):
            methods = []
            for index in range(count):
                values = xr.DataArray(
                    np.array([[1., 2., 3.], [2., 3., 4.]]) * (index + 1) * .1,
                    dims=('energy', 'q'),
                    coords={'energy': [284.8, 286.], 'q': [.01, .02, .03]},
                )
                methods.append((str(index), {'pair': values}))
            figures = []
            with patch('rsoxs_unified_workup.figures.show_named_figure',
                       side_effect=lambda fig, name: figures.append(fig)):
                classic.plot_consistency(methods, energy_markers_ev=[284.8, 286.],
                                         energy_range_ev=(282, 292))
            figure = figures[0]
            figure.canvas.draw()
            traces = figure.axes[count:2*count]
            for axis in traces:
                self.assertEqual(axis.get_ylim(), traces[0].get_ylim())
                self.assertTrue(axis.get_shared_y_axes().joined(axis, traces[0]))
                self.assertFalse(axis.get_shared_y_axes().joined(axis, figure.axes[0]))
            self.assertGreater(traces[0].get_ylim()[1], count * .4)

    def test_notebook_order_exports_and_method_names(self):
        book=json.loads((Path(__file__).resolve().parents[1]/'notebooks/workup.ipynb').read_text())
        ids=[c['id'] for c in book['cells']]
        self.assertLess(ids.index('method-1-consistency-review'),ids.index('delongchamp-method-review'))
        self.assertLess(ids.index('delongchamp-method-review'),ids.index('classic-method-review'))
        self.assertLess(ids.index('classic-method-review'),ids.index('classic-sector-consistency-review'))
        self.assertLess(ids.index('classic-sector-consistency-review'),ids.index('4741c599'))
        self.assertLess(ids.index('4741c599'),ids.index('aa9e0194'))
        for c in book['cells']:
            s=''.join(c['source'])
            if 'outputs.build_pair_workup_datasets(' in s or 'outputs.save_workup_results(' in s:
                self.assertIn('classic_results=globals().get("classic_results")',s)
        text='\n'.join(''.join(c['source']) for c in book['cells'] if c['cell_type']=='markdown')
        self.assertIn('Method 1a:',text); self.assertIn('Method 1b:',text); self.assertIn('Method 1c:',text)
        self.assertIn('Method 2: DeLongchamp',text)


if __name__=='__main__':
    unittest.main()
