from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from rsoxs_unified_workup import normalized_intensity_review as review
from test_ring_window import window_product


class NormalizedIntensityReviewTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_chi_profiles_exact_q_mean_preserve_sources_and_order(self):
        for pols in ((0,90),(45,135),(0,90,45,135)):
            product=window_product(pols)
            cfg,scans=product['configuration'],product['scans']
            snapshots={pol:record['normalization']['ring_normalized'].copy(deep=True) for pol,record in scans.items()}
            for record in scans.values():
                record['normalization']['ring_normalized']=record['normalization']['ring_normalized'].transpose('q','energy','chi')
            profiles=review.prepare_profiles(cfg,scans,[284.8,286.],q_value=.02,q_bins=3)
            self.assertEqual(len(profiles),len(pols)//2)
            for pair,entries in profiles.items():
                for entry in entries:
                    self.assertEqual(entry['status'],'plotted')
                    for pol,profile in entry['profiles'].items():
                        data=scans[pol]['normalization']['ring_normalized']
                        selected=data.sel(energy=entry['selected_energy_ev']).sel(q=entry['selected_q_values'])
                        expected=selected.where(np.isfinite(selected)).mean('q',skipna=False).sortby('chi')
                        xr.testing.assert_allclose(profile,expected)
                        self.assertEqual(profile.dims,('chi',))
                        xr.testing.assert_identical(data.transpose('energy','chi','q'),snapshots[pol])

    def test_fit_settings_defaults_and_missing_chi_points_not_filled(self):
        p=window_product((0,90)); cfg,scans=p['configuration'],p['scans']
        cfg['processing'].setdefault('angular_anisotropy_fit',{})
        cfg['processing']['angular_anisotropy_fit']['q_value']=.02
        cfg['processing']['angular_anisotropy_fit']['q_bins']=3
        source=scans[0]['normalization']['ring_normalized']
        source.values[1,0,1]=np.nan
        results=review.prepare_profiles(cfg,scans,[284.8])
        entry=next(iter(results.values()))[0]
        self.assertEqual(entry['q_bins'],3)
        self.assertTrue(np.isnan(entry['profiles'][0].isel(chi=0)))

    def test_caps_outside_grids_and_invalid_settings(self):
        p=window_product((0,90)); cfg,scans=p['configuration'],p['scans']
        for record in scans.values(): record['integration']['q_cap'].values[:]=.015
        entries=next(iter(review.prepare_profiles(cfg,scans,[284.8],q_value=.02,q_bins=3).values()))
        self.assertEqual(entries[0]['status'],'not_available')
        self.assertFalse(entries[0]['profiles'])
        for opts in ({'q_bins':2},{'q_bins':True},{'q_bins':99},{'q_value':True},{'q_value':float('nan')},{'q_value':1.}):
            with self.subTest(opts=opts),self.assertRaises(ValueError):
                review.prepare_profiles(cfg,scans,[284.8],**dict({'q_value':.02,'q_bins':1},**opts))
        with self.assertRaises(ValueError): review.prepare_profiles(cfg,scans,[999],q_value=.02)
        with self.assertRaises(ValueError): review.prepare_profiles(cfg,scans,[],q_value=.02)

    def test_stale_normalization_and_grid_mismatch_rejected(self):
        p=window_product((0,90)); cfg,scans=p['configuration'],p['scans']
        cfg['processing']['normalization']['chi_start_degrees']=270
        cfg['processing']['normalization']['chi_end_degrees']=450
        with self.assertRaisesRegex(ValueError,'stale'): review.prepare_profiles(cfg,scans,[284.8],q_value=.02)
        p=window_product((0,90)); scans=p['scans']
        scans[90]['normalization']['ring_normalized']=scans[90]['normalization']['ring_normalized'].assign_coords(q=scans[90]['normalization']['ring_normalized'].q+.001)
        with self.assertRaisesRegex(ValueError,'matching native q'): review.prepare_profiles(p['configuration'],scans,[284.8],q_value=.02)

    def test_figures_per_pair_energy_panels_shared_y_and_named(self):
        p=window_product((0,90,45,135)); captured=[]
        with patch('rsoxs_unified_workup.figures.show_named_figure',side_effect=lambda fig,name:captured.append((fig,name))):
            results=review.plot_normalized_intensity_chi(p['configuration'],p['scans'],[284.8,286.],q_value=.02,q_bins=1,
                                                       ncols=2,intensity_limits=(0,3))
        self.assertEqual(len(captured),2)
        for fig,name in captured:
            self.assertEqual(len(fig.axes),2)
            self.assertIn('ring-normalized-intensity-vs-chi',name)
            for ax in fig.axes:
                self.assertEqual(ax.get_ylim(),(0,3))
                self.assertEqual(len(ax.lines),3)
                self.assertEqual([l.get_label() for l in ax.lines[:2]],
                                 ['pol=0°','pol=90°'] if '0_90' in name else ['pol=45°','pol=135°'])

    def test_notebook_position_and_defaults(self):
        path=Path(__file__).resolve().parents[1]/'notebooks/workup.ipynb'
        nb=json.loads(path.read_text()); ids=[c['id'] for c in nb['cells']]
        i=ids.index('91caf388')
        self.assertEqual(ids[i+1:i+3],['normalized-intensity-chi-notes','normalized-intensity-chi-review'])
        source=''.join(nb['cells'][i+2]['source'])
        self.assertIn('Q_VALUE = None',source); self.assertIn('Q_BINS = None',source)
        self.assertIn('get_review_energies',source)
        self.assertIn('"normalization")',source)


if __name__=='__main__': unittest.main()
