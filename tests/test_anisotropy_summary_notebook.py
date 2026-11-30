"""Portable summary estimators, catalog provenance, native support and plotting."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/summarize_anisotropy.ipynb"


def namespace():
    notebook = json.loads(NOTEBOOK.read_text())
    ns = {}
    for identifier in ("summary-portable-reader", "summary-catalog-functions", "summary-analysis-functions", "summary-detector-functions"):
        cell = next(c for c in notebook["cells"] if c.get("id") == identifier)
        exec(compile("".join(cell["source"]), str(NOTEBOOK), "exec"), ns)
    return ns


NS = namespace()


def fixture(pair=(0, 90), varied=False):
    chi = np.arange(-179.5, 180, 1.)
    coords = {"polarization": list(pair), "energy": [284.8, 286.], "chi": chi, "q": [.01, .02, .03]}
    theta = np.deg2rad(chi - pair[0])
    amplitude = np.array([[.12, .15, .18], [.06, .09, .12]])[:, None, :]
    first = 1 + amplitude * np.cos(2*theta)[None, :, None]
    second = 1 - amplitude * np.cos(2*theta)[None, :, None]
    if varied:
        first = 1 + .4*np.cos(2*theta)[None, :, None] + np.zeros_like(first)
        second = 2 + .3*np.sin(theta)[None, :, None] + .1*np.cos(2*theta)[None, :, None] + np.zeros_like(second)
    clean = xr.DataArray(np.stack([first, second]), dims=("polarization", "energy", "chi", "q"), coords=coords,
                         attrs={"description": "unchanged input"})
    caps = xr.DataArray([[.03, .03], [.025, .015]], dims=("polarization", "energy"),
                        coords={"polarization": list(pair), "energy": clean.energy})
    return clean, caps, {"chi_start_degrees": 90., "chi_end_degrees": 270.}


def write_export(root, scan_set_id="ksr100_2026apr_repeats_01", saved="2026-11-30T01:00:00+00:00", *, skip=False):
    export = Path(root) / saved.replace(":", "") / scan_set_id
    export.mkdir(parents=True)
    clean, cap, norm = fixture()
    pair = scan_set_id + "_pair_0_90"
    group = f"pairs/{pair}/scan_products"
    attrs = {"beam_center_selection_methods": {"0": "configured_no_fit", "90": "configured_no_fit"}} if skip else {}
    ds = xr.Dataset({"clean": clean, "q_cap": cap}, attrs=attrs)
    ds.to_zarr(export / "workup.zarr", group=group, mode="w", consolidated=True, zarr_format=2)
    sample_id = "DS_EB1A" if scan_set_id.startswith("DS") else scan_set_id.split("_")[0]
    config = {"sample": {"sample_id": sample_id, "sample_name": sample_id, "mw_g_mol": 135500,
                          "wash_state": "unwashed", "diameter_nm": 50},
              "scan_set": {"scan_set_id": scan_set_id, "sample_id": sample_id, "scan_type": "repeats", "energy_region": "C"},
              "processing": {"normalization": norm, "beam_centers": {pair: {"center_x": 473., "center_y": 514.}},
                             "beam_center_fit": {"reflection_mode": "fourfold"}},
              "scans": [{"scan_id": 1, "polarization_deg": 0}, {"scan_id": 2, "polarization_deg": 90}],
              "polarization_pairs": [{"pair_id": pair}]}
    manifest = {"schema_version": 9, "scan_set_id": scan_set_id, "generated_at_utc": saved,
                "zarr_store": "workup.zarr", "zarr_groups": {group: list(ds.data_vars)}, "configuration": config,
                "review_status": "draft"}
    (export / "manifest.json").write_text(json.dumps(manifest))
    archive = export / "figures"
    archive.mkdir()
    streams = f"{pair}\nConfigured center used for mask: {{'x': 473., 'y': 514.}}\nFitted median (comparison only): {{'x': 473.1, 'y': 514.1}}\n"
    def cell(source, output, execution):
        return {"cell_type": "code", "source": [source], "execution_count": execution,
                "outputs": [{"output_type": "stream", "name": "stdout", "text": [output]}]}
    notebook = {"cells": [cell("check_beam_center_consistency()", streams, 2),
                          cell("save_summary = save_workup_results()", "".join(
                              f"{k}: {export / v}\n" for k, v in (("output_directory", ""), ("manifest", "manifest.json"), ("zarr_store", "workup.zarr"))), 3)]}
    encoded = json.dumps(notebook).encode()
    (archive / "workup.ipynb").write_bytes(encoded)
    index = {"scan_set_id": scan_set_id, "workup_export": {"manifest_sha256": hashlib.sha256((export / "manifest.json").read_bytes()).hexdigest()},
             "source_notebook": {"sha256": hashlib.sha256(encoded).hexdigest()}}
    (archive / "figure_manifest.json").write_text(json.dumps(index))
    return export


class CalculationTests(unittest.TestCase):
    def calculate(self, clean, cap, settings, **kwargs):
        return NS["calculate_summary_anisotropy"](clean, cap, settings, **kwargs)

    def test_chi_only_manual_reference_and_no_mutation(self):
        clean, cap, settings = fixture(varied=True)
        before = clean.copy(deep=True)
        original_cap = cap.copy(deep=True)
        result = self.calculate(clean.transpose("q", "chi", "energy", "polarization"), cap, settings, chi_center=90., chi_halfwidth=20.)
        c = clean.where(clean.q <= cap.min("polarization"))
        ring_mask = (np.asarray(c.chi) - 90) % 360 < 180
        ring = c.isel(chi=np.flatnonzero(ring_mask)).mean("chi")
        normalized = c / ring
        primary = np.flatnonzero((np.asarray(c.chi) >= 70) & (np.asarray(c.chi) < 110))
        p, s = [normalized.sel(polarization=pol, drop=True).isel(chi=primary) for pol in (90, 0)]
        expected1 = ((p-s)/(p+s)).mean("chi")
        expected3 = (p.mean("chi")-s.mean("chi"))/(p.mean("chi")+s.mean("chi"))
        xr.testing.assert_allclose(result.method_1a, expected1)
        xr.testing.assert_allclose(result.method_3, expected3)
        self.assertFalse(np.allclose(result.method_1a.values, result.method_3.values, equal_nan=True))
        for name in ("method_1a", "method_2", "method_3"):
            self.assertEqual(result[name].dims, ("energy", "q"))
            self.assertTrue(result[name].isel(energy=1, q=slice(1,None)).isnull().all())
        xr.testing.assert_identical(clean, before)
        xr.testing.assert_identical(cap, original_cap)

    def test_cross_ratio_and_roles_for_both_pairs(self):
        for pair, center in (((0,90),90.), ((45,135),135.)):
            clean, cap, settings = fixture(pair)
            result = self.calculate(clean,cap,settings,chi_center=center,chi_halfwidth=20.)
            raw = clean.where(clean.q <= cap.min("polarization"))
            means = []
            for angle in (center, center+90):
                distance = (np.asarray(raw.chi)-angle+180)%360-180
                indices = np.flatnonzero((distance>=-20)&(distance<20))
                means.append([raw.sel(polarization=pol,drop=True).isel(chi=indices).mean("chi") for pol in (pair[1],pair[0])])
            expected = np.tanh(.25*np.log(means[0][0]*means[1][1]/(means[0][1]*means[1][0])))
            xr.testing.assert_allclose(result.method_2, expected)
            self.assertEqual(result.attrs["parallel_polarization"], pair[1])
            changed = clean * xr.DataArray([.2,3.],dims="polarization",coords={"polarization": list(pair)})
            rescaled = self.calculate(changed,cap,settings,chi_center=center,chi_halfwidth=20.)
            for method in ("method_1a","method_2","method_3"):
                xr.testing.assert_allclose(result[method],rescaled[method])

    def test_boundary_wrapping_and_energy_alias(self):
        clean, cap, settings = fixture()
        result = self.calculate(clean,cap,settings,chi_center=350.,chi_halfwidth=20.)
        wrapped = self.calculate(clean.rename(energy="E").transpose("q","E","polarization","chi"),cap.rename(energy="E"),settings,chi_center=-10.,chi_halfwidth=20.)
        xr.testing.assert_allclose(result,wrapped)
        angles = np.asarray(clean.chi)[result.selected_wedge_chi.values]
        self.assertTrue((angles < 10).any() and (angles >= -30).any())
        clean,cap,_ = fixture()
        full = self.calculate(clean,cap,{"chi_start_degrees":270.,"chi_end_degrees":630.},chi_center=180.)
        self.assertTrue(bool(full.selected_wedge_chi.sel(chi=179.5)))

    def test_invalid_denominators_missing_support_and_positive_cross_ratio(self):
        clean,cap,settings = fixture()
        zeros = self.calculate(clean*0,cap,settings,chi_center=90.)
        for name in ("method_1a","method_2","method_3"):
            self.assertTrue(zeros[name].isnull().all())
        negative = self.calculate(-abs(clean),cap,settings,chi_center=90.)
        self.assertTrue(negative.method_2.isnull().all())
        clean.values[0,:,260:280,0] = np.nan
        result = self.calculate(clean,cap,settings,chi_center=90.,chi_halfwidth=20.)
        self.assertTrue((result.method_2_primary_chi_count.sel(q=.01) < 40).all())
        self.assertTrue((result.method_3_valid_chi_count.sel(q=.01) < 40).all())

    def test_bad_settings_and_native_grid_validation(self):
        clean,cap,settings=fixture()
        for center,width in ((45.,20.),(90.,0),(90.,46),(float('nan'),20),(True,20)):
            with self.assertRaises(ValueError):
                self.calculate(clean,cap,settings,chi_center=center,chi_halfwidth=width)
        for norm in ({},{"chi_start_degrees":90},{"chi_start_degrees":0,"chi_end_degrees":90}):
            with self.assertRaises(ValueError):
                self.calculate(clean,cap,norm,chi_center=90.)
        with self.assertRaises(ValueError):
            self.calculate(clean,cap.assign_coords(energy=[284.,286.]),settings,chi_center=90.)
        with self.assertRaises(ValueError):
            self.calculate(clean,cap*float('nan'),settings,chi_center=90.)

    def test_cross_check_existing_workup_estimators(self):
        from test_classic_anisotropy import normalized_fixture
        from rsoxs_unified_workup import classic_anisotropy, delongchamp, anisotropy
        for pols,center in (((0,90),90.),((45,135),135.)):
            config,scans,_ = normalized_fixture(pols)
            selections = delongchamp.calculate_delongchamp_anisotropy(config,scans,chi_halfwidth=20.)
            classic = classic_anisotropy.calculate_classic_anisotropy(config,scans,selections)
            pointwise = anisotropy.build_pointwise_anisotropy_maps(config,scans)
            pair = next(iter(selections))
            clean = xr.concat([scans[p]['integration']['clean'].reset_coords(drop=True) for p in pols],dim=xr.IndexVariable('polarization',list(pols)))
            cap = xr.concat([scans[p]['integration']['q_cap'] for p in pols],dim=xr.IndexVariable('polarization',list(pols)))
            summary = self.calculate(clean,cap,config['processing']['normalization'],chi_center=center,chi_halfwidth=20.)
            xr.testing.assert_allclose(summary.method_2,selections[pair].anisotropy)
            xr.testing.assert_allclose(summary.method_3,classic[pair]['3a'].anisotropy)
            pointwise_map=pointwise[pair]['anisotropy']
            mask=np.abs((np.asarray(pointwise_map.chi)-center+180)%360-180)<20
            expected = pointwise_map.isel(chi=np.flatnonzero(mask)).mean('chi')
            xr.testing.assert_allclose(summary.method_1a,expected)


class CatalogAndLoadingTests(unittest.TestCase):
    def test_latest_ksr_campaign_filters(self):
        with tempfile.TemporaryDirectory() as root:
            write_export(root,saved="2026-11-29T01:00:00+00:00")
            write_export(root)
            write_export(root,"DS_EB1A_2026apr_repeats_01")
            write_export(root,"ksr101_2025apr_repeats_01")
            catalog=NS['build_results_catalog'](root)
            view=NS['select_summary_results'](catalog)
            self.assertEqual(len(view),1)
            self.assertEqual(view.iloc[0].sample_id,'ksr100')
            self.assertEqual(view.iloc[0].saved_at_utc.day,30)
            self.assertEqual(len(NS['select_summary_results'](catalog,latest_only=False)),2)
            self.assertEqual(len(NS['select_summary_results'](catalog,only_ksr=False,campaign=None)),3)

    def test_center_provenance_skipped_and_missing(self):
        with tempfile.TemporaryDirectory() as root:
            export=write_export(root)
            catalog=NS['build_results_catalog'](root)
            table=NS['enrich_summary_catalog'](catalog)
            self.assertEqual(table.iloc[0].specified_center_x,473.)
            self.assertEqual(table.iloc[0].fitted_median_x,473.1)
            self.assertEqual(table.iloc[0].mw_g_mol,135500)
            self.assertEqual(table.iloc[0].diameter_nm,50)
            (export/'figures/workup.ipynb').write_text('{}')
            invalid=NS['enrich_summary_catalog'](catalog)
            self.assertTrue(invalid.fitted_median_x.isna().all())
            self.assertIn('hash mismatch',invalid.iloc[0].fitted_center_source)
        with tempfile.TemporaryDirectory() as root:
            write_export(root,skip=True)
            table=NS['enrich_summary_catalog'](NS['build_results_catalog'](root))
            self.assertTrue(table.fitted_median_x.isna().all())
            self.assertEqual(table.iloc[0].fitted_center_source,'not fitted (configured center)')

    def test_accept_output_and_coordinate_metadata_do_not_change_the_numbers(self):
        clean,cap,settings=fixture()
        with_metadata=cap.assign_coords(image_num=0)
        expected=NS['calculate_summary_anisotropy'](clean,cap,settings,chi_center=90.)
        result=NS['calculate_summary_anisotropy'](clean,with_metadata,settings,chi_center=90.)
        xr.testing.assert_identical(result,expected)
        with tempfile.TemporaryDirectory() as root:
            export=write_export(root)
            path=export/'figures/workup.ipynb'
            notebook=json.loads(path.read_text())
            text=notebook['cells'][0]['outputs'][0]['text'][0]
            notebook['cells'][0]['outputs'][0]['text'][0]=text.replace('Configured center used for mask:','TOML center to be approved:')
            encoded=json.dumps(notebook).encode()
            path.write_bytes(encoded)
            index_path=export/'figures/figure_manifest.json'
            index=json.loads(index_path.read_text())
            index['source_notebook']['sha256']=hashlib.sha256(encoded).hexdigest()
            index_path.write_text(json.dumps(index))
            table=NS['enrich_summary_catalog'](NS['build_results_catalog'](root))
            self.assertEqual(table.iloc[0].fitted_median_x,473.1)

    def test_read_only_real_zarr_loading_and_energy_tolerance(self):
        with tempfile.TemporaryDirectory() as root:
            export=write_export(root)
            before={p.relative_to(export):hashlib.sha256(p.read_bytes()).hexdigest() for p in export.rglob('*') if p.is_file()}
            view=NS['select_summary_results'](NS['build_results_catalog'](root))
            sources=NS['load_summary_sources'](view,energies_ev=[284.81,286.],energy_tolerance_ev=.02)
            self.assertEqual(sources[0]['energy_requests'][0],(284.81,284.8))
            summaries=NS['summarize_anisotropy_sources'](sources,chi_centers={'0/90':90.},chi_halfwidths={'0/90':20.})
            self.assertEqual(summaries[0]['result'].method_1a.dims,('energy','q'))
            after={p.relative_to(export):hashlib.sha256(p.read_bytes()).hexdigest() for p in export.rglob('*') if p.is_file()}
            self.assertEqual(before,after)
            with self.assertRaises(ValueError):
                NS['load_summary_sources'](view,energies_ev=[287.],energy_tolerance_ev=.02)
            with self.assertRaises(ValueError):
                NS['load_summary_sources'](view,energies_ev=[284.8,284.81],energy_tolerance_ev=.02)
            with self.assertRaises(ValueError):
                NS['summarize_anisotropy_sources'](sources,chi_centers={},chi_halfwidths={})

    def test_store_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            export=write_export(root)
            view=NS['build_results_catalog'](root)
            manifest=json.loads((export/'manifest.json').read_text())
            manifest['zarr_store']='../other.zarr'
            (export/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                NS['load_summary_sources'](view)
            with self.assertRaises(ValueError):
                NS['enrich_summary_catalog'](view,read_archived_fit_centers=False)


class NotebookAndPlotTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_legend_saved_mw_diameter_and_only_washed_suffix(self):
        clean, cap, settings = fixture()
        result = NS['calculate_summary_anisotropy'](clean, cap, settings, chi_center=90.)
        row = dict(sample_id='ksr100', scan_set_id='ksr100_2026apr_repeats_01',
                   manifest_path='example', saved_at_utc='today',
                   mw_g_mol=135500, diameter_nm=50, wash_state='unwashed')
        panels = [dict(pair='0/90', group='test', result=result,
                       energy_requests=[(284.8, 284.8), (286., 286.)], row=row)]
        with patch.object(NS['plt'], 'show'):
            figures = NS['plot_anisotropy_summary'](panels)
        label = figures[0].legends[0].get_texts()[0].get_text()
        self.assertIn('Mw=135,500 g/mol', label)
        self.assertIn('NP=50 nm', label)
        self.assertNotIn('wash', label)
        self.assertIn('ksr100', label)
        self.assertTrue(NS['_summary_sample_label'](dict(row, wash_state='washed')).endswith('; washed'))
        self.assertNotIn('wash state=', NS['_summary_sample_label'](dict(row, wash_state='washed')))
        for value in (None, float('nan'), '', '<NA>'):
            unknown = dict(row, mw_g_mol=value, diameter_nm=value, wash_state=value)
            label = NS['_summary_sample_label'](unknown)
            self.assertIn('Mw=not recorded', label)
            self.assertIn('NP=not recorded', label)
            self.assertNotIn('wash', label)

    def test_portable_notebook_sources_and_clean_outputs(self):
        notebook=json.loads(NOTEBOOK.read_text())
        for cell in notebook['cells']:
            if cell['cell_type']=='code':
                tree=ast.parse(''.join(cell['source']))
                self.assertFalse(cell['outputs'])
                self.assertIsNone(cell['execution_count'])
                for node in ast.walk(tree):
                    if isinstance(node,ast.ImportFrom):
                        self.assertFalse((node.module or '').startswith('rsoxs_unified_workup'))
        self.assertEqual(notebook['metadata']['kernelspec']['name'],'python3')
        source=''.join(next(c for c in notebook['cells'] if c['id']=='summary-sector-settings')['source'])
        self.assertIn('"0/90": 90.0',source)
        self.assertIn('"45/135": 135.0',source)

    def test_no_workup_environment_imports(self):
        script="""
import importlib.abc, json, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'rsoxs_unified_workup','PyHyperScattering','pyFAI'}:
            raise RuntimeError('Forbidden workup dependency: '+fullname)
sys.meta_path.insert(0,Block())
notebook=json.load(open(sys.argv[1]))
namespace={}
for identifier in ('summary-portable-reader','summary-catalog-functions','summary-analysis-functions','summary-detector-functions'):
    cell=next(c for c in notebook['cells'] if c['id']==identifier)
    exec(''.join(cell['source']),namespace)
print('portable helpers loaded')
"""
        result=subprocess.run([sys.executable,'-B','-c',script,str(NOTEBOOK)],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('portable helpers loaded',result.stdout)

    def test_plot_layout_shared_limits_samples_and_no_mutation(self):
        panels=[]
        for pair,center in (((0,90),90.),((45,135),135.)):
            clean,cap,settings=fixture(pair)
            calculated=NS['calculate_summary_anisotropy'](clean,cap,settings,chi_center=center)
            panels.append(dict(pair='/'.join(map(str,pair)),group='test',result=calculated,
                               energy_requests=[(284.8,284.8),(286.,286.)],row=dict(sample_id='ksr100',scan_set_id='ksr100_2026apr_repeats_01',manifest_path='example',saved_at_utc='today')))
        before=[p['result'].copy(deep=True) for p in panels]
        with patch.object(NS['plt'],'show'):
            figs=NS['plot_anisotropy_summary'](panels,xlim=(.005,.03),ylim=(-.2,.2))
        self.assertEqual(len(figs),2)
        for fig in figs:
            self.assertEqual(len(fig.axes),6)
            self.assertEqual(len(fig.legends),1)
            for ax in fig.axes:
                self.assertEqual(ax.get_ylim(),(-.2,.2))
                self.assertEqual(ax.get_xlim(),(.005,.03))
                self.assertNotIn('Requested', ax.get_title())
                self.assertIn('Energy', ax.get_title())
            self.assertIn('Pointwise', fig.axes[0].get_title())
            self.assertIn('DeLongchamp', fig.axes[2].get_title())
            self.assertIn('PyHyperScattering', fig.axes[4].get_title())
            self.assertNotIn('Methods 1a', fig._suptitle.get_text())
        self.assertEqual(figs[0].axes[0].lines[0].get_color(),figs[1].axes[0].lines[0].get_color())
        for p,original in zip(panels,before):
            xr.testing.assert_identical(p['result'],original)


def detector_fixture():
    energies = [284.8, 286.]
    shape = (61, 63)
    raw = xr.DataArray(np.full((2, 2, *shape), 200., dtype=float),
                      dims=('polarization', 'energy', 'pix_y', 'pix_x'),
                      coords={'polarization': [0., 90.], 'energy': energies,
                              'pix_y': np.arange(shape[0]), 'pix_x': np.arange(shape[1])})
    raw.values[0, 1, 50, 48] = -1.
    raw.values[1, 0, 10, 10] = -2.
    darks = {}
    for index, pol in enumerate((0., 90.)):
        values = np.zeros((2, *shape))
        values[:, 3+index, 4+index] = 1000.
        darks[pol] = xr.DataArray(values, dims=('time', 'pix_y', 'pix_x'),
                                 coords={'time': [0, 1], 'pix_y': raw.pix_y, 'pix_x': raw.pix_x})
    settings = {'darks': {'upper_percentile': 99.98},
                'beamstop': {'center_x': 40, 'center_y': 25, 'length': 20, 'width': 4, 'angle_degrees': -35},
                'detector_borders': {'left_pixels': 1, 'right_pixels': 2, 'bottom_pixels': 1, 'top_pixels': 2},
                'center_mask': {'saturation_search_width': 42, 'outer_usable_radius': 25},
                'beam_centers': {'pair': {'center_x': 31.2, 'center_y': 30.7}}}
    return raw, darks, settings, {'x': 31.2, 'y': 30.7}


def write_detector_export(root):
    export = write_export(root)
    raw, darks, settings, center = detector_fixture()
    reconstructed = NS['reconstruct_pair_detector_images'](raw, darks, settings, center)
    manifest = json.loads((export/'manifest.json').read_text())
    prefix = next(iter(manifest['zarr_groups'])).removesuffix('/scan_products')
    pair = prefix.split('/')[-1]
    settings['beam_centers'] = {pair: {'center_x': center['x'], 'center_y': center['y']}}
    manifest['configuration']['processing'].update(settings)
    store = export/'workup.zarr'
    # Store only the geometry changes in the original scan_products group.
    import zarr
    zarr.open_group(store, mode='a')[prefix+'/scan_products'].attrs['beam_center'] = center
    for index, pol in enumerate((0., 90.)):
        base = prefix+f'/scans/{index+1}'
        for kind, values in (('data', raw.sel(polarization=pol, drop=True)), ('darks', darks[pol])):
            ds = xr.Dataset({kind: values}, attrs={'polarization_deg': pol})
            ds.to_zarr(store, group=base+'/'+kind, mode='a', consolidated=False)
            manifest['zarr_groups'][base+'/'+kind] = [kind]
    geometry = dict(dist=.03, pixel1=6e-5, pixel2=6e-5, poni1=center['y']*6e-5, poni2=center['x']*6e-5,
                    rot1=0., rot2=0., rot3=0., beam_center_x=center['x'], beam_center_y=center['y'])
    attrs = {'overlay_energy_ev': 284.8,
             'source_provenance': [{'scan_id': 1, 'polarization_deg': 0.}, {'scan_id': 2, 'polarization_deg': 90.}],
             'overlay_geometry': [geometry, geometry],
             'overlay_input_fingerprints': [NS['_detector_fingerprint'](
                 reconstructed.masked_data_final.sel(polarization=pol, energy=284.8, drop=True)) for pol in (0., 90.)]}
    group = prefix+'/delongchamp_anisotropy'
    xr.Dataset(attrs=attrs).to_zarr(store, group=group, mode='a', consolidated=True)
    manifest['zarr_groups'][group] = []
    (export/'manifest.json').write_text(json.dumps(manifest))
    return export


class DetectorReviewTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_reconstructed_masks_match_independent_workup_recipe(self):
        from rsoxs_unified_workup import masks, darks as workup_darks
        raw, darks, settings, center = detector_fixture()
        original_raw = raw.copy(deep=True)
        original_darks = {p: d.copy(deep=True) for p, d in darks.items()}
        scans = {p: {'data': raw.sel(polarization=p, drop=True), 'darks': d, 'scan_id': i+1}
                 for i, (p, d) in enumerate(darks.items())}
        cutoffs = {p: float(np.percentile(d.values[np.isfinite(d.values)], 99.98)) for p, d in darks.items()}
        dark_masks, _ = workup_darks.build_dark_masks(scans, cutoffs)
        beamstop, vertices = masks.create_beamstop_mask(raw.shape[-2:], settings['beamstop'])
        border = masks.create_border_mask(raw.shape[-2:], settings['detector_borders'])
        pairs = {'pair': (0., 90.)}
        static = masks.combine_static_masks(dark_masks, beamstop, border, pairs)
        masks.apply_static_masks(scans, static)
        saturation = masks.build_saturation_masks(scans, pairs)
        centers, _ = masks.build_center_masks(saturation, vertices, settings, pairs)
        final = masks.build_final_masks(static, saturation, centers, pairs)
        masks.apply_final_masks(scans, final)
        rebuilt = NS['reconstruct_pair_detector_images'](raw.transpose('pix_x', 'energy', 'polarization', 'pix_y'), darks, settings, center)
        for p in darks:
            np.testing.assert_array_equal(rebuilt.final_mask.sel(polarization=p).values, final[p].values)
            np.testing.assert_array_equal(rebuilt.masked_data_final.sel(polarization=p).values, scans[p]['masked_data_final'].values)
        self.assertNotEqual(float(rebuilt.center_radius_pixels[1]), float(rebuilt.center_radius_pixels[0]))
        xr.testing.assert_identical(raw, original_raw)
        for p in darks:
            xr.testing.assert_identical(darks[p], original_darks[p])

    def test_numpy_beamstop_matches_workup_rasterization(self):
        from rsoxs_unified_workup.masks import create_beamstop_mask
        rng = np.random.default_rng(33)
        for index in range(50):
            settings = dict(center_x=float(rng.uniform(-20, 70)), center_y=float(rng.uniform(-20, 70)),
                            length=float(rng.uniform(8, 70)), width=float(rng.uniform(4, 15)),
                            angle_degrees=float(rng.uniform(-180, 180)))
            expected, vertices = create_beamstop_mask((50, 60), settings)
            actual, actual_vertices = NS['_saved_beamstop']((50, 60), settings)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(actual_vertices, vertices)

    def test_pixel_projection_matches_pyfai_and_refuses_tilt(self):
        from pyFAI.integrator.azimuthal import AzimuthalIntegrator
        geometry = dict(dist=.03, pixel1=6e-5, pixel2=7e-5, poni1=.001, poni2=.002,
                        rot1=0., rot2=0., rot3=0.)
        integrator = AzimuthalIntegrator(**geometry, wavelength=1.239842e-6/284.8)
        q, chi = NS['_detector_pixel_maps']((60, 63), geometry, 284.8)
        np.testing.assert_allclose(q, integrator.qArray((60, 63))/10, rtol=1e-7, atol=1e-10)
        np.testing.assert_allclose(chi, np.rad2deg(integrator.chiArray((60, 63))), atol=1e-5)
        with self.assertRaisesRegex(ValueError, 'untilted'):
            NS['_detector_pixel_maps']((60, 63), dict(geometry, rot1=.1), 284.8)

    def test_overlay_uses_recorded_selectors_not_setting_names(self):
        clean, cap, settings = fixture()
        result = NS['calculate_summary_anisotropy'](clean, cap, settings, chi_center=90.)
        raw, darks, settings, center = detector_fixture()
        frame = NS['reconstruct_pair_detector_images'](raw, darks, settings, center).masked_data_final.sel(polarization=0., energy=284.8, drop=True)
        geometry = dict(dist=.03, pixel1=6e-5, pixel2=6e-5, poni1=center['y']*6e-5, poni2=center['x']*6e-5,
                        rot1=0., rot2=0., rot3=0.)
        before = NS['summary_detector_selections'](result, frame, geometry, 284.8)
        result.attrs['chi_center_degrees'] = 200.
        result.attrs['chi_halfwidth_degrees'] = 1.
        after = NS['summary_detector_selections'](result, frame, geometry, 284.8)
        np.testing.assert_array_equal(before['selected_aperture'], after['selected_aperture'])
        self.assertFalse((after['selected_pixels'] & ~np.isfinite(frame.values)).any())
        result.selected_wedge_chi.values[:] = False
        self.assertFalse(NS['summary_detector_selections'](result, frame, geometry, 284.8)['selected_aperture'].any())

    def test_saved_images_are_verified_and_files_remain_unchanged(self):
        with tempfile.TemporaryDirectory() as root:
            export = write_detector_export(root)
            view = NS['build_results_catalog'](root)
            sources = NS['load_summary_sources'](view)
            before = {p.relative_to(export): hashlib.sha256(p.read_bytes()).hexdigest() for p in export.rglob('*') if p.is_file()}
            rebuilt = NS['load_reconstructed_detector_pair'](sources[0])
            self.assertEqual(rebuilt.attrs['verification_energy_ev'], 284.8)
            self.assertEqual(rebuilt.masked_data_final.dims, ('polarization', 'energy', 'pix_y', 'pix_x'))
            after = {p.relative_to(export): hashlib.sha256(p.read_bytes()).hexdigest() for p in export.rglob('*') if p.is_file()}
            self.assertEqual(before, after)
            import zarr
            group = sources[0]['group'].removesuffix('/scan_products')+'/delongchamp_anisotropy'
            zarr.open_group(export/'workup.zarr', mode='a')[group].attrs['overlay_input_fingerprints'] = ['incorrect', 'incorrect']
            zarr.consolidate_metadata(export/'workup.zarr')
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                NS['load_reconstructed_detector_pair'](sources[0])

    def test_detector_figure_all_polarizations_energies_and_failed_pair_skip(self):
        with tempfile.TemporaryDirectory() as root:
            write_detector_export(root)
            sources = NS['load_summary_sources'](NS['build_results_catalog'](root))
            results = NS['summarize_anisotropy_sources'](sources, chi_centers={'0/90': 90.}, chi_halfwidths={'0/90': 20.})
            figures = []
            with patch.object(NS['plt'], 'show', side_effect=lambda: figures.append(plt.gcf())):
                report = NS['plot_summary_detector_reviews'](results, sources)
            self.assertEqual(len(figures), 1)
            self.assertEqual(len(figures[0].axes), 5)  # Four images and one shared intensity colorbar.
            self.assertEqual(report[0]['status'], 'verified reconstruction')
            self.assertEqual(report[0]['displayed_energies_ev'], [284.8, 286.])
            for ax in figures[0].axes[:4]:
                self.assertIn('pol=', ax.get_title())
                self.assertEqual(len(ax.images), 1)  # The real intensity image only; no shaded overlays.
                self.assertEqual(ax.images[0].get_cmap().name, 'jet')
                self.assertEqual(ax.images[0].get_clim(), (10., 1e6))
                self.assertEqual(ax.images[0].get_cmap().get_bad()[3], 0.)
                self.assertGreater(len(ax.collections), 0)  # Outlines use recorded usable-pixel selections.
                self.assertNotIn('Requested', ax.get_title())
                labels = [text.get_text() for text in ax.get_legend().get_texts()]
                np.testing.assert_equal(ax.get_legend().get_lines()[0].get_color(), (1., .35, .8))
                np.testing.assert_equal(ax.get_legend().get_lines()[1].get_color(), (0., 1., 1.))
                self.assertTrue(any('DeLongchamp only' in label for label in labels))
                self.assertTrue(all('(1a/2/3)' not in label for label in labels))
            with patch.object(NS['plt'], 'show', side_effect=lambda: figures.append(plt.gcf())):
                NS['plot_summary_detector_reviews'](results, sources, vmin=20., vmax=2000.,
                                                     show_companion=False, cmap='viridis')
            for ax in figures[-1].axes[:4]:
                self.assertEqual(ax.images[0].get_cmap().name, 'viridis')
                self.assertEqual(ax.images[0].get_clim(), (20., 2000.))
                self.assertEqual(len(ax.get_legend().get_texts()), 1)
            with patch.dict(NS, load_reconstructed_detector_pair=lambda _: (_ for _ in ()).throw(ValueError('bad fingerprint'))):
                with patch.object(NS['plt'], 'show') as show:
                    report = NS['plot_summary_detector_reviews'](results, sources)
            self.assertEqual(report[0]['status'], 'skipped')
            show.assert_not_called()


if __name__=='__main__':
    unittest.main()
