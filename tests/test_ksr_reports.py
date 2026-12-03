"""Offline report generation, source safety and exact serialization tests."""
import base64
import gzip
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch
import hashlib
import numpy as np
import pandas as pd
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT/'scripts/build_ksr_reports.py'
if not SCRIPT.exists():
    SCRIPT = Path(__file__).resolve().parent/'build_ksr_reports.py'
spec=importlib.util.spec_from_file_location('ksr_reports_builder', SCRIPT)
builder=importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class ReportTests(unittest.TestCase):
    def test_numerical_gallery_default_path_and_explicit_output(self):
        script = PROJECT / 'scripts/build_data_figure_report.py'
        spec = importlib.util.spec_from_file_location('data_gallery_builder', script)
        gallery = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gallery)
        empty = pd.DataFrame(columns=['scan_set_id', 'manifest_path'])
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder)
            cases = [([], project / 'reports/figure_review/data_backed_fig_review.html'),
                     (['--output', str(project / 'custom.html')], project / 'custom.html')]
            for extra, expected in cases:
                with patch.object(sys, 'argv', [str(script), '--project', str(project), *extra]), \
                     patch.object(gallery, 'build_results_catalog', return_value=empty), \
                     patch.object(gallery, 'select_results', return_value=empty), \
                     patch.object(gallery, 'build_figure_report', return_value={}) as generate:
                    gallery.main()
                self.assertEqual(generate.call_args.args, ([], expected))

    def test_packed_float64_and_integer_are_lossless(self):
        values=np.array([1.123456789, np.nan, np.inf, -5.],'<f8')
        data=np.frombuffer(gzip.decompress(base64.b64decode(builder.packed(values))),np.uint8)
        restored=data.reshape(8,-1).T.copy().reshape(-1).view('<f8')
        np.testing.assert_equal(values,restored)
        ints=np.array([-1,0,6000],'<i4')
        data=np.frombuffer(gzip.decompress(base64.b64decode(builder.packed(ints,'<i4'))),np.uint8)
        restored=data.reshape(4,-1).T.copy().reshape(-1).view('<i4')
        np.testing.assert_equal(ints,restored)

    def test_html_metadata_cannot_terminate_script(self):
        data={'name':'</script><script>alert(1)</script>', 'nan':None}
        rendered=builder.html_report('<script type="application/json">__REPORT_DATA__</script>',data)
        self.assertEqual(rendered.count('</script>'),1)
        self.assertIn('\\u003c/script>',rendered)

    def test_metadata_missing_values_and_washing_members(self):
        meta=builder.metadata({'sample_id':'ksr216','mw_g_mol':np.nan,'diameter_nm':50,'wash_state':'unwashed'})
        self.assertIsNone(meta['mw'])
        self.assertEqual(meta['diameter'],50)
        self.assertIn('ksr219alt',builder.STORIES['MW'])
        self.assertEqual(len(builder.STORIES['Washing']),8)
        self.assertIn('ksr213',builder.STORIES['Washing'])
        self.assertEqual(len(builder.STORIES['Chemistry']),4)

    def test_unsafe_archive_children_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            for path in ('../elsewhere','/etc/passwd'):
                with self.assertRaises(ValueError):builder.safe_child(folder,path)

    def test_missing_archive_does_not_substitute_old_results(self):
        with tempfile.TemporaryDirectory() as folder:
            view=pd.DataFrame([{'sample_id':'ksr216','scan_set_id':'ksr216_2026apr_repeats_01','manifest_path':str(Path(folder)/'manifest.json')}])
            result=builder.figure_payload(view)
            self.assertEqual(len(result['exports']),1)
            self.assertFalse(result['figures'])
            self.assertIn('No figure archive',result['warnings'][0])

    def test_verified_figures_group_names_across_samples_and_preserve_original(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);rows=[]
            for sample in ('ksr215','ksr216'):
                export=root/sample;figures=export/'figures';figures.mkdir(parents=True)
                scan=sample+'_2026apr_repeats_01';manifest=b'{"test":true}'
                (export/'manifest.json').write_bytes(manifest)
                snapshot=b'{}';(figures/'workup.ipynb').write_bytes(snapshot)
                image=BytesIO();Image.new('RGB',(20,10),'red').save(image,'PNG');png=image.getvalue()
                (figures/'test.png').write_bytes(png)
                index={'scan_set_id':scan,'workup_export':{'manifest_sha256':hashlib.sha256(manifest).hexdigest()},
                    'source_notebook':{'snapshot':'workup.ipynb','sha256':hashlib.sha256(snapshot).hexdigest()},
                    'figures':[{'filename':'test.png','sha256':hashlib.sha256(png).hexdigest(),'figure_name':'review-'+scan+'_pair_0_90','figure_context':'Test','width_pixels':20,'height_pixels':10}]}
                (figures/'figure_manifest.json').write_text(json.dumps(index))
                rows.append({'sample_id':sample,'scan_set_id':scan,'manifest_path':str(export/'manifest.json')})
            result=builder.figure_payload(pd.DataFrame(rows))
            self.assertEqual(len(result['figures']),2)
            self.assertEqual(result['figures'][0]['key'],result['figures'][1]['key'])
            self.assertTrue(result['figures'][0]['image'].startswith('data:image/jpeg;base64,'))
            self.assertFalse(result['warnings'])
            self.assertEqual((root/'ksr215/figures/test.png').read_bytes(),png)
            (root/'ksr215/figures/test.png').write_bytes(b'wrong')
            result=builder.figure_payload(pd.DataFrame(rows))
            self.assertEqual(len(result['figures']),1)
            self.assertIn('fingerprint mismatch',result['warnings'][0])

    def test_atomic_generated_publication(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'report.html'
            builder.publish(path,'first')
            with patch.object(builder.os,'replace',side_effect=OSError('failed')):
                with self.assertRaises(OSError):builder.publish(path,'second')
            self.assertEqual(path.read_text(),'first')
            self.assertEqual(list(Path(folder).iterdir()),[path])
            self.assertEqual(path.stat().st_mode & 0o777, 0o644)

    def test_story_controls_and_only_story_generation(self):
        template=(SCRIPT.parent/'ksr_reports/stories.html').read_text()
        self.assertIn('id="fringeMin"',template)
        self.assertIn('id="fringeMax"',template)
        self.assertIn('id="fringePlot"',template)
        self.assertIn('AnisotropyEngine.fringeMeasurement',template)
        self.assertIn('frame.apertureBins',template)
        self.assertIn('id="referenceMin"',template)
        self.assertIn('id="referenceMax"',template)
        self.assertIn('value="max_reference"',template)
        self.assertIn('value="min_reference"',template)
        self.assertIn('value="-.06"',template)
        self.assertIn('value=".02"',template)
        self.assertNotIn('second fringe',template.casefold())
        self.assertNotIn('second-fringe',template.casefold())
        self.assertLess(template.index('<aside id="samples"'),template.index('<svg id="plot"'))
        self.assertIn('Polymer chemistry',template)
        with tempfile.TemporaryDirectory() as folder:
            ns={'build_results_catalog':lambda _:pd.DataFrame(), 'select_summary_results':lambda *a,**kw:pd.DataFrame()}
            with patch.object(builder,'helpers',return_value=ns), patch.object(builder,'story_payload',return_value={'samples':[]}), patch.object(builder,'figure_payload',side_effect=AssertionError('figure report must not be rebuilt')):
                builder.build(PROJECT,Path(folder),assets=SCRIPT.parent/'ksr_reports',only='stories')
            self.assertTrue((Path(folder)/'anisotropy_stories.html').exists())
            self.assertFalse((Path(folder)/'all_fig_review.html').exists())
            self.assertFalse((Path(folder)/'figure_review').exists())

    def test_figure_reports_are_separated_from_analysis_reports(self):
        with tempfile.TemporaryDirectory() as folder:
            ns={'build_results_catalog':lambda _:pd.DataFrame(), 'select_summary_results':lambda *a,**kw:pd.DataFrame()}
            with patch.object(builder,'helpers',return_value=ns), \
                 patch.object(builder,'story_payload',return_value={'samples':[]}), \
                 patch.object(builder,'figure_payload',return_value={'figures':[]}):
                builder.build(PROJECT,Path(folder),assets=SCRIPT.parent/'ksr_reports',only='all')
            self.assertTrue((Path(folder)/'figure_review/all_fig_review.html').exists())
            self.assertFalse((Path(folder)/'all_fig_review.html').exists())
            self.assertTrue((Path(folder)/'anisotropy_stories.html').exists())

    def test_outer_aperture_map_does_not_replace_masked_pixel_map(self):
        from test_anisotropy_summary_notebook import NS, fixture, detector_fixture
        clean,cap,_=fixture()
        raw,darks,settings,center=detector_fixture()
        detector=NS['reconstruct_pair_detector_images'](raw,darks,settings,center)
        geometry=dict(dist=.03,pixel1=6e-5,pixel2=6e-5,poni1=center['y']*6e-5,poni2=center['x']*6e-5,rot1=0.,rot2=0.,rot3=0.)
        detector.attrs.update(overlay_geometry=[geometry,geometry],verification_energy_ev=284.8)
        ns=dict(NS,load_reconstructed_detector_pair=lambda _:detector)
        payload=builder.detector_payload(ns,{},clean,cap.min('polarization').values)
        decode=lambda text:np.frombuffer(gzip.decompress(base64.b64decode(text)),np.uint8).reshape(4,-1).T.copy().reshape(-1).view('<i4')
        found_masked_aperture=False
        for frame in payload['frames']:
            used,aperture=decode(frame['bins']),decode(frame['apertureBins'])
            actual=detector.masked_data_final.sel(polarization=frame['pol']).isel(energy=frame['energyIndex']).values.ravel()
            self.assertTrue(np.all(used[~np.isfinite(actual)]==-1))
            np.testing.assert_array_equal(used[used>=0],aperture[used>=0])
            found_masked_aperture|=np.any((aperture>=0)&~np.isfinite(actual))
        self.assertTrue(found_masked_aperture)

    def test_all_diffraction_review_option_is_scoped_to_current_curves(self):
        template=(SCRIPT.parent/'ksr_reports/stories.html').read_text()
        self.assertIn("allOption.textContent='All included samples'",template)
        self.assertIn("all?curves:curves.filter",template)
        self.assertIn("const method=$('method').value,ei=Number($('energy').value)",template)
        self.assertIn('detector-sample-heading',template)
        self.assertIn('No raw or approximate images are substituted',template)
        self.assertIn('if(version!==reviewVersion)return',template)


if __name__=='__main__':unittest.main()
