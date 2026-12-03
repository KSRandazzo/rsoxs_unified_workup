"""Build offline, immutable-data KSR figure and anisotropy story reports.

Run from any folder. Only generated report files are written; all input results
are read-only. Calculation/reconstruction helpers come from the trusted local
summary notebook so this does not import the beamline processing environment.
"""
import argparse
import base64
from datetime import datetime, timezone
import gzip
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np
from PIL import Image
from matplotlib import colormaps
from matplotlib.colors import LogNorm


STORIES = {
    'MW': ['ksr220', 'ksr221', 'ksr219', 'ksr219alt', 'ksr217', 'ksr216', 'ksr215'],
    'Washing': ['ksr233', 'ksr234', 'ksr232', 'ksr219', 'ksr219alt', 'ksr221', 'ksr217', 'ksr213'],
    'Chemistry': ['ksr224', 'ksr228', 'ksr219', 'ksr219alt'],
}


def helpers(project):
    notebook = json.loads((Path(project)/'notebooks/summarize_anisotropy.ipynb').read_text())
    ns = {}
    for identifier in ('summary-portable-reader', 'summary-catalog-functions',
                       'summary-analysis-functions', 'summary-detector-functions'):
        cell = next(c for c in notebook['cells'] if c.get('id') == identifier)
        exec(compile(''.join(cell['source']), identifier, 'exec'), ns)
    return ns


def safe_child(directory, relative):
    child = Path(relative)
    if child.is_absolute() or '..' in child.parts:
        raise ValueError('Archive path must stay inside its export')
    path = (Path(directory)/child).resolve()
    path.relative_to(Path(directory).resolve())
    return path


def metadata(row):
    def number(key):
        try:
            value = float(row.get(key))
            return value if np.isfinite(value) else None
        except (ValueError, TypeError):
            return None
    def string(key):
        value = row.get(key)
        text = '' if value is None else str(value).strip()
        return '' if text.casefold() in {'', 'nan', 'n/a', 'na', 'null', '<na>'} else text
    return {'id': string('sample_id'), 'scanSet': string('scan_set_id'),
            'mw': number('mw_g_mol'), 'diameter': number('diameter_nm'),
            'wash': string('wash_state'), 'polymer': string('polymer'),
            'sampleNotes': string('sample_notes'),
            'bareNP': string('polymer').casefold() == 'none' and (number('diameter_nm') or 0) > 0,
            'description': string('sample_description'), 'saved': string('saved_at_utc'),
            'reviewStatus': string('review_status'), 'manifest': string('manifest_path'),
            'metadataRevision': string('metadata_revision'), 'metadataUpdatedAt': string('metadata_updated_at_utc'),
            'metadataUpdatedBy': string('metadata_updated_by'), 'metadataRecord': string('metadata_record'),
            'metadataUpdateStatus': string('metadata_update_status'),
            'scanWarnings': string('scan_warnings'), 'workupStatus': string('workup_status')}


def packed(array, dtype='<f8'):
    values = np.ascontiguousarray(array, dtype=dtype)
    # Lossless byte-plane shuffle makes smooth native arrays/maps much smaller.
    shuffled = values.view(np.uint8).reshape(-1, values.dtype.itemsize).T.copy().tobytes()
    return base64.b64encode(gzip.compress(shuffled, compresslevel=6, mtime=0)).decode('ascii')


def inline_image(image, format='PNG', **options):
    buffer = BytesIO()
    image.save(buffer, format=format, **options)
    mime = 'image/jpeg' if format == 'JPEG' else 'image/png'
    return 'data:'+mime+';base64,'+base64.b64encode(buffer.getvalue()).decode('ascii')


def figure_payload(view):
    """Verified original figure records; compact previews, never recalculate plots."""
    payload = {'exports': [], 'figures': [], 'warnings': []}
    for _, row in view.iterrows():
        meta = metadata(row)
        if meta['metadataUpdateStatus'] == 'invalid':
            raise ValueError('Invalid metadata history for '+meta['scanSet']+'; inspect it before rebuilding reports')
        export = Path(row['manifest_path']).resolve().parent
        index_path = export/'figures/figure_manifest.json'
        payload['exports'].append(meta)
        try:
            if not index_path.is_file():
                raise ValueError('No figure archive on this latest export (no older export substituted)')
            index = json.loads(index_path.read_text())
            if index.get('scan_set_id') != row['scan_set_id'] or index.get('workup_export', {}).get('manifest_sha256') != hashlib.sha256((export/'manifest.json').read_bytes()).hexdigest():
                raise ValueError('Archive belongs to a different/changed export')
            snapshot = safe_child(index_path.parent, index['source_notebook']['snapshot'])
            if hashlib.sha256(snapshot.read_bytes()).hexdigest() != index['source_notebook']['sha256']:
                raise ValueError('Archived notebook fingerprint mismatch')
            occurrences = {}
            for figure in index['figures']:
                path = safe_child(index_path.parent, figure['filename'])
                contents = path.read_bytes()
                if hashlib.sha256(contents).hexdigest() != figure['sha256']:
                    raise ValueError('Figure fingerprint mismatch: '+figure['filename'])
                name = figure.get('figure_name') or 'Legacy cell '+str(figure['cell_number'])
                canonical = re.sub(r'ksr\w+_2026apr_(?:longC|repeats)_\d+', '{scan-set}', name, flags=re.I)
                occurrences[canonical] = occurrences.get(canonical, 0)+1
                occurrence = occurrences[canonical]
                key = canonical+' / '+str(occurrence)
                with Image.open(BytesIO(contents)) as original:
                    preview = original.convert('RGB')
                    preview.thumbnail((1280, 1024), Image.Resampling.LANCZOS)
                    image = inline_image(preview, 'JPEG', quality=84, optimize=True)
                payload['figures'].append({'scanSet': meta['scanSet'], 'sample': meta['id'],
                    'key': key, 'name': canonical, 'occurrence': occurrence,
                    'context': figure.get('figure_context') or '', 'image': image, 'metadata': meta,
                    'original': path.as_uri(), 'sha256': figure['sha256'],
                    'originalWidth': figure['width_pixels'], 'originalHeight': figure['height_pixels']})
            print(f"Figures: {row['scan_set_id']}: {len(index['figures'])}", flush=True)
        except (ValueError, KeyError, OSError) as error:
            payload['warnings'].append(meta['scanSet']+': '+str(error))
    return payload


def detector_payload(ns, source, clean, cap):
    """Exact verified masks, jet/log intensity PNGs, and native-bin pixel mapping."""
    detector = ns['load_reconstructed_detector_pair'](source)
    frames = []
    for pi, pol in enumerate(clean.polarization.values):
        detector_index = int(np.flatnonzero(detector.polarization.values == pol)[0])
        geometry = detector.attrs['overlay_geometry'][detector_index]
        for ei, energy in enumerate(clean.energy.values):
            frame = detector.masked_data_final.sel(polarization=pol, energy=energy, drop=True)
            q, chi = ns['_detector_pixel_maps'](frame.shape, geometry, float(energy))
            ci, qi, radial = ns['_summary_native_bin_indices'](clean.chi.values, clean.q.values, chi, q)
            aperture = radial & (q <= cap[ei])
            valid = aperture & np.isfinite(frame.values)
            mapping = np.where(valid, ci*clean.sizes['q']+qi, -1).astype('<i4')
            aperture_mapping = np.where(aperture, ci*clean.sizes['q']+qi, -1).astype('<i4')
            values = np.ma.masked_invalid(frame.values)
            values = np.ma.masked_less_equal(values, 0)
            # Compact, lossless indexed PNG for this rendered jet image. Reserve
            # one palette entry for masked black pixels; the remaining 255
            # entries span the same jet/log display, not the calculation data.
            normalized = LogNorm(10, 1e6)(values)
            pixels = np.clip(normalized.filled(0)*255, 0, 254).astype(np.uint8)
            pixels[np.ma.getmaskarray(values)] = 255
            image = Image.fromarray(np.flipud(pixels)).convert('P')
            palette = colormaps['jet'](np.linspace(0, 1, 255), bytes=True)[:, :3]
            image.putpalette(np.concatenate([palette, [[0, 0, 0]]]).astype(np.uint8).flatten().tolist())
            frames.append({'pol': float(pol), 'energyIndex': ei,
                'width': frame.sizes['pix_x'], 'height': frame.sizes['pix_y'],
                'image': inline_image(image),
                'bins': packed(mapping, '<i4'), 'apertureBins': packed(aperture_mapping, '<i4'),
                'qCap': float(cap[ei])})
    return {'frames': frames, 'verifiedEnergy': detector.attrs['verification_energy_ev']}


def story_payload(ns, view):
    members = set(sum(STORIES.values(), []))
    chosen = view.loc[view.sample_id.str.casefold().isin(members)]
    payload = {'stories': STORIES, 'samples': [], 'sources': [], 'warnings': [],
               'energies': [284.8, 286.], 'washingTolerance': .05}
    for _, row in chosen.iterrows():
        if str(row.get('metadata_update_status')) == 'invalid':
            raise ValueError('Invalid metadata history for '+str(row['scan_set_id']))
        payload['samples'].append(metadata(row))
        try:
            sources = ns['load_summary_sources'](view.loc[[row.name]], energies_ev=payload['energies'])
        except (ValueError, KeyError, OSError) as error:
            payload['warnings'].append(row['sample_id']+': '+str(error))
            continue
        for source in sources:
            clean = source['clean']
            if 'E' in clean.dims:
                clean = clean.rename(E='energy')
            clean = clean.transpose('polarization', 'energy', 'chi', 'q').sortby('polarization')
            caps = source['q_cap'].min('polarization', skipna=False) if 'polarization' in source['q_cap'].dims else source['q_cap']
            cap = np.asarray(caps.values, float)
            # Exercise the authoritative Python implementation for validation;
            # HTML uses the exact same conventions and serialized float64 input.
            center = 90. if source['pair'] == '0/90' else 135.
            ns['calculate_summary_anisotropy'](clean, source['q_cap'], source['normalization_settings'], chi_center=center)
            norm, _ = ns['_normalization_selector'](clean.chi, source['normalization_settings'])
            item = {'sample': row['sample_id'], 'scanSet': row['scan_set_id'], 'pair': source['pair'],
                'polarizations': clean.polarization.values.tolist(), 'energies': clean.energy.values.tolist(),
                'energyRequests': source['energy_requests'], 'chi': clean.chi.values.tolist(),
                'q': clean.q.values.tolist(), 'caps': cap.tolist(),
                'normalization': np.flatnonzero(norm.values).tolist(), 'clean': packed(clean.values),
                'manifestSha256': source['manifest_sha256'], 'detector': None}
            try:
                item['detector'] = detector_payload(ns, source, clean, cap)
            except (ValueError, KeyError, OSError) as error:
                payload['warnings'].append(f"{row['sample_id']} {source['pair']}: detector review unavailable: {error}")
            payload['sources'].append(item)
            print(f"Story inputs: {row['sample_id']}; pair {source['pair']}; verified detector={item['detector'] is not None}", flush=True)
    payload['missing'] = {name: [sample for sample in samples if sample not in set(chosen.sample_id)]
                          for name, samples in STORIES.items()}
    return payload


def html_report(template, data, javascript=''):
    # Never let a saved metadata string terminate its JSON script element.
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    return template.replace('/*__ENGINE__*/', javascript).replace('__REPORT_DATA__', encoded)


def publish(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix='.'+path.stem+'-', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.chmod(name, 0o644)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def build(project, output, assets=None, only='all'):
    project, output = Path(project).resolve(), Path(output).resolve()
    assets = Path(assets) if assets else Path(__file__).resolve().parent/'ksr_reports'
    ns = helpers(project)
    catalog = ns['build_results_catalog'](project/'results')
    stamp = datetime.now(timezone.utc).isoformat()
    if only not in ('all', 'figures', 'stories'):
        raise ValueError('only must be all, figures or stories')
    figure_data = figure_payload(ns['select_summary_results'](catalog, scan_type=None, energy_region=None)) if only in ('all', 'figures') else None
    story_data = story_payload(ns, ns['select_summary_results'](catalog, scan_type='repeats', energy_region='C')) if only in ('all', 'stories') else None
    for data in (figure_data, story_data):
        if data is None:
            continue
        data['generatedAt'] = stamp
        data['latestRule'] = 'Latest completed save per scan set; exact 2026apr token; all review statuses including drafts'
    for filename, template, data, engine in (
        ('all_fig_review.html', 'figures.html', figure_data, ''),
        ('anisotropy_stories.html', 'stories.html', story_data, (assets/'anisotropy.js').read_text()),
    ):
        if data is None:
            continue
        path = output/'figure_review'/filename if filename == 'all_fig_review.html' else output/filename
        publish(path, html_report((assets/template).read_text(), data, engine))
        print(f"Saved {path} ({path.stat().st_size/1e6:.1f} MB)", flush=True)
    return figure_data, story_data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--only', choices=('all', 'figures', 'stories'), default='all')
    args = parser.parse_args()
    build(args.project, args.output or args.project/'reports', args.assets, args.only)
