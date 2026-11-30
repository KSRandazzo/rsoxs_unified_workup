"""Capture the actual SST1 dark operation without changing its numerical policy.

The installed loader is not patched on disk or globally. A private, per-call
copy of its loadRun function has two capture hooks: the retrieved primary
array, and the existing nested subtract_dark operation. All other operations
remain the installed loader's code. Unknown subtraction/combination code is
rejected, not silently interpreted as an earlier version.
"""
import ast
from copy import deepcopy
import hashlib
from importlib.metadata import version, PackageNotFoundError
import inspect

import numpy as np
import pandas as pd
import xarray as xr


ATOL = 1e-9
RTOL = 1e-12
SOURCE_INDEX = "source_primary_frame_index"
SOURCE_TIME = "source_image_timestamp"


def _json(value):
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json(value.tolist())
    if isinstance(value, np.generic):
        return _json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return str(value)


def _expression(source):
    return ast.dump(ast.parse(source).body[0], include_attributes=False)


def _instrumented_function(loader, capture):
    """Insert read-only captures into this exact supported loader algorithm."""
    method = getattr(loader.loadRun, "__func__", None)
    if method is None:
        raise ValueError("Dark audit requires the SST1RSoXSDB loadRun method")
    source = inspect.getsource(method)
    # The installed method contains multiline strings that cannot safely be
    # dedented in isolation. Extract its node from the complete valid module.
    module_tree = ast.parse(inspect.getsource(inspect.getmodule(method)))
    candidates = [n for n in ast.walk(module_tree) if isinstance(n, ast.FunctionDef)
                  and n.name == 'loadRun' and n.lineno == method.__code__.co_firstlineno]
    if len(candidates) != 1:
        raise ValueError("Cannot identify the installed loadRun source")
    function = deepcopy(candidates[0])
    tree = ast.Module(body=[function], type_ignores=[])
    if not isinstance(function, ast.FunctionDef) or function.name != "loadRun":
        raise ValueError("Unsupported dark-audit loader source")
    expected_mean = _expression('if len(data.shape) > 3:\n    data = data.mean("dim_0", keepdims=True)')
    expected_cast = _expression('data = data.astype(int)')
    means = [n for n in function.body if ast.dump(n, include_attributes=False) == expected_mean]
    casts = [n for n in function.body if ast.dump(n, include_attributes=False) == expected_cast]
    expected_projection = ast.dump(ast.parse(
        'data.sum("dim_0").rename({"dim_1": "pix_y", "dim_2": "pix_x"})'
        '.rename({"time": "system"}).assign_coords(mindex_coords)', mode='eval').body,
        include_attributes=False)
    projections = [n for n in ast.walk(function) if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'retxr' for t in n.targets)
                   and ast.dump(n.value, include_attributes=False) == expected_projection]
    loops = [n for n in ast.walk(function) if isinstance(n, ast.For)
             and ast.dump(n, include_attributes=False) == _expression(
                 'for n, time in enumerate(dark.time):\n    darkframe[(data.time - time) > 0] = int(n)')]
    subtracts = [n for n in ast.walk(function) if isinstance(n, ast.FunctionDef) and n.name == 'subtract_dark']
    expected_return = _expression('return img + pedestal - darks[int(img.dark_id.values)]')
    if (len(means), len(casts), len(projections), len(loops), len(subtracts)) != (1, 1, 1, 1, 1):
        raise ValueError("The installed loader's dark/frame algorithm changed; update the audit adapter before loading")
    subtract = subtracts[0]
    if len(subtract.body) != 1 or ast.dump(subtract.body[0], include_attributes=False) != expected_return:
        raise ValueError("Unknown subtract_dark implementation; no audit or workup was loaded")
    # Capture after retrieval but before the loader's mean/cast. Added frame
    # coordinates survive the loader's own grouping and final-row handling.
    function.body.insert(function.body.index(means[0]), ast.parse('data = _capture_raw(data)').body[0])
    subtract.body[0] = ast.parse('return _capture_subtract(img, pedestal, darks)').body[0]
    ast.fix_missing_locations(tree)
    namespace = dict(method.__globals__)
    namespace.update(_capture_raw=capture.raw, _capture_subtract=capture.subtract)
    exec(compile(tree, inspect.getsourcefile(method) or '<SST1 dark audit>', 'exec'), namespace)
    capture.loader_source = source
    return namespace['loadRun']


def prepare_dark_frames(array):
    """Use the same native dark shape convention as the workup dark loader."""
    darks = array.squeeze().load()
    if darks.ndim not in (2, 3):
        raise ValueError(f"Unexpected dark-frame shape: {darks.shape}; subframe axes must be singleton")
    spatial = darks.dims[-2:]
    rename = {spatial[0]: 'pix_y', spatial[1]: 'pix_x'}
    if darks.ndim == 3 and darks.dims[0] != 'time':
        rename[darks.dims[0]] = 'time'
    darks = darks.rename(rename)
    if darks.ndim == 2:
        darks = darks.expand_dims('time')
    return darks


def _project(array):
    if 'dim_0' not in array.dims or array.sizes.get('time') != 1:
        raise ValueError("Unsupported per-image dark dimensions; expected time=1 and dim_0")
    return array.sum('dim_0').rename({'dim_1': 'pix_y', 'dim_2': 'pix_x'}).isel(time=0, drop=True)


def frame_table(data):
    """Create frame coordinates without conflicting MultiIndex levels."""
    dim = data.energy.dims[0]
    index = data.indexes.get(dim)
    coords = (xr.Coordinates.from_pandas_multiindex(index, dim) if isinstance(index, pd.MultiIndex)
              else {dim: data[dim]})
    table = xr.Dataset(coords=coords)
    if 'energy' not in table.coords:
        table = table.assign_coords(energy=(dim, data.energy.values))
    return table


class _Capture:
    def __init__(self):
        self.operations = {}
        self.dark_source = None

    def raw(self, data):
        if not isinstance(data, xr.DataArray) or 'time' not in data.dims:
            raise ValueError("Dark audit needs native primary images with a time dimension")
        times = np.asarray(data.time.values, dtype=float)
        if times.ndim != 1 or not times.size or not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
            raise ValueError("Primary image timestamps must be finite, unique and increasing")
        if SOURCE_INDEX in data.coords or SOURCE_TIME in data.coords:
            raise ValueError("Primary images already contain reserved dark-audit coordinates")
        self.input_dtype = str(data.dtype)
        self.input_shape = list(data.shape)
        self.input_dims = list(data.dims)
        self.input_subframes = int(data.sizes.get('dim_0', 1))
        self.primary_times = times.copy()
        self.primary_attrs = _json(data.attrs)
        return data.assign_coords({SOURCE_INDEX: ('time', np.arange(len(times))),
                                   SOURCE_TIME: ('time', times)})

    def subtract(self, img, pedestal, darks):
        # This is precisely the installed nested function's selection/formula.
        # Its inputs are captured BEFORE constructing the subtraction result.
        dark_id = float(img.dark_id.values.item())
        if not np.isfinite(dark_id) or not dark_id.is_integer() or not 0 <= dark_id < darks.sizes['time']:
            raise ValueError("The loader selected no valid dark frame preceding this image")
        dark_id = int(dark_id)
        selected_dark = darks[dark_id]
        if self.dark_source is None:
            self.dark_source = darks.copy(deep=True)
            self.dark_times = np.asarray(darks.time.values, dtype=float)
            if not np.isfinite(self.dark_times).all():
                raise ValueError("Dark timestamps must be finite")
            # Match the preexisting dark-loading policy; do not silently
            # aggregate additional dark-exposure axes.
            self.normal_dark = prepare_dark_frames(self.dark_source)
        source_id = int(img[SOURCE_INDEX].values.item())
        image_time = float(img[SOURCE_TIME].values.item())
        if self.dark_times[dark_id] >= image_time:
            raise ValueError("The selected dark does not precede its image")
        if source_id in self.operations:
            raise ValueError("The loader subtracted a dark twice from the same primary frame")
        for dim in ('dim_1', 'dim_2'):
            if img.sizes[dim] != selected_dark.sizes[dim]:
                raise ValueError("Selected dark and primary detector sizes differ")
            if dim in img.coords and dim in selected_dark.coords and not np.array_equal(img[dim], selected_dark[dim]):
                raise ValueError("Selected dark and primary detector coordinates differ")
        before, applied = xr.broadcast(img, selected_dark)
        sum_count = int(before.sizes['dim_0'])
        expected_applied = self.normal_dark.isel(time=dark_id).transpose('pix_y', 'pix_x').values * sum_count
        np.testing.assert_allclose(_project(applied).values, expected_applied, rtol=RTOL, atol=ATOL)
        self.operations[source_id] = {
            'before': _project(before),
            'dark_frame_index': dark_id,
            'image_timestamp': image_time,
            'dark_timestamp': float(self.dark_times[dark_id]),
            'effective_sum_count': sum_count,
            'pedestal_per_pixel': float(pedestal) * sum_count,
        }
        return img + pedestal - selected_dark


def _detector_metadata(run, detector):
    """Capture only small, relevant metadata fields; never credentials."""
    output = {}
    hints = ('exposure', 'acquire_time', 'gain', 'temperature', 'readout',
             'binning', 'saturated', 'under_exposed', 'num_images', 'tiff_time_stamp')
    for stream in ('primary', 'dark', 'baseline'):
        fields = {}
        try:
            node = run[stream]['data']
            keys = list(node.keys())
        except (KeyError, TypeError, AttributeError):
            output[stream] = {'status': 'unavailable', 'fields': {}}
            continue
        for key in keys:
            name = str(key)
            lower = name.casefold()
            relevant = (any(h in lower for h in hints)
                        and (name.startswith(detector) or lower == 'exposure'
                             or 'shutter opening time' in lower))
            if not relevant or 'image' == lower.rsplit('_', 1)[-1]:
                continue
            try:
                value = node[key]
                if hasattr(value, 'read'):
                    value = value.read()
                array = np.asarray(value)
                if array.size > 100000:
                    fields[name] = {'status': 'not captured: unexpectedly large metadata field'}
                    continue
                fields[name] = {'status': 'recorded', 'values': _json(array),
                                'dims': list(getattr(value, 'dims', [])),
                                'coordinates': {str(k): _json(v.values) for k, v in getattr(value, 'coords', {}).items()},
                                'units': _json(getattr(value, 'attrs', {}).get('units'))}
            except Exception as error:
                # Metadata gaps never become fabricated measurements.
                fields[name] = {'status': 'unavailable', 'reason': type(error).__name__}
        output[stream] = {'status': 'recorded' if fields else 'no matching metadata fields', 'fields': fields}
    return output


def load_run_with_dark_audit(loader, scan_id, **kwargs):
    """Run the existing loader once, recording actual raw/dark operands."""
    if getattr(loader, 'dark_subtract', None) is not True:
        raise ValueError("Dark audit requires loader.dark_subtract=True")
    if getattr(loader, 'corr_mode', None) != 'none':
        raise ValueError("Dark audit currently requires corr_mode='none'; no implicit intensity rescaling")
    pedestal = getattr(loader, 'dark_pedestal', None)
    if isinstance(pedestal, (bool, np.bool_)) or pedestal is None or not np.isfinite(float(pedestal)):
        raise ValueError("The dark pedestal must be finite")
    capture = _Capture()
    function = _instrumented_function(loader, capture)
    try:
        source = function(loader, int(scan_id), **kwargs)
    finally:
        # Break the private function/globals cycle so captured image operands
        # cannot linger until a later garbage-collection pass.
        for name in ('_capture_raw', '_capture_subtract', 'loadRun'):
            function.__globals__.pop(name, None)
    if not isinstance(source, xr.DataArray) or SOURCE_INDEX not in source.coords or capture.dark_source is None:
        raise ValueError("The loader returned no auditable detector images")
    frame_dim = source.energy.dims[0]
    indices = np.asarray(source[SOURCE_INDEX].values, dtype=int)
    if len(set(indices)) != len(indices) or not set(indices) <= set(capture.operations):
        raise ValueError("Loaded images do not match their captured primary frames")
    operations = [capture.operations[int(i)] for i in indices]
    before_values = np.stack([op['before'].transpose('pix_y', 'pix_x').values for op in operations])
    for op in operations:
        op.pop('before')
    capture.operations.clear()
    before = source.copy(data=before_values).rename('data_before_dark')
    before.attrs = {**deepcopy(source.attrs), 'processing_stage': 'before_dark_subtraction',
                    'dark_subtraction_applied': False,
                    'frame_representation': 'actual loader operands projected with its final dim_0 sum; not untouched subexposures'}
    dark_frames = prepare_dark_frames(capture.dark_source)
    # Native pixel indices are renamed by the ordinary dark loader; assign
    # explicit detector coordinates so exact alignment is checkable on reopen.
    dark_frames = dark_frames.assign_coords(pix_y=source.pix_y, pix_x=source.pix_x)
    table = frame_table(source)
    for name in ('dark_frame_index', 'image_timestamp', 'dark_timestamp', 'effective_sum_count', 'pedestal_per_pixel'):
        table[name] = (frame_dim, [op[name] for op in operations])
    table[SOURCE_INDEX] = (frame_dim, indices)
    table['dark_age_seconds'] = table.image_timestamp - table.dark_timestamp
    table['input_subframe_count'] = (frame_dim, np.full(len(indices), capture.input_subframes, dtype=int))
    for name in ('image_timestamp', 'dark_timestamp'):
        table[name].attrs.update(units='s', time_reference='1970-01-01T00:00:00Z', timestamp_convention='Unix timestamp, UTC')
    table['dark_age_seconds'].attrs['units'] = 's'
    table['pedestal_per_pixel'].attrs['units'] = 'detector count in the exported frame representation'
    run = loader.c[int(scan_id)]
    try:
        package_version = version('PyHyperScattering')
    except PackageNotFoundError:
        package_version = None
    detector = str(source.attrs.get('detector', 'Wide Angle CCD Detector'))
    provenance = {
        'source_scan_id': int(scan_id), 'source_run_uid': _json(getattr(run, 'start', {}).get('uid')),
        'detector': detector, 'dark_stream': 'dark', 'dark_array_order': 'source order, not time-sorted',
        'selection_rule': 'last dark in source-array order whose timestamp is strictly earlier than the image',
        'dark_subtract': True, 'dark_pedestal': float(pedestal), 'corr_mode': 'none',
        'exposure_offset_setting': _json(getattr(loader, 'exposure_offset', None)),
        'exposure_scaling_applied': False, 'loader_class': f'{type(loader).__module__}.{type(loader).__qualname__}',
        'loader_version': package_version,
        'load_run_source_sha256': hashlib.sha256(capture.loader_source.encode()).hexdigest(),
        'input_dtype': capture.input_dtype, 'input_dimensions': capture.input_dims, 'input_shape': capture.input_shape,
        'input_subframe_policy': 'mean(dim_0, keepdims=True) when primary array has more than three dimensions',
        'numeric_conversion': 'astype(int) after subframe mean, before dark subtraction',
        'output_combination': 'sum(dim_0) after dark subtraction',
        'primary_frame_count': len(capture.primary_times), 'loaded_frame_count': len(indices),
        'omitted_source_frame_indices': sorted(set(range(len(capture.primary_times))) - set(indices)),
        'loaded_exposure_metadata': _json(source.attrs.get('exposure')),
        'loaded_exposure_metadata_note': 'loader-reported metadata; inspect stream fields for original acquisition exposure',
        'primary_array_metadata': capture.primary_attrs, 'dark_array_metadata': _json(capture.dark_source.attrs),
        'detector_operating_metadata': _detector_metadata(run, detector),
        'comparison_scope': 'bookkeeping only; does not establish physical dark appropriateness',
    }
    table.attrs = {'provenance': provenance, 'description': 'Actual per-image dark selection and subtraction operation'}
    source.attrs = {**source.attrs, 'processing_stage': 'after_dark_subtraction', 'dark_subtraction_applied': True}
    record = {'data': source, 'data_before_dark': before, 'darks': dark_frames, 'dark_subtraction': table}
    validate_dark_subtraction(record)
    return source, record


def applied_dark(record, frame_index=None):
    """Reconstruct the applied contribution from the saved dark stack/mapping."""
    data, table, darks = record['data'], record['dark_subtraction'], record['darks']
    if frame_index is not None:
        dim = data.energy.dims[0]
        data = data.isel({dim: slice(frame_index, frame_index + 1)})
        table = table.isel({dim: slice(frame_index, frame_index + 1)})
    indices = np.asarray(table.dark_frame_index.values)
    weights = np.asarray(table.effective_sum_count.values)
    if indices.dtype.kind not in 'iu' or np.any(indices < 0) or np.any(indices >= darks.sizes['time']):
        raise ValueError("Invalid saved dark-frame selection")
    if weights.dtype.kind not in 'iu' or np.any(weights < 1):
        raise ValueError("Invalid saved dark-frame combination weights")
    values = np.stack([darks.isel(time=int(i)).transpose('pix_y', 'pix_x').values * int(w)
                       for i, w in zip(indices, weights)])
    return data.copy(data=values).rename('dark_applied')


def validate_dark_subtraction(record):
    """Verify current arrays against the actual mapping; also used before save."""
    required = ('data_before_dark', 'dark_subtraction', 'darks')
    if any(key not in record for key in required):
        raise ValueError("Dark audit missing: rerun the audit-enabled scan-loading cell; do not infer it from clean")
    data, before, table, darks = (record[key] for key in ('data', 'data_before_dark', 'dark_subtraction', 'darks'))
    if not isinstance(table, xr.Dataset) or not isinstance(before, xr.DataArray):
        raise TypeError("Invalid dark-audit arrays")
    frame_dim = data.energy.dims[0]
    if before.dims != data.dims or before.shape != data.shape or table.sizes.get(frame_dim) != data.sizes[frame_dim]:
        raise ValueError("Dark audit is for another image stack")
    for coordinate in (frame_dim, 'energy', 'pix_y', 'pix_x'):
        if not np.array_equal(data[coordinate], before[coordinate]):
            raise ValueError(f"Dark audit has different {coordinate} coordinates")
    for coordinate in (frame_dim, 'energy'):
        if not np.array_equal(data[coordinate], table[coordinate]):
            raise ValueError(f"Dark mapping has different {coordinate} coordinates")
    for coordinate in ('pix_y', 'pix_x'):
        if not np.array_equal(data[coordinate], darks[coordinate]):
            raise ValueError(f"Dark stack has different {coordinate} coordinates")
    if 'dark_id' not in data.coords or not np.array_equal(data.dark_id, table.dark_frame_index):
        raise ValueError("Saved mapping differs from the loader's actual dark_id coordinate")
    if SOURCE_INDEX not in data.coords or not np.array_equal(data[SOURCE_INDEX], table[SOURCE_INDEX]):
        raise ValueError("Dark mapping has different primary-frame identities")
    indices = np.asarray(table.dark_frame_index.values)
    if indices.dtype.kind not in 'iu' or np.any(indices < 0) or np.any(indices >= darks.sizes['time']):
        raise ValueError("Invalid dark indices")
    if not np.array_equal(darks.time.values[indices], table.dark_timestamp.values):
        raise ValueError("Saved dark timestamps do not match the actual dark stack")
    if SOURCE_TIME not in data.coords or not np.array_equal(data[SOURCE_TIME], table.image_timestamp):
        raise ValueError("Saved image timestamps do not match the loaded images")
    provenance = table.attrs.get('provenance', {})
    if provenance.get('dark_subtract') is not True or provenance.get('corr_mode') != 'none':
        raise ValueError("Unsupported or missing dark-operation provenance")
    maxima, rms_values, counts = [], [], []
    for i in range(data.sizes[frame_dim]):
        expected = data.isel({frame_dim: i}).transpose('pix_y', 'pix_x').values
        initial = before.isel({frame_dim: i}).transpose('pix_y', 'pix_x').values
        dark = applied_dark(record, frame_index=i).isel({frame_dim: 0}).transpose('pix_y', 'pix_x').values
        actual = initial + float(table.pedestal_per_pixel.isel({frame_dim: i})) - dark
        if not np.array_equal(np.isfinite(actual), np.isfinite(expected)) or not np.array_equal(np.isnan(actual), np.isnan(expected)):
            raise ValueError("Dark reconstruction changed the nonfinite pixel pattern")
        finite = np.isfinite(expected)
        if not finite.any() or not np.allclose(actual, expected, rtol=RTOL, atol=ATOL, equal_nan=True):
            raise ValueError(f"Dark reconstruction mismatch at frame {i}: before + pedestal - applied dark does not equal loaded data")
        residual = actual[finite].astype(float) - expected[finite].astype(float)
        maxima.append(float(np.max(abs(residual))))
        rms_values.append(float(np.sqrt(np.mean(residual**2))))
        counts.append(int(np.sum(finite)))
    table['reconstruction_max_abs_error'] = (frame_dim, maxima)
    table['reconstruction_rms_error'] = (frame_dim, rms_values)
    table['reconstruction_finite_pixel_count'] = (frame_dim, counts)
    table.attrs.update(reconstruction_passed=True, absolute_tolerance=ATOL, relative_tolerance=RTOL)
    return table


def plot_dark_subtraction_review(scans, processing, upper_percentile=99):
    """Signed, linear-scale comparison of the exact recorded operands."""
    import matplotlib.pyplot as plt
    from rsoxs_unified_workup.figures import show_named_figure
    from rsoxs_unified_workup.plotting import review_energy_indices
    if isinstance(upper_percentile, bool) or not 0 < float(upper_percentile) <= 100:
        raise ValueError("The display percentile must lie in (0, 100]")
    for pol, record in scans.items():
        table = validate_dark_subtraction(record)
        data = record['data']
        dim = data.energy.dims[0]
        for i in review_energy_indices(record, processing, data.energy.values, report_selection=False):
            before = record['data_before_dark'].isel({dim: i})
            after = data.isel({dim: i})
            selected_dark = applied_dark(record, frame_index=i).isel({dim: 0})
            residual = before + float(table.pedestal_per_pixel.isel({dim: i})) - selected_dark - after
            limit = float(np.nanpercentile(abs(after.values), upper_percentile)) or 1.
            error_limit = max(float(np.nanmax(abs(residual.values))), ATOL)
            gray_values = np.concatenate((before.values.ravel(), selected_dark.values.ravel()))
            gray_lo, gray_hi = np.nanpercentile(gray_values, [100-float(upper_percentile), float(upper_percentile)])
            if not gray_lo < gray_hi:
                gray_hi = gray_lo + 1.
            with plt.style.context('dark_background'):
                fig, axes = plt.subplots(1, 4, figsize=(20, 5), constrained_layout=True)
                panels = ((before, 'Before dark subtraction', 'gray', None),
                          (selected_dark, 'Applied dark contribution', 'gray', None),
                          (after, 'After dark subtraction (signed)', 'coolwarm', limit),
                          (residual, 'Reconstruction residual', 'coolwarm', error_limit))
                for ax, (array, title, cmap, symmetric) in zip(axes, panels):
                    if symmetric is None:
                        lo, hi = gray_lo, gray_hi
                    else:
                        lo, hi = -symmetric, symmetric
                    image = ax.pcolormesh(array.pix_x, array.pix_y, array.transpose('pix_y', 'pix_x'),
                                         shading='auto', cmap=cmap, vmin=lo, vmax=hi)
                    ax.set(title=title, xlabel='Pixel x', ylabel='Pixel y', aspect='equal')
                    fig.colorbar(image, ax=ax, label='Detector counts', shrink=.8)
                fig.suptitle(f"Scan {record['scan_id']}; pol={pol:g}°; E={float(data.energy.values[i]):g} eV\n"
                             f"Actual dark frame {int(table.dark_frame_index.isel({dim: i}))}; "
                             f"age={float(table.dark_age_seconds.isel({dim: i})):g} s; "
                             f"max reconstruction error={float(table.reconstruction_max_abs_error.isel({dim: i})):g}\n"
                             "Bookkeeping check only—not validation of physical dark accuracy")
                show_named_figure(fig, 'dark-subtraction-operands-and-reconstruction-review')
                plt.close(fig)
