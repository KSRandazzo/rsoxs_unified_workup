"""Configured azimuthal windows and flat single-normalization result APIs.

The numerical implementations retain their mode iterator for reading/testing
legacy two-mode products. New workups iterate ONE internal ring entry and
expose no normalization-mode dictionary or exported dimension.
"""
from contextvars import ContextVar
from functools import wraps
from inspect import signature
import numpy as np
import xarray as xr

_ACTIVE = ContextVar('configured_ring_window', default=False)
LEGACY_MODES = {'full_ring', 'half_ring'}

def configured(processing):
    settings = processing.get('normalization', {})
    return 'chi_start_degrees' in settings or 'chi_end_degrees' in settings

def validate_window(processing):
    settings = processing.get('normalization', {})
    try:
        start, end = settings['chi_start_degrees'], settings['chi_end_degrees']
    except KeyError as error:
        raise ValueError('[normalization] requires chi_start_degrees and chi_end_degrees') from error
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)) for x in (start, end)):
        raise ValueError('Normalization azimuthal bounds must be finite numbers')
    start, end = float(start), float(end)
    width = end - start
    if not np.isfinite([start, end, width]).all() or not any(
            np.isclose(width, allowed, rtol=0, atol=1e-9) for allowed in (180., 360.)):
        raise ValueError('Normalization chi_end_degrees - chi_start_degrees must be exactly 180 or 360 degrees; use unwrapped bounds, e.g. 270 to 450')
    return start, end

def window_metadata(processing):
    start, end = validate_window(processing)
    return {'chi_start_degrees': start, 'chi_end_degrees': end,
            'chi_width_degrees': end - start, 'angular_region': 'configured_ring_window'}

def select_window(data, processing):
    start, end = validate_window(processing)
    # Half-open angular cells: avoid double-counting equivalent endpoints.
    # Full 360 includes every native chi bin exactly once.
    chi = np.asarray(data.chi.values, dtype=float)
    if not np.isfinite(chi).all():
        raise ValueError('Normalization chi grid must be finite')
    if np.isclose(end - start, 360., rtol=0, atol=1e-9):
        selected = data
    else:
        selected = data.isel(chi=np.flatnonzero(((chi - start) % 360.) < 180.))
    if selected.sizes['chi'] == 0:
        raise ValueError('No native chi bins inside configured normalization window')
    return selected

def active():
    return _ACTIVE.get()

def modes():
    return ('ring',) if active() else ('full_ring', 'half_ring')

def flat_results(value):
    return isinstance(value, dict) and bool(value) and not set(value).issubset(LEGACY_MODES | {'ring'})

def source_window_metadata(value):
    if isinstance(value, (xr.DataArray, xr.Dataset)):
        if all(key in value.attrs for key in ('chi_start_degrees', 'chi_end_degrees')):
            return {key: value.attrs[key] for key in ('chi_start_degrees', 'chi_end_degrees')}
    if isinstance(value, dict):
        for item in value.values():
            metadata = source_window_metadata(item)
            if metadata:
                return metadata
    return None

def _flatten(value, metadata=None):
    if isinstance(value, dict):
        if set(value) == {'ring'}:
            return _flatten(value['ring'], metadata)
        return {key: _flatten(item, metadata) for key, item in value.items()}
    if isinstance(value, (xr.Dataset, xr.DataArray)) and 'normalization_mode' in value.dims:
        if value.sizes['normalization_mode'] != 1 or str(value.normalization_mode.values[0]) != 'ring':
            raise ValueError('Configured-window exports must have only one normalization')
        value = value.isel(normalization_mode=0, drop=True)
    if metadata and isinstance(value, (xr.Dataset, xr.DataArray)):
        value = value.copy(deep=False)
        value.attrs = {**value.attrs, **metadata}
    return value

def single_window_api(*result_arguments, flatten=True):
    """Adapt flat public inputs to one private mode iteration, never two.

    Nested calls stay internal. This preserves the existing scientific checks
    and arithmetic while changing the public container/export schema only.
    """
    def decorate(function):
        sig = signature(function)
        @wraps(function)
        def call(*args, **kwargs):
            if active():
                return function(*args, **kwargs)
            bound = sig.bind(*args, **kwargs)
            settings = bound.arguments.get('processing', {})
            cfg = bound.arguments.get('configuration', {})
            if cfg:
                settings = cfg.get('processing', settings)
            scans = bound.arguments.get('scans', {})
            use_window = configured(settings) or any(
                'ring_normalized' in record.get('normalization', {}) for record in scans.values())
            use_window |= any(flat_results(bound.arguments.get(name)) for name in result_arguments)
            if not use_window:
                return function(*args, **kwargs)
            if settings and configured(settings):
                validate_window(settings)
                if function.__name__ in ('calculate_sector_anisotropies', 'build_pointwise_anisotropy_maps'):
                    for record in scans.values():
                        for key in ('chi_start_degrees', 'chi_end_degrees'):
                            if record.get('normalization', {}).get(key) != float(settings['normalization'][key]):
                                raise ValueError('Stale or missing normalization window; rerun normalization before anisotropy')
            for name in result_arguments:
                value = bound.arguments.get(name)
                if value is not None and 'ring' not in value:
                    if set(value) & LEGACY_MODES:
                        raise ValueError('Old normalization results cannot be mixed with configured-window workups; reprocess first')
                    bound.arguments[name] = {'ring': value}
            if 'normalization_mode' in sig.parameters:
                bound.arguments['normalization_mode'] = 'ring'
            token = _ACTIVE.set(True)
            try:
                result = function(*bound.args, **bound.kwargs)
                metadata = (window_metadata(settings) if configured(settings) and
                            function.__module__.rsplit('.', 1)[-1] in ('anisotropy', 'angular_fit') else None)
                if function.__name__ in ('calculate_global_intensity_ratio', 'average_pointwise_anisotropy',
                                         'average_sector_anisotropy', 'aggregate_anisotropy'):
                    metadata = next((found for name in result_arguments
                                     if (found := source_window_metadata(bound.arguments.get(name)))), metadata)
                return _flatten(result, metadata) if flatten else result
            finally:
                _ACTIVE.reset(token)
        return call
    return decorate
