"""Plot measured ring-normalized intensity versus detector chi, without fitting."""
import numpy as np
import xarray as xr
from .config import get_mask_pairs
from .ring_window import validate_window


def prepare_profiles(configuration, scans, energies_ev, *, q_value=None, q_bins=None):
    """Select one energy and mean over a complete centered native q window."""
    start, end = validate_window(configuration['processing'])
    fit = configuration['processing'].get('angular_anisotropy_fit', {})
    q_value = fit.get('q_value') if q_value is None else q_value
    q_bins = fit.get('q_bins', 1) if q_bins is None else q_bins
    if isinstance(q_value, (bool, np.bool_)) or not isinstance(q_value, (int,float,np.integer,np.floating)) or not np.isfinite(q_value) or q_value <= 0:
        raise ValueError('q_value must be positive and finite')
    if isinstance(q_bins, (bool,np.bool_)) or not isinstance(q_bins, (int,np.integer)) or q_bins < 1 or q_bins % 2 != 1:
        raise ValueError('q_bins must be a positive odd integer')
    energies = []
    for energy in energies_ev:
        if isinstance(energy, (bool,np.bool_)) or not isinstance(energy,(int,float,np.integer,np.floating)) or not np.isfinite(energy) or energy <= 0:
            raise ValueError('Review energies must be positive finite numbers')
        if float(energy) not in energies:
            energies.append(float(energy))
    if not energies:
        raise ValueError('Select at least one review energy')
    results = {}
    for pair_id, pols in get_mask_pairs(configuration).items():
        sources, caps = [], []
        for pol in pols:
            record = scans[pol]
            normalized = record.get('normalization', {})
            if (normalized.get('chi_start_degrees'), normalized.get('chi_end_degrees')) != (start,end):
                raise ValueError(f'{pair_id}: normalization is stale; rerun normalization')
            values = normalized.get('ring_normalized')
            if not isinstance(values,xr.DataArray) or set(values.dims) != {'energy','chi','q'}:
                raise ValueError('Expected normalization.ring_normalized with energy, chi, q dimensions')
            values = values.transpose('energy','chi','q')
            if not np.issubdtype(values.dtype,np.number) or np.iscomplexobj(values):
                raise ValueError('Normalized intensity must be real numeric data')
            for dim in values.dims:
                coordinate = np.asarray(values[dim].values,dtype=float)
                if not coordinate.size or not np.isfinite(coordinate).all() or np.unique(coordinate).size != coordinate.size:
                    raise ValueError(f'{dim} coordinates must be nonempty, finite and unique')
            if not (np.diff(values.q.values)>0).all():
                raise ValueError('q coordinates must be strictly increasing')
            cap=record['integration']['q_cap']
            if not isinstance(cap,xr.DataArray) or cap.dims!=('energy',) or not np.array_equal(cap.energy,values.energy):
                raise ValueError('q_cap must use the normalized intensity energy grid')
            if not np.isfinite(cap.values).all() or (cap.values < 0).any():
                raise ValueError('q_cap must be finite and nonnegative')
            sources.append(values); caps.append(cap)
        for dim in ('energy','q'):
            if not np.array_equal(sources[0][dim].values,sources[1][dim].values):
                raise ValueError(f'{pair_id}: acquisitions need matching native {dim} grids; no interpolation')
        q = np.asarray(sources[0].q.values,dtype=float)
        if not q[0] <= q_value <= q[-1]:
            raise ValueError(f'{pair_id}: q_value lies outside the native q grid')
        center = int(np.argmin(abs(q-q_value)))
        first, stop = center-int(q_bins)//2, center+int(q_bins)//2+1
        if first < 0 or stop > q.size:
            raise ValueError(f'{pair_id}: q window crosses the grid edge; lower q_bins or move q_value')
        selected_q = q[first:stop]
        entries = []
        grid = np.asarray(sources[0].energy.values,dtype=float)
        for energy in energies:
            if not grid.min() <= energy <= grid.max():
                raise ValueError(f'{pair_id}: {energy:g} eV is outside the measured energy grid')
            index = int(np.argmin(abs(grid-energy)))
            cap = min(float(values.isel(energy=index)) for values in caps)
            entry = dict(requested_energy_ev=energy, selected_energy_ev=float(grid[index]),
                         selected_q=float(q[center]), selected_q_values=selected_q.tolist(),
                         q_bins=int(q_bins), pair_q_cap=cap, profiles={}, status='plotted')
            if selected_q[-1] > cap:
                entry.update(status='not_available',reason='centered q window exceeds the pair q cap')
            else:
                for pol,values in zip(pols,sources):
                    patch=values.isel(energy=index,q=slice(first,stop))
                    # Match periodic-fit averaging: an incomplete q window stays NaN.
                    profile=patch.where(np.isfinite(patch)).mean('q',skipna=False).sortby('chi')
                    profile.name='q_averaged_ring_normalized_intensity'
                    entry['profiles'][pol]=profile
            entries.append(entry)
        results[pair_id]=entries
    return results


def plot_normalized_intensity_chi(configuration, scans, energies_ev, *, q_value=None, q_bins=None,
                                  ncols=3, chi_limits=None, intensity_limits=None):
    """One named figure per pair, one energy per subplot; shared trace y limits."""
    import matplotlib.pyplot as plt
    from .figures import show_named_figure
    if isinstance(ncols,bool) or not isinstance(ncols,int) or ncols < 1:
        raise ValueError('ncols must be a positive integer')
    for limits in (chi_limits,intensity_limits):
        if limits is not None and (len(limits)!=2 or not np.isfinite(limits).all() or not limits[0] < limits[1]):
            raise ValueError('Axis limits must be two finite increasing numbers')
    results=prepare_profiles(configuration,scans,energies_ev,q_value=q_value,q_bins=q_bins)
    start,end=validate_window(configuration['processing'])
    for pair_id,entries in results.items():
        cols=min(ncols,len(entries)); rows=(len(entries)+cols-1)//cols
        with plt.style.context('dark_background'):
            fig,axes=plt.subplots(rows,cols,figsize=(6*cols,4.5*rows),squeeze=False,
                                  sharex=True,sharey=True,constrained_layout=True)
            for ax,entry in zip(axes.flat,entries):
                actual,requested=entry['selected_energy_ev'],entry['requested_energy_ev']
                energy_label=f'{actual:g} eV'
                if not np.isclose(actual,requested,rtol=0,atol=1e-6):
                    energy_label+=f' (requested {requested:g})'
                    print(f'{pair_id}: {requested:g} eV → measured {actual:g} eV')
                qvalues=entry['selected_q_values']
                ax.set(title=f'{energy_label}\nq={qvalues[0]:g}–{qvalues[-1]:g} Å⁻¹; n={entry["q_bins"]}',
                       xlabel='Detector χ (degrees)',ylabel='Ring-normalized intensity (q mean)')
                if entry['status']=='not_available':
                    ax.text(.5,.5,entry['reason'],transform=ax.transAxes,ha='center',va='center',wrap=True)
                    print(f'{pair_id}: {energy_label} not plotted — {entry["reason"]}')
                else:
                    for pol,profile in entry['profiles'].items():
                        ax.plot(profile.chi,profile,linewidth=1.5,label=f'pol={pol:g}°')
                        if not np.isfinite(profile.values).any():
                            print(f'{pair_id}: {energy_label}, pol={pol:g}° has no complete finite q windows')
                    ax.axhline(1,color='gray',linestyle=':',linewidth=.8)
                    ax.legend(fontsize=9)
                if chi_limits is not None: ax.set_xlim(*chi_limits)
                if intensity_limits is not None: ax.set_ylim(*intensity_limits)
            for ax in list(axes.flat)[len(entries):]: ax.set_visible(False)
            fig.suptitle(f'{pair_id}\nMeasured normalized intensity versus detector χ; normalization χ={start:g}°–{end:g}°')
            show_named_figure(fig,f'ring-normalized-intensity-vs-chi-{pair_id}')
            plt.close(fig)
    return results
