"""Single-window normalization-factor review."""
import matplotlib.pyplot as plt
from rsoxs_unified_workup.figures import show_named_figure
from rsoxs_unified_workup.ring_window import validate_window

def plot_window_normalization(scans, processing):
    from rsoxs_unified_workup.plotting import review_energy_indices
    first = next(iter(scans.values()))
    energies = first['normalization']['ring_mean'].energy.values
    start, end = validate_window(processing)
    for index in review_energy_indices(first, processing, energies):
        energy = float(energies[index])
        with plt.style.context('dark_background'):
            fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
            for pol, record in scans.items():
                mean = record['normalization']['ring_mean'].sel(energy=energy)
                ax.plot(mean.q, mean.where(mean > 0), label=f'pol={pol}°; scan {record["scan_id"]}')
            ax.set(xlabel='q (Å⁻¹)', ylabel='Mean intensity', yscale='log',
                   title=f'Normalization denominator; χ={start:g}°–{end:g}°\n{energy:g} eV')
            ax.legend()
            show_named_figure(fig, 'ring-normalization-review')
            plt.close(fig)
