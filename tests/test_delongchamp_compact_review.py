"""Compact pair reviews preserve recorded selections and measured A traces."""
import copy
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from rsoxs_unified_workup import delongchamp, plotting
from test_delongchamp_overlays import detector_fixture


class CompactReviewTests(unittest.TestCase):
    def test_shorter_figures_and_polarization_legends_for_both_pairs(self):
        self.addCleanup(plt.close, 'all')
        product = detector_fixture((0, 90, 45, 135))
        results = delongchamp.calculate_delongchamp_anisotropy(
            product['configuration'], product['scans'], overlay_energy_ev=284.8,
        )
        before = copy.deepcopy(results)
        figures = []
        with patch.object(plotting, 'show_named_figure',
                          side_effect=lambda fig, name: figures.append(fig)):
            plotting.plot_delongchamp_review(
                results, scans=product['scans'], energy_markers_ev=[284.8, 286.],
                energy_range_ev=(282., 292.), anisotropy_limit=.05,
            )
        self.assertEqual(len(figures), 2)
        for fig, (pair_id, result) in zip(figures, results.items()):
            np.testing.assert_allclose(fig.get_size_inches(), (21., 5.5))
            first, second, map_ax, trace_ax = fig.axes[:4]
            np.testing.assert_allclose(first.get_subplotspec().get_gridspec().get_width_ratios(),
                                       (.65, 1.3, 1.3))
            # Force the final layout, not just the GridSpec allocation.
            fig.canvas.draw()
            for ax, source in zip((first, second), result.attrs['source_provenance']):
                pol = source['polarization_deg']
                self.assertIn(f'pol={pol:g}°', ax.get_title())
                labels = [text.get_text() for text in ax.get_legend().get_texts()]
                self.assertEqual(labels, [result.attrs['v_wedge_label'],
                                          result.attrs['h_wedge_label'],
                                          f'$E$ pol={pol:g}°'])
                self.assertEqual(ax.get_legend()._loc, 4)  # Matplotlib lower right.
                self.assertFalse(any('q cap=' in text.get_text() or 'halfwidth=' in text.get_text()
                                     for text in ax.texts))
                self.assertFalse(any('χ=' in text or 'chi=' in text for text in labels))
                self.assertEqual(ax.get_legend().legend_handles[-1].get_color(), 'yellow')
                self.assertLess(ax.get_position().height, map_ax.get_position().height / 2)
                for image, axis in zip(ax.images[1:], ('h', 'v')):
                    np.testing.assert_array_equal(image.get_array()[..., 3] > 0,
                        result[f'detector_{axis}_selection'].sel(polarization=pol))
            self.assertEqual(map_ax.collections[0].get_clim(), (-.05, .05))
            self.assertEqual(map_ax.get_ylim(), (282., 292.))
            for line, energy in zip(trace_ax.lines, (284.8, 286.)):
                np.testing.assert_allclose(line.get_ydata(), result.anisotropy.sel(energy=energy), equal_nan=True)
            xr.testing.assert_identical(result, before[pair_id])


if __name__ == '__main__':
    unittest.main()
