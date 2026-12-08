"""Small exhaustive swap checks for the PAM implementation."""

import unittest

import numpy as np
from scipy.spatial.distance import cdist

from pam import pam_grid, swap_delta


class PamChecks(unittest.TestCase):
    def test_fast_swap_delta_matches_all_naive_replacements(self):
        x = np.random.default_rng(753).normal(size=(17, 4))
        x[2] = x[1]
        d = cdist(x, x)
        for initial in ([1], [1, 2], [1, 4, 13]):
            centers = np.array(initial)
            choices, observed = swap_delta(d, centers)
            original = d[:, centers].min(axis=1).sum()
            for position in range(len(centers)):
                for j, candidate in enumerate(choices):
                    trial = centers.copy()
                    trial[position] = candidate
                    expected = d[:, trial].min(axis=1).sum() - original
                    self.assertAlmostEqual(observed[position, j], expected, places=11)

    def test_pam_monotonic_and_local_optimum(self):
        x = np.random.default_rng(431).dirichlet(np.ones(5), size=37)
        d = cdist(x, x, metric="jensenshannon")
        for k, (centers, trace, status) in pam_grid(d, [1, 2, 3, 6]).items():
            self.assertEqual(len(np.unique(centers)), k)
            self.assertEqual(status, "converged")
            self.assertTrue(np.all(np.diff(trace) <= 1e-10))
            self.assertGreaterEqual(swap_delta(d, centers)[1].min(), -1e-10)


if __name__ == "__main__":
    unittest.main()
