"""Independent constrained-optimization and component-alignment witnesses."""

import unittest

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from compare import alignment, concordance, representation_agreement
from mixtures import common_mixture


class MixtureChecks(unittest.TestCase):
    def test_common_weights_against_independent_slsqp(self):
        rng = np.random.default_rng(9245)
        basis = rng.dirichlet(np.full(12, .42), size=6)
        basis[-1] = basis[-2]
        x = rng.dirichlet(np.full(12, .37), size=24)
        fit, error, proof = common_mixture(csr_matrix(x), basis)
        self.assertEqual(proof["simplex_unverified_rows"], 0)
        for sample, observed in zip(x, error, strict=True):
            reference = minimize(lambda a: np.sum((a @ basis - sample) ** 2), np.ones(len(basis)) / len(basis),
                                 method="SLSQP", constraints=[{"type": "eq", "fun": lambda a: a.sum() - 1.}],
                                 bounds=[(0., 1.)] * len(basis), options={"ftol": 1e-13, "maxiter": 500})
            self.assertTrue(reference.success)
            self.assertAlmostEqual(reference.fun, observed, places=9)
        np.testing.assert_allclose(fit.sum(axis=1), 1.)

    def test_known_mixtures_and_invalid_zero_component(self):
        basis = np.vstack((np.eye(3), np.zeros(3)))
        target = np.array([[.87, .10, .03], [0., 1., 0.], [.5, .5, 0.]])
        fitted, loss, proof = common_mixture(csr_matrix(target), basis)
        self.assertEqual(proof["valid_basis_components"], 3)
        np.testing.assert_allclose(fitted[:, :3], target, atol=1e-10)
        np.testing.assert_allclose(loss, 0., atol=1e-12)

    def test_alignment_permutation_and_missing_labels(self):
        basis = np.eye(3)
        weights = np.array([[.7, .1, .2], [.1, .8, .1], [.1, .2, .7], [.2, .3, .5]])
        alternate = [2, 0, 1]
        _, cost = alignment(basis, basis[alternate])
        self.assertEqual(cost.min(initial=0.), 0.)
        match = representation_agreement(basis, basis[alternate], weights, weights[:, alternate])
        self.assertAlmostEqual(match["aligned_weight_mae"], 0.)
        self.assertAlmostEqual(match["soft_pair_affinity_spearman"], 1.)
        self.assertEqual(concordance(np.array([3, 4, -1]), np.array([1, 2, 2]))["matched_n"], 2)


if __name__ == "__main__":
    unittest.main()
