"""Small independent witnesses for E03-C algorithms and projection invariants."""

import unittest

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist

from models import (composition_centers, fit_fkm, fit_nmf, fixed_fkm, fixed_membership, fixed_nmf,
                    hellinger, reconstruction, squared_distances)


FKM = dict(max_iter=500, objective_tol=1e-10, center_tol=1e-6)
NMF = dict(max_iter=600, tol=1e-5)


class PrimaryChecks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1077)
        self.x = rng.dirichlet([.15, .4, .8, .6, .5, .9, .32], size=180)

    def test_distance_fixed_membership_and_exact_ties(self):
        x = np.array([[1., 0., 0.], [.5, .5, 0.], [0., .5, .5]])
        c = np.array([[1., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        d2 = squared_distances(csr_matrix(x), c)
        expected = cdist(x, c, metric="sqeuclidean")
        np.testing.assert_allclose(d2, expected, atol=1e-14)
        u = fixed_membership(d2, 2.5)
        np.testing.assert_array_equal(u[0], [.5, .5, 0.])
        for i in (1, 2):
            values = expected[i] ** (-1 / 1.5)
            np.testing.assert_allclose(u[i], values / values.sum())
        np.testing.assert_allclose(u.sum(axis=1), 1.)

    def test_raw_and_hellinger_fkm_objective_and_projection(self):
        for x, name in ((self.x, "raw_fkm"), (hellinger(self.x), "hellinger_fkm")):
            for m in (1.5, 2., 2.5):
                with self.subTest(geometry=name, m=m):
                    fitted, record = fit_fkm(csr_matrix(x[:140]), 4, m, 17, FKM)
                    u = fitted["weights"]
                    d = cdist(x[:140], fitted["centers"], "sqeuclidean")
                    np.testing.assert_allclose(np.sum(d * u ** m), record["objective"], atol=1e-10)
                    self.assertLessEqual(np.diff(fitted["objective_trace"]).max(), 2e-10)
                    np.testing.assert_allclose(fixed_fkm(x[:140], fitted["centers"], m)[0], u, atol=1e-11)
                    fixed = fixed_fkm(x[140:], fitted["centers"], m)[0]
                    singleton = np.vstack([fixed_fkm(x[i:i + 1], fitted["centers"], m)[0] for i in range(140, 180)])
                    np.testing.assert_allclose(fixed, singleton, atol=1e-12)
                    np.testing.assert_allclose(composition_centers(fitted["centers"], name).sum(axis=1), 1.)
                    if name == "hellinger_fkm":
                        self.assertGreater(np.max(abs(fitted["centers"].sum(axis=1) - 1)), .1)

    def test_single_center_and_degenerate_fit(self):
        x = hellinger(csr_matrix(self.x))
        fitted, record = fit_fkm(x, 1, 2.5, 901, FKM)
        self.assertEqual(record["status"], "single_center")
        np.testing.assert_allclose(fitted["centers"], x.toarray().mean(axis=0, keepdims=True))
        np.testing.assert_array_equal(fitted["weights"], 1.)
        repeated = np.tile(self.x[0], (15, 1))
        output, record = fit_fkm(csr_matrix(repeated), 3, 2., 901, FKM)
        self.assertIn("near_coincident_components", record["degeneracy"])
        np.testing.assert_allclose(output["weights"].sum(axis=1), 1.)

    def test_nmf_normalization_native_error_and_fixed_basis(self):
        x = csr_matrix(self.x[:145])
        model, status = fit_nmf(x, 4, 296, NMF, check_all=True)
        w, h = model["raw_w"], model["raw_h"]
        self.assertEqual(status["reconstruction_rescale_rows"], x.shape[0])
        self.assertLess(status["reconstruction_rescale_max_abs_error"], 1e-11)
        np.testing.assert_allclose(w @ h, model["rescaled_w"] @ model["basis"], atol=1e-12)
        np.testing.assert_allclose(model["basis"].sum(axis=1), 1.)
        np.testing.assert_allclose(model["weights"].sum(axis=1), 1.)
        np.testing.assert_allclose(reconstruction(x, w, h), ((self.x[:145] - w @ h) ** 2).sum(axis=1), atol=1e-12)
        np.testing.assert_allclose(reconstruction(x, w, h).sum(), status["objective"], atol=1e-10)
        before = h.copy()
        projected, _ = fixed_nmf(csr_matrix(self.x[145:]), h, NMF)
        np.testing.assert_array_equal(h, before)
        np.testing.assert_allclose(projected["raw_w"] @ h, projected["rescaled_w"] @ projected["basis"], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
