"""Numerical constraints, reversibility, and independently generated test fixtures."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy import sparse

from core import HERE, close_matrix, pair_metrics
from nulls import (ExchangeSpace, Margins, Permutations, chain_ensemble, diagnose, dirichlet, fit_dirichlet, load_kernel)


class NullTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((HERE / "parameters.json").read_text())
        cls.tmp = TemporaryDirectory()
        cls.kernel = load_kernel(Path(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_ratio_boundaries_and_missing(self):
        x = np.array([[.8, .2, 0], [.2, .8, 0], [.5, .5, 0], [0., 0., 1], [0., 0., 0]])
        metrics = pair_metrics(x, [True, True, True, True, False], thresholds=(.8,))
        row = metrics[0]
        self.assertEqual((row["numerator"], row["denominator"], row["n_double_zero"], row["n_empty"]), (2, 3, 1, 1))
        undefined = pair_metrics(np.array([[0., 0., 1.]]), thresholds=(.8,))[0]
        self.assertIsNone(undefined["value"])
        self.assertEqual(undefined["status"], "zero_denominator")

    def test_sparse_chain_constraint_and_movement(self):
        rng = np.random.default_rng(884)
        rows = [rng.choice(21, 5, replace=False) for _ in range(64)]
        x = sparse.coo_matrix((np.tile([.64, .24, .08, .035, .005], 64),
                               (np.repeat(np.arange(64), 5), np.concatenate(rows))), shape=(64, 21)).tocsr()
        groups = np.repeat(np.arange(2, dtype=np.int32), 32)
        for arm in ("N2a", "N2b"):
            s = ExchangeSpace(x, groups, arm, self.config, self.kernel)
            chain = s.start(np.random.default_rng(17))
            chain.step(40)
            diag = next(chain.diagnostics())
            self.assertGreater(diag["support_loss"], .30)
            self.assertGreater(diag["dominant_set_change"], .30)
            metrics = Margins(x, groups, self.config).audit(chain.matrix(), arm)
            self.assertTrue(metrics["row_value_multiset_exact"])
            self.assertTrue(metrics["cohort_prevalence_exact"])
            self.assertEqual(metrics["status"], "pass")
            if arm == "N2b":
                self.assertTrue(metrics["cohort_abundance_bins_exact"])

    def test_exact_reverse_and_bin_guard(self):
        for data, selected, move in [
            ([[.7, .3, 0.], [0., .3, .7]], (0, 3), 2),
            ([[.7, .3, 0.], [.3, .7, 0.]], (0, 3), 3),
            ([[.52, .48, 0.], [0., .35, .65]], (0, 1), 0),
            ([[.5, .5, 0.], [0., .5, .5]], (0, 1), 1),
        ]:
            x = sparse.csr_matrix(data)
            cls_ix = np.zeros(x.shape[0], dtype=np.int32)
            state = ExchangeSpace(x, cls_ix, "N2b", self.config, self.kernel)
            chain = state.start(np.random.default_rng(1))
            for _ in range(2):
                result = self.kernel.e04_pair(*selected, state.rows, state.ptr, state.bins, 1, chain.columns,
                                              chain.visited)
                self.assertEqual(result, move)
                self.assertEqual(Margins(x, cls_ix, self.config).audit(chain.matrix(), "N2b")["status"], "pass")
            np.testing.assert_array_equal(chain.columns, x.indices)

    def test_permutation_independence_fixture_and_positive_control(self):
        rng = np.random.default_rng(872)
        n = 1000
        group = np.repeat(np.arange(2), n//2)
        independent = rng.random((n, 2)) < .35
        planted = independent.copy()
        planted[:, 1] = planted[:, 0]
        for name, data in (("independent", independent), ("planted", planted)):
            x = sparse.csr_matrix(np.column_stack((data * .25, 1 - data.sum(axis=1) * .25)))
            baseline = (x[:, 0].multiply(x[:, 1]).nnz / n)
            permuter = Permutations(x, group)
            margins = Margins(x, group, self.config)
            values = []
            for _ in range(20):
                closed, pre, mass = permuter.draw(rng)
                self.assertEqual(margins.audit(closed, "N1", pre, mass)["status"], "pass")
                values.append(closed[:, 0].multiply(closed[:, 1]).nnz/n)
            delta = baseline - np.mean(values)
            if name == "independent":
                self.assertLess(abs(delta), .03)
            else:
                self.assertGreater(delta, .18)

    def test_empty_rows_are_not_filled(self):
        x = sparse.csr_matrix([[0., 2.], [0., 0.]])
        closed, mass = close_matrix(x)
        np.testing.assert_array_equal(closed.toarray(), [[0., 1.], [0., 0.]])
        np.testing.assert_array_equal(mass, [2., 0.])

    def test_dirichlet_uses_training_active_features_only(self):
        train = sparse.csr_matrix([[.8,.2,0],[.3,.7,0],[.2,.8,0],[.5,.5,0]])
        alpha, fit = fit_dirichlet(train)
        x = dirichlet(25000, alpha, np.random.default_rng(961))
        self.assertEqual(fit["active_features"], 2)
        np.testing.assert_allclose(x.mean(axis=0), np.asarray(train.mean(axis=0))[0], atol=.01)
        np.testing.assert_allclose(x.sum(axis=1), 1., atol=2e-15, rtol=0.)
        self.assertTrue(np.all(x[:, 2] == 0.))

    def test_stationary_and_nonstationary_trace(self):
        rng = np.random.default_rng(916)
        trace = rng.normal(size=(4, 80))
        self.assertLess(diagnose(trace)["rhat"], 1.05)
        self.assertGreater(diagnose(trace)["ess"], 100)
        trace[0] += 3.
        self.assertGreater(diagnose(trace)["rhat"], 1.25)
        self.assertEqual(diagnose(np.zeros((4, 24)))["status"], "undefined_or_constant_trace")

    def test_chain_ensemble_records_all_constraints_on_failure(self):
        x = sparse.csr_matrix(np.broadcast_to([.7,.3,0.,0.],(60,4)).copy())
        options = dict(self.config,n2_warmup_sweeps=[1],n2_diagnostic_draws=8,n2_draw_spacing_sweeps=1)
        _, _, receipts, trace, passed = chain_ensemble(
            x,np.zeros(60,dtype=np.int32),(0,1,[2]),"N2b",options,self.kernel,60)
        self.assertFalse(passed)
        self.assertEqual(len(trace),32)
        self.assertEqual(len([r for r in receipts if r["record"]=="constraint_check" and r["status"]=="pass"]),4)
        self.assertEqual(receipts[-1]["record"],"gate")


if __name__ == "__main__":
    unittest.main(verbosity=2)
