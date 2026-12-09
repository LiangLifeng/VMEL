"""Fixed-scale geometry and train/test alignment regression checks."""

import unittest

import numpy as np
from scipy import sparse
from scipy.spatial.distance import pdist

from core import focal_abundance
from geometry import fixed_grid, refit_pca
from rank_models import alignment_rows, fkm_pairs, match_components, region_comparison


class ComparisonTests(unittest.TestCase):
    def test_pca_matches_centered_svd(self):
        rng = np.random.default_rng(68)
        matrix = rng.dirichlet(np.ones(9), size=80)
        center = matrix - matrix.mean(axis=0)
        left, singular, right = np.linalg.svd(center, full_matrices=False)
        scores, inertia, trace = refit_pca(sparse.csr_matrix(matrix))
        np.testing.assert_allclose(pdist(scores), pdist(left[:,:3] * singular[:3]), atol=1e-10)
        np.testing.assert_allclose(inertia, singular[:3]**2/(singular@singular), atol=1e-10)
        self.assertAlmostEqual(trace, float(singular@singular))

    def test_grid_bounds_and_biological_ties(self):
        reference = np.array([[0.,0.,0.],[1.,1.,1.]])
        data = np.array([[1.,1.,1.], [0.,0.,0.], [.5,.5,.5], [.31,.42,1.01]])
        occupied, outside = fixed_grid(data,reference,18)
        np.testing.assert_array_equal(outside, [False,False,False,True])
        self.assertEqual(occupied.sum(),3)
        model = dict(centers=np.eye(3),basis=np.eye(3),weights=np.array([[.4,.4,.2],[.7,.15,.15]]))
        first = next(fkm_pairs(model, {}))
        self.assertEqual((first["wins_left"],first["wins_right"],first["tied_winners"]), (1,0,1))

    def test_alignment_is_learned_before_evaluation(self):
        basis = np.eye(3)
        a = {"basis":basis,"weights":np.array([[.7,.3,0],[0,.8,.2],[.1,0,.9]]),
             "fit_id":"a","status":"converged"}
        cols = [2,0,1]
        b = dict(a,basis=basis[cols],weights=a["weights"][:,cols],fit_id="b")
        groups,_ = match_components(a,b)
        self.assertEqual(groups,{0:[1],1:[2],2:[0]})
        bad_evaluation = {3:a,4:dict(b,weights=a["weights"])}
        result = alignment_rows({3:a,4:b},3,4,{},(0,1,[2]),["Lc","Li","G"],evaluation=bad_evaluation)
        anchor = next(row for row in result if row["left_label"]=="Lc" and row["weight_scope"]=="all_defined")
        self.assertEqual(anchor["right_components"],"2")
        self.assertGreater(anchor["weight_mae"],.1)

    def test_regional_changes_remain_signed(self):
        x = sparse.csr_matrix([[1.,0,0],[0,1.,0],[0,0,1.]])
        fit = dict(basis=np.eye(3),status="converged",weights=np.array([[1.,0,0],[0,.8,.2],[0,0,1.]]))
        bad = dict(fit,weights=np.array([[.9,.1,0],[0,1.,0],[0,0,1.]]))
        rows = list(region_comparison(x,{3:fit,4:bad},{},focal_abundance(x,(0,1,[2])),[(3,4)],(.8,)))
        native = {r["region"]:r for r in rows if r["metric"]=="L2" and r["reconstruction"]=="native_closed"}
        self.assertEqual(native["Lc"]["n_worsened"],1)
        self.assertEqual(native["Li"]["n_improved"],1)
        self.assertEqual(native["Gardnerella"]["median"],0.)


if __name__ == "__main__":
    unittest.main(verbosity=2)
