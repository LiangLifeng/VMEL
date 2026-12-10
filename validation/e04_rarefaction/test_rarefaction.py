"""Synthetic controls for the E04-R1.1 core estimators."""

from itertools import combinations
import unittest

import numpy as np
from scipy.sparse import csr_matrix

# Use the same sibling-module resolution as the study entrypoint.
import run_rarefaction
from field import grid_index
from fullspace import distance_squared, evaluate, prefix_radii, sqrt_profiles
from grid_analysis import coverage, hit_probability, prefix_counts, summary_rows, total_variation
from landscape_measures import delta_error, expected_count
from null_audit import grad_flags, gradient_counts, gradient_ratios
from sampling import composition_codes, drop_related, first_per_code, identity_components, quota_order


class RarefactionTests(unittest.TestCase):
    def test_exact_hypergeometric_and_unreachable_cells(self):
        rows = np.array([0, 0, 1, 1, 1, 2])
        counts = np.bincount(rows, minlength=4)
        for n in range(1,len(rows)+1):
            samples = np.array([np.bincount(rows[list(s)],minlength=4)
                                for s in combinations(range(len(rows)), n)])
            for k in (1,2,3):
                actual = (samples>=k).mean(axis=0)
                np.testing.assert_allclose(actual,hit_probability(counts,n,len(rows),k),atol=1e-14)

    def test_analytic_expectation_gate_accepts_values_and_rejects_failures(self):
        draw = dict(pool="G",reference="global_records",grid=18,n=698,stratum="all",
                    voxel_1=.6,reference_voxels=10,mass_ceiling=1.,mass_reachable=1.,
                    method="uniform_records")
        key = ("G","global_records",18,698,"all","voxel_1")
        config = dict(max_mc_se=6.5,coverage_targets=[.90,.95,.99])
        for numeric_type in (float, np.float64):
            with self.subTest(numeric_type=numeric_type):
                rows = summary_rows([draw],{key:numeric_type(.6)},100,config)
                self.assertEqual(rows[0]["theory_status"],"pass")
                self.assertIsNone(rows[0]["theory_reason"])
                with self.assertRaisesRegex(ValueError, "coverage expectation differs"):
                    summary_rows([draw],{key:numeric_type(.2)},100,config)
        rows = summary_rows([dict(draw,method="source_quota")],{},100,config)
        self.assertEqual(rows[0]["theory_status"],"not_applicable")
        self.assertEqual(rows[0]["theory_reason"],"no_uniform_expectation_for_quota")
        absent = summary_rows([dict(draw,voxel_1=None)],{key:None},100,config)
        self.assertEqual(absent[0]["theory_reason"],"no_defined_observations")

    def test_grid_overflow_nested_coverage_and_tv(self):
        bounds = np.array([[0.,0.,0.],[1.,1.,1.]])
        cell = grid_index(np.array([[0,0,0],[1,1,1],[1.01,.1,.1],[.11,.11,.11]]),bounds,2)
        np.testing.assert_array_equal(cell,[0,7,8,0])
        ref = np.bincount(cell,minlength=9) / 4
        counts = [(n,x.copy()) for n,x in prefix_counts(cell,np.arange(len(cell)),[1,2,3,4],2)]
        metrics = [coverage(x,ref,1) for _,x in counts]
        self.assertEqual([m["voxel_1"] for m in metrics],[.5,1.,1.,1.])
        self.assertEqual(metrics[-1]["mass_1"],.75)
        self.assertEqual(metrics[-1]["mass_conditional_1"],1.)
        self.assertEqual(metrics[-1]["mass_including_OUTSIDE_1"],1.)
        self.assertEqual(total_variation(ref,ref),0.)
        observed = counts[0][1].astype(float)
        self.assertEqual(total_variation(ref,observed),total_variation(observed,ref))
        self.assertLessEqual(total_variation(observed,ref),1.)

    def test_fullspace_truth_with_duplicates_and_near_tie(self):
        x = np.array([[1.,0.,0.],[1.,0.,0.],[1.-1e-18,1e-18,0.],[.5,.5,0.],[0.,0.,1.],[.3,.3,.4]])
        points = sqrt_profiles(csr_matrix(x))
        inds = np.arange(len(x))
        truth = np.square(np.sqrt(x[:,None]/2.)-np.sqrt(x[None,:]/2.)).sum(axis=-1)
        d2 = distance_squared(points,inds,inds)
        np.testing.assert_allclose(truth,d2,atol=1e-14,rtol=0)
        self.assertEqual(d2[0,1],0.)
        self.assertGreater(d2[0,2],0.)
        order = np.array([1,4,2,5,0,3])
        radii = prefix_radii(d2,order,[1,2,5,6],[1,2,4])
        for at,n in enumerate([1,2,5,6]):
            ordered = np.sort(np.sqrt(truth[:,order[:n]]),axis=1)
            for col,k in enumerate([1,2,4]):
                if k <= n:
                    np.testing.assert_allclose(radii[at,:,col],ordered[:,k-1],atol=1e-14)
                else:
                    self.assertTrue(np.isnan(radii[at,:,col]).all())
        np.testing.assert_allclose(evaluate(points,inds,inds,[order],[1,2,5,6],[1,2,4],2)[0],radii)
        self.assertEqual(distance_squared(points,inds,inds[:0]).shape,(len(inds),0))

    def test_identity_transitivity_and_exact_dedup(self):
        rows = [dict(subject=s,biosample=b) for s,b in [("A","B1"),("A","B2"),("","B2"),("NA",""),("unknown","")]]
        ids = identity_components(rows)
        np.testing.assert_array_equal(drop_related(np.arange(5),[0],ids),[3,4])
        self.assertNotEqual(ids[3],ids[4])
        exact = composition_codes(csr_matrix([[1,0],[1,0],[.5,.5],[0,1],[1,0]]))
        np.testing.assert_array_equal(first_per_code(np.arange(5),exact),[0,2,3])
        nids = identity_components(rows,exact)
        np.testing.assert_array_equal(drop_related(np.arange(5),[0],nids),[3])

    def test_balanced_allocation_is_nested_and_capacity_limited(self):
        rows=[dict(cohort=key) for key in "AABBBCCCCCC"]
        order=quota_order(np.arange(len(rows)),rows,np.random.default_rng(6))
        self.assertEqual(set(order),set(range(len(rows))))
        self.assertEqual({rows[i]["cohort"] for i in order[:3]},set("ABC"))
        self.assertEqual([sum(rows[i]["cohort"]==key for i in order[:6]) for key in "ABC"],[2,2,2])

    def test_conditional_gradients_and_zero_denominators(self):
        x = np.array([[.8,0,0],[.6,.2,0],[0.,0.,0.]])
        flags = grad_flags(x)
        nums,dens = gradient_counts(flags)
        np.testing.assert_array_equal(dens,[2,1,0])
        np.testing.assert_array_equal(nums,[1,0,0])
        result = gradient_ratios(nums,dens)
        np.testing.assert_allclose(result,[.5,0.,np.nan,np.nan,.5],equal_nan=True)

    def test_null_weighted_slicing_and_signed_error(self):
        mat = csr_matrix([[.5,.5,0],[1,0,0],[0,.5,.5]])
        np.testing.assert_allclose(expected_count(mat,[0,2]),[.5,1,.5])
        np.testing.assert_allclose(expected_count(mat,[0,2],np.array([2.,1.])),[1,1.5,.5])
        first=np.array([.2,-.2,0]); other=np.array([0.,0.,0.])
        result=delta_error(first,other,np.array([True,True,False]))
        self.assertIsNone(result["delta_correlation"])
        self.assertIsNone(result["reference_mass_sign_agreement"])
        self.assertEqual(result["delta_L1_half_pp"],20.)


if __name__=="__main__":
    unittest.main()
