"""Controls for matched and grouped NMF weights in R1-C."""

import unittest

import numpy as np

from stability import local_weight_distance, paired_summary


class StabilityChecks(unittest.TestCase):
    def test_relabelled_components_and_undefined_row(self):
        basis = np.eye(2)
        weights = np.array([[.95,.05],[.1,.9],[0.,0.]])
        first = dict(basis=basis,weights=weights)
        permuted = dict(basis=basis[::-1],weights=weights[:,::-1])
        distance = local_weight_distance(first,permuted)
        np.testing.assert_allclose(distance[:2],0.)
        self.assertTrue(np.isnan(distance[2]))

    def test_seed_pairs_are_averaged_before_reference_comparison(self):
        rows = []
        for arm,means in (("observed",(.1,.2)),("N2b",(.4,.5))):
            for value in means:
                rows.append(dict(n=2000,repeat=0,arm=arm,comparison="within_rank_seeds",
                                 rank_left=3,rank_right=3,region="EXCESS",status="ok",n_defined=10,mean=value))
        row, = list(paired_summary(rows,10,2))
        self.assertEqual(row["n_paired"],1)
        self.assertAlmostEqual(row["n2b_minus_real_median"],.3)


if __name__=="__main__":
    unittest.main(verbosity=2)
