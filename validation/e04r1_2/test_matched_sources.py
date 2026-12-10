"""Check known-only capacity, quota and distribution denominators."""

import unittest
import numpy as np

from matched_sources import inventory, make_orders, source_weights, stratified_cover
from sampling import identity_components


class SourceSamplingTests(unittest.TestCase):
    def test_missing_subjects_do_not_contribute_known_unit_capacity(self):
        cohorts=np.array(["inhouse_China","inhouse_China","Other","Other","Other"])
        rows=[dict(cohort=c,subject=s,biosample=b) for c,s,b in zip(
            cohorts,["","","S1","S1",""],["","","B1","B2",""],strict=True)]
        choices={"identity":identity_components(rows),"exact":np.array([0,1,2,2,3]),
                 "known_link":np.array([False,False,True,True,False])}
        groups=inventory(rows,cohorts,choices)
        self.assertEqual(len(groups["known_subject_one_visit"]["H"]),0)
        self.assertEqual(len(groups["known_subject_one_visit"]["O"]),1)
        self.assertEqual(len(groups["known_component_only"]["H"]),0)
        self.assertEqual(len(groups["identity_component_one"]["O"]),2)
        np.testing.assert_array_equal(groups["unknown_no_keys"]["O"],[4])
        np.testing.assert_array_equal(groups["exact_unique"]["O"],[2,4])

    def test_quota_and_weights_distinguish_reference_population(self):
        groups=np.array(["Small","Large","Large","Large"])
        rows=[dict(cohort=group) for group in groups]
        orders=make_orders("Q",np.arange(4),rows,71,0,0,3)
        for order in orders:
            self.assertEqual(set(groups[order[:2]]),{"Small","Large"})
        weights=source_weights(groups)
        self.assertAlmostEqual(weights[0],.5)
        self.assertAlmostEqual(weights[1:].sum(),.5)

    def test_fixed_reference_excludes_outside_voxel_and_retains_mass(self):
        ref=np.array([1,4,5,2])
        d=stratified_cover(np.array([1,1,0,1]),ref,ref/ref.sum())
        self.assertAlmostEqual(d["voxel_1"],2/3)
        self.assertAlmostEqual(d["mass_1"],5/12)
        self.assertAlmostEqual(d["mass_including_OUTSIDE_1"],7/12)
        self.assertEqual(d["common_ge_5_voxel"],0.)


if __name__=="__main__":
    unittest.main()
