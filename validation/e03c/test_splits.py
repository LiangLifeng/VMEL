"""Verify whole-cohort holdout, transitive identities and composition-balanced draws."""

import unittest

import numpy as np

from splits import cohort_split, sensitivity_draws


class SplitChecks(unittest.TestCase):
    def test_transitive_verified_identity_never_crosses_folds(self):
        rows = [dict(cohort=group, subject=subject, biosample=bi)
                for group, subject, bi in (("a", "u", ""), ("b", "u", "r"), ("b", "v", "r"),
                                           ("c", "v", ""), ("c", "", ""), ("a", "", ""))]
        train, evaluation, related = cohort_split(rows, "a")
        np.testing.assert_array_equal(train, [4])
        np.testing.assert_array_equal(evaluation, [0, 5])
        np.testing.assert_array_equal(related, [1, 2, 3])

    def test_matching_and_composition_restrictions(self):
        rows = [dict(cohort=f"c{i % 4}", subject=f"s{i % 16}", biosample="") for i in range(80)]
        config = dict(sensitivity_size=20, sensitivity_repeats=3, sensitivity_dimensions=[2, 5, 10],
                      sizes=[8, 20, 40], seed=2102)
        unique = np.arange(0, 80, 2)
        draws = list(sensitivity_draws(rows, unique, config))
        for label, repeat, indexes in draws:
            self.assertEqual(len(np.unique(indexes)), len(indexes))
            if label in ("cohort_quota", "one_per_exact_composition"):
                self.assertEqual(len(indexes), 20)
                self.assertIn(repeat, [1, 2, 3])
            if label.startswith("one_per_exact_composition"):
                self.assertTrue(np.isin(indexes, unique).all())
            if label == "one_per_verified_subject":
                self.assertEqual(len({rows[i]["subject"] for i in indexes}), 16)


if __name__ == "__main__":
    unittest.main()
