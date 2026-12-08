"""Numerical and identity witnesses beyond the E03-A regression."""

from csv import DictReader
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.distance import cdist

from audit import load_matrix, registered_biosample, resolve_specimens
from common import PREVIOUS, same_profiles, table
from density import neighbours, squared_block
from ecology import characterize, LC, LI
from robustness import balanced_order


class GlobalChecks(unittest.TestCase):
    def test_prefill_states_and_malformed_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            filled = Path(tmp) / "filled.tsv"
            prefill = Path(tmp) / "prefill.tsv"
            filled.write_text("ID\ta\tb\tc\ns__one\t0\t0\t20\ns__two\t100\t100\t80\n")
            prefill.write_text("ID\ta\tb\tc\ns__one\tNA\t0\t30\ns__two\t100\t100\t80\n")
            ids, values, counts, states = load_matrix(filled, prefill, ["s__one", "s__two"])
            self.assertEqual(ids, ["a", "b", "c"])
            np.testing.assert_array_equal(counts["source_na"], [1, 0, 0])
            np.testing.assert_array_equal(counts["source_zero"], [0, 1, 0])
            np.testing.assert_array_equal(counts["fill_conflict_cells"], [0, 0, 1])
            np.testing.assert_array_equal(states[0], [0, 1, 2])
            self.assertEqual(values.shape, (3, 2))

    def test_registered_specimen_separate_from_identical_values(self):
        shared = dict(site="unknown", subject="", eligible=True, exclusion="", represented_by="")
        rows = [dict(shared, sample_id=key, biosample=bio) for key, bio in
                (("R2", "SAMN992"), ("R1", "SAMN992"), ("R0", ""))]
        resolve_specimens(rows)
        self.assertEqual([x["eligible"] for x in rows], [False, True, True])
        self.assertEqual(rows[0]["represented_by"], "R1")
        self.assertEqual(registered_biosample("SAMN1", "SAMN2"), ("", True))
        self.assertEqual(registered_biosample("SAMN1", "ERS343"), ("SAMN1", False))

    def test_exact_neighbours_vs_expanded_brute_force(self):
        x = np.array([[0., 0.], [0., 0.], [1e-8, 0.], [2., 0.], [1., 1.], [1., -1.], [2., 0.]])
        unique, inverse, counts = same_profiles(x)
        ks = (1, 2, 4)
        d, zeros, ties, crossing = neighbours(x[unique], counts, ks=ks, block=2)
        expected = cdist(x, x)
        np.testing.assert_allclose(squared_block(x, x), expected ** 2, atol=1e-14)
        np.fill_diagonal(expected, np.inf)
        np.testing.assert_allclose(d[inverse], np.sort(expected, axis=1)[:, np.asarray(ks) - 1], atol=1e-14)
        np.testing.assert_array_equal(zeros[inverse], (expected == 0).sum(axis=1))
        self.assertGreater(ties.max(), 1)
        self.assertTrue(crossing.any())

    def test_balanced_order_preserves_all_rows_and_prefix_coverage(self):
        groups = ["a"] * 9 + ["b"] * 2 + ["c"] * 3
        order = balanced_order(groups, np.random.default_rng(4))
        self.assertEqual({groups[i] for i in order[:3]}, {"a", "b", "c"})
        self.assertEqual(sorted(order), list(range(len(groups))))

    def test_analysis_reads_crosswalk_from_json_path(self):
        crosswalk = PREVIOUS / "gardnerella_gtdb_r232.tsv"
        with crosswalk.open(newline="") as stream:
            names = [LC, LI, *(row["feature_id"] for row in DictReader(stream, delimiter="\t"))]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            rng = np.random.default_rng(44)
            closed = rng.dirichlet(np.ones(len(names)), size=68)
            universe = np.arange(len(closed))
            (path / "admitted.tsv").write_text("cohort\n" + "demo\n" * len(closed))
            (path / "feature_universe.txt").write_text("\n".join(names) + "\n")
            np.save(path / "closed.npy", closed)
            np.savez(path / "composition_groups.npz", unique=universe, inverse=universe, counts=np.ones(len(closed), dtype=int))
            np.savez(path / "coordinates.npz", hellinger=np.sqrt(closed[:, :3]))
            characterize({"gardnerella": str(crosswalk)}, path, path, path)
            density = table(path / "density_summary.tsv")
            self.assertEqual(sum(row["comparison"] == "agreement_between_k" for row in density), 9)
            self.assertTrue((path / "endpoint_composition.tsv").is_file())


if __name__ == "__main__":
    unittest.main()
