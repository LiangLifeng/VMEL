#!/usr/bin/env python3
"""Small programmatic E02 acceptance witnesses, with synthetic identities."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.distance import jensenshannon, pdist

import landscape


class OrdinationChecks(unittest.TestCase):
    def test_distance_and_frozen_projection(self):
        x = np.array([
            [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
            [.25, .25, .25, .25], [.1, .5, .2, .2], [.2, .4, .3, .1],
        ])
        self.assertAlmostEqual(landscape.pair_distances(x[:1], x[1:2], "sqrt_jsd")[0, 0], 1)
        self.assertAlmostEqual(
            landscape.pair_distances(x[5:6], x[6:], "sqrt_jsd")[0, 0],
            jensenshannon(x[5], x[6], base=2),
        )
        self.assertAlmostEqual(landscape.pair_distances(x[:1], x[1:2], "hellinger")[0, 0], 1)
        xy, diag, agreement, models = landscape.landscape(x, 5)
        np.testing.assert_allclose(pdist(xy["euclidean"][:5]), pdist(x[:5]), atol=1e-12)
        np.testing.assert_allclose(pdist(xy["euclidean"]), pdist(x), atol=1e-12)
        for method in landscape.METHODS:
            squared = landscape.pair_distances(x[5:], x[:5], method)**2
            means = models[method + "_squared_distance_means"]
            projected = -0.5 * (squared - squared.mean(axis=1, keepdims=True) - means + means.mean())
            np.testing.assert_allclose(projected @ models[method + "_loadings"], xy[method][5:])
            self.assertEqual(diag[method]["negative_rank"], 0)
        self.assertTrue(agreement)
        self.assertGreater(diag["jsd"]["negative_rank"], 0)

    def test_no_metadata_does_not_fit_and_conflicts_stay_visible(self):
        with tempfile.TemporaryDirectory() as prefix:
            root = Path(prefix)
            fill = root / "fill.tsv"
            pre = root / "pre.tsv"
            fill.write_text("ID\ta\tb\tc\td\n" "s__one\t1\t0\t0\t2\n" "SGB_1\t0\t0\t0\t0\n")
            pre.write_text("ID\ta\tb\tc\td\n" "s__one\t1\tNA\t0\t-2\n" "SGB_1\t0\t0\t0\t0\n")
            output = root / "out"
            subprocess.run([sys.executable, "-B", landscape.__file__,
                            "--abundance", str(fill), "--prefill", str(pre),
                            "--output", str(output)], check=True)
            audit = json.loads((output / "report.json").read_text())
            self.assertEqual(audit["profile"]["prefill_missing_cells"], 1)
            self.assertEqual(audit["profile"]["prefill_invalid_samples"], 1)
            self.assertEqual(audit["profile"]["positive_complete_samples"], 1)
            self.assertEqual(audit["admitted_after_profile_and_metadata_qc"], 0)
            self.assertFalse((output / "sample_coordinates.npz").exists())

    def test_cli_splits_subjects_and_keeps_unnamed_sgb(self):
        with tempfile.TemporaryDirectory() as prefix:
            root = Path(prefix)
            ids = [f"x{i}" for i in range(12)]
            abundance = root / "matrix.tsv"
            rng = np.random.default_rng(44)
            values = rng.dirichlet(np.ones(5), len(ids))
            features = ["s__A", "s__B", "s__C", "s__D", "g_Streptococcus_uSGB1"]
            with abundance.open("w") as stream:
                writer = csv.writer(stream, delimiter="\t")
                writer.writerow(("ID", *ids))
                writer.writerows((feature, *row) for feature, row in zip(features, values.T, strict=True))
            metadata = root / "metadata.tsv"
            with metadata.open("w") as stream:
                writer = csv.writer(stream, delimiter="\t")
                writer.writerow(("sample_id", "subject_id", "cohort_id", "specimen_site", "life_stage", "pregnancy"))
                writer.writerows((key, f"subject{i//2}", f"cohort{i//6}", "vaginal", "reproductive_age", "nonpregnant")
                                 for i, key in enumerate(ids))
            out = root / "out"
            subprocess.run([sys.executable, "-B", landscape.__file__,
                            "--abundance", str(abundance), "--prefill", str(abundance),
                            "--metadata", str(metadata), "--output", str(out)], check=True)
            observed = json.loads((out / "report.json").read_text())
            self.assertEqual((observed["training_samples"], observed["heldout_samples"]), (10, 2))
            self.assertEqual(observed["species"], 5)
            with (out / "sample_assignments.tsv").open() as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            self.assertEqual(len({r["subject_id"] for r in rows}), 6)
            model = np.load(out / "frozen_model.npz")
            self.assertEqual(model["feature_ids"].tolist(), features)
            self.assertTrue((out / "dominant_species.png").stat().st_size > 1000)


if __name__ == "__main__":
    unittest.main()
