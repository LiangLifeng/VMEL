"""Exercise ordinate equivalence and nested CLI inputs with known identities."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.distance import jensenshannon

from rarefaction import aligned_error, fit_pca, fit_pcoa, pair_distances, transform
import jsd_landmarks


class RarefactionChecks(unittest.TestCase):
    def test_exact_pca_matches_pcoa_for_both_gram_shapes(self):
        rng = np.random.default_rng(39)
        for p in (7, 45):
            closed = rng.dirichlet(np.ones(p), size=42)
            train = np.arange(30)
            for method in ("euclidean", "hellinger"):
                values = transform(closed, method)
                mean, loadings, _ = fit_pca(values, train, axes=3)
                predicted = (values - mean) @ loadings
                _, project, _, _, _ = fit_pcoa(pair_distances(closed[train], closed[train], method))
                exact = project(pair_distances(closed, closed[train], method))
                self.assertLess(aligned_error(exact, predicted, train).max(), 1e-10)

    def test_landmark_witness_and_batched_projection(self):
        rng = np.random.default_rng(39)
        values = rng.dirichlet(np.ones(5), size=720)
        rows = np.arange(len(values))
        units = [f"unit_{i//2}" for i in rows]
        count, checks = jsd_landmarks.validate(values, rows, units, 42, 2)
        self.assertEqual(checks["status"], "passed")
        self.assertGreaterEqual(count, 256)
        batch, diagnostics, references, *_ = jsd_landmarks.fit(values, rows[:600], rows, count, 2)
        single, _, references_again, *_ = jsd_landmarks.fit(values, rows[:600], rows[-1:], count, 1)
        self.assertEqual(diagnostics["estimator"], "landmark_pcoa")
        np.testing.assert_array_equal(references, references_again)
        np.testing.assert_allclose(batch[-1:], single, atol=1e-12)

    def test_cli_reports_nested_counts_and_rejects_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(53)
            selected = [f"sample_{i:04d}" for i in range(520)]
            names = ("s__Lactobacillus_crispatus", "s__Lactobacillus_iners", "s__Gardnerella_vaginalis",
                     "g_Gardnerella_uSGB1", "s__Species_five", "s__Species_six")
            abundance = root / "abundance.tsv"
            values = rng.dirichlet(np.ones(len(names)), size=len(selected))
            with abundance.open("w", newline="") as stream:
                writer = csv.writer(stream, delimiter="\t")
                writer.writerow(("ID", *selected))
                writer.writerows((name, *value) for name, value in zip(names, values.T, strict=True))
            feature_order = root / "features.txt"
            feature_order.write_text("\n".join(names) + "\n")
            metadata, history = root / "admission.tsv", root / "historical.tsv"
            fields = ("sample_id", "subject_id", "specimen_id", "cohort_id", "role", "specimen_site",
                      "life_stage", "pregnancy", "nmf_cst", "clinical_phenotype")
            rows = [(key, f"subject_{i//4}", f"specimen_{i}", f"cohort_{i//260}",
                     "holdout" if (i//4) % 5 == 0 else "training", "vaginal", "reproductive_age",
                     "nonpregnant", "", "") for i, key in enumerate(selected)]
            for path, items in ((metadata, rows), (history, rows[:480])):
                with path.open("w", newline="") as stream:
                    writer = csv.writer(stream, delimiter="\t")
                    writer.writerow(fields)
                    writer.writerows(items)
            result = root / "result"
            cli = [sys.executable, "-B", str(Path(__file__).with_name("rarefaction.py")), "--abundance", str(abundance),
                   "--prefill", str(abundance), "--admission", str(metadata), "--feature-order", str(feature_order),
                   "--e02-assignments", str(history), "--output"]
            subprocess.run([*cli, str(result)], check=True, capture_output=True, text=True)
            report = json.loads((result / "report.json").read_text())
            self.assertEqual(report["audited_admitted_rows"], 520)
            self.assertEqual(report["historical_e02_rows"], 480)
            self.assertEqual(report["methods"]["hellinger"]["scales"]["480"]["total_rows"], 480)
            self.assertEqual(report["methods"]["euclidean"]["scales"]["1000"]["status"], "above_audited_denominator")
            self.assertEqual(len(report["gradients"]["features"]["Gardnerella"]), 2)
            with np.load(result / "coordinates.npz") as scores, np.load(result / "frozen_reference.npz") as model:
                projected = (values - model["euclidean_mean"]) @ model["euclidean_loadings"]
                np.testing.assert_allclose(scores["euclidean"], projected, atol=1e-12)
                delta = np.array([[jensenshannon(x, y, base=2) ** 2 for y in model["jsd_training_profiles"]]
                                  for x in values[:3]])
                means = model["jsd_means"]
                witness = -0.5 * (delta - delta.mean(axis=1, keepdims=True) - means + means.mean())
                np.testing.assert_allclose(scores["sqrt_jsd"][:3], witness @ model["jsd_loadings"], atol=1e-12)
            with metadata.open("w", newline="") as stream:
                writer = csv.writer(stream, delimiter="\t")
                writer.writerow(fields)
                writer.writerows([(*rows[0][:4], "training", *rows[0][5:]), *rows[1:]])
            completed = subprocess.run([*cli, str(root / "conflict")], capture_output=True, text=True)
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("subject split overlap", completed.stderr)


if __name__ == "__main__":
    unittest.main()
