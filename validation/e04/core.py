"""Read the signed composition inputs and compute predeclared E04 statistics."""

from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np
from scipy import sparse
from scipy.special import xlogy

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), *(str(HERE.parent / name) for name in ("e03c", "e03b"))]
from prepare import file_records, read_tsv, sha256, write_json, write_tsv
from splits import cohort_split, sensitivity_draws

LC = "s__Lactobacillus_crispatus"
LI = "s__Lactobacillus_iners"
LABELS = ("Lc", "Li", "Gardnerella")
PAIRS = ((0, 1), (0, 2), (1, 2))
PAIR_NAMES = ("Lc-Li", "Lc-G", "Li-G")
METRICS = (*PAIR_NAMES, "T_G", "T_L")
B_COMMIT = "100e2619574bb807ca0f156df7001fb18af47303"
C_DELIVERY = "7f16651dd437057de936be7a77e2ef786b44217d"
THRESHOLDS = (.6, .8, .9)
BINS = np.linspace(0, 1 + 1e-12, 41)


def rng_for(config, *integers):
    return np.random.default_rng(np.random.SeedSequence([config["seed"], *integers]))


def close_matrix(matrix):
    mass = np.asarray(matrix.sum(axis=1)).ravel()
    valid = mass > 0
    scale = np.divide(1., mass, out=np.zeros_like(mass), where=valid)
    if sparse.issparse(matrix):
        return matrix.multiply(scale[:, None]).tocsr(), mass
    return matrix * scale[:, None], mass


def gradient_values(focal):
    for name, (left, right) in zip(PAIR_NAMES, PAIRS, strict=True):
        total = focal[:, left] + focal[:, right]
        ratio = np.divide(focal[:, right], total, out=np.full(len(total), np.nan), where=total > 0)
        yield name, total, ratio


def pair_metrics(focal, valid=None, thresholds=THRESHOLDS):
    """Exclude invalid records explicitly. A double zero has an undefined ratio."""
    valid = np.ones(len(focal), dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    counts = []
    for name, total, ratio in gradient_values(focal):
        finite = valid & np.isfinite(ratio)
        middle = finite & (ratio >= .2) & (ratio < .8)
        for threshold in thresholds:
            eligible = finite & (total >= threshold)
            den = int(np.sum(eligible))
            num = int(np.count_nonzero(eligible & middle))
            counts.append(dict(metric=name, threshold=threshold, numerator=num, denominator=den,
                               n=int(valid.sum()), n_empty=int((~valid).sum()),
                               n_double_zero=int(np.count_nonzero(valid & (total == 0))),
                               value=num / den if den else None,
                               status="ok" if den else "zero_denominator"))
    by_key = {(r["metric"], r["threshold"]): r["value"] for r in counts}
    for threshold in thresholds:
        for statistic, left in (("T_G", "Li-G"), ("T_L", "Lc-Li")):
            first, second = by_key[left, threshold], by_key["Lc-G", threshold]
            value = first - second if first is not None and second is not None else None
            counts.append(dict(metric=statistic, threshold=threshold, n=int(valid.sum()), value=value,
                               status="ok" if value is not None else "undefined_pair_denominator"))
    return counts


def focal_abundance(x, indexes):
    lc, li, gardnerella = indexes
    if sparse.issparse(x):
        single = x[:, [lc, li]].toarray()
        lineage = x[:, gardnerella].toarray(order="F").sum(axis=1)
        return np.column_stack((single, lineage))
    return np.column_stack((x[:, [lc, li]], x[:, gardnerella].sum(axis=1)))


def species_profile(x):
    """Per-row richness, max and Shannon. An empty row has undefined Shannon."""
    if sparse.issparse(x):
        richness = np.diff(x.indptr)
        dominance = x.max(axis=1).toarray().ravel()
        entropy = x.copy()
        entropy.data = -xlogy(entropy.data, entropy.data)
        shannon = np.asarray(entropy.sum(axis=1)).ravel()
    else:
        richness = np.count_nonzero(x, axis=1)
        dominance = x.max(axis=1)
        shannon = -xlogy(x, x).sum(axis=1)
    return richness, dominance, np.where(richness > 0, shannon, np.nan)


def regions(focal, threshold):
    """Disjoint composition strata. No cluster labels are assigned."""
    tags = np.full(len(focal), "remainder", dtype="U11")
    for j, label in enumerate(LABELS):
        tags[focal[:, j] >= threshold] = label
    return tags


def summarize(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n_defined": 0}
    low, median, high = np.quantile(values, [.025, .5, .975])
    return dict(n_defined=len(values), mean=float(values.mean()), median=float(median),
                q025=float(low), q975=float(high))


def checked(root, records, relative):
    f = root / relative
    proof = records[relative]
    if f.stat().st_size != proof["bytes"] or sha256(f) != proof["sha256"]:
        raise ValueError(f"frozen artifact changed: {relative}")
    return f


class Frozen:
    def __init__(self, b, c, delivery, config):
        self.b, self.c, self.config = b, c, config
        self.b_manifest = json.loads((b / "manifest.json").read_text())
        self.c_manifest = json.loads(delivery.read_text())
        upstream = c / "input/manifest.json"
        if (self.b_manifest["source_commit"] != B_COMMIT
                or self.c_manifest["delivery_source_commit"] != C_DELIVERY
                or sha256(upstream) != self.c_manifest["frozen_input_manifest_sha256"]):
            raise ValueError("E03-B/C release provenance mismatch")
        self.input_manifest = json.loads(upstream.read_text())
        self.rows = read_tsv(self.input("samples.tsv"))
        self.names = np.array(self.input("feature_universe.txt").read_text().splitlines())
        self.x = sparse.load_npz(self.input("closed_csr.npz")).tocsr()
        self.cohorts = np.asarray([r["cohort"] for r in self.rows])
        self.subjects = np.asarray([r["subject"] for r in self.rows])
        self.groups = np.unique(self.cohorts, return_inverse=True)[1].astype("int32")
        crosswalk = read_tsv(HERE.parent / "e03/gardnerella_gtdb_r232.tsv")
        g_names = [row["feature_id"] for row in crosswalk if row["lineage"] == "Gardnerella"]
        names = {name: j for j, name in enumerate(self.names)}
        if len(g_names) != 21 or len(set(g_names)) != 21:
            raise ValueError("expected 21 reviewed Gardnerella features")
        self.focal_columns = (names[LC], names[LI], [names[name] for name in g_names])
        if self.x.shape != (19689, 2102) or len(self.rows) != 19689 or len(names) != 2102:
            raise ValueError("unexpected frozen dimensions")
        if not self.x.has_canonical_format or self.x.nnz != 276041 or not np.all(self.x.data > 0):
            raise ValueError("unexpected frozen CSR structure")
        if not np.allclose(np.asarray(self.x.sum(axis=1)), 1., atol=5e-14, rtol=0.):
            raise ValueError("frozen compositions do not close to one")

        with np.load(self.b_file("geometry/fixed_reference.npz")) as ref:
            self.reference = {key: ref[key] for key in ("hellinger_mean", "hellinger_basis",
                                                       "euclidean_mean", "euclidean_basis")}
        with np.load(self.b_file("geometry/coordinates.npz")) as coords:
            self.real_coords = {key: coords[key] for key in coords.files}
        self.draw_file = c / "stability/draw_indices.npz"
        self.split_file = c / "stability/split_indices.npz"
        with np.load(self.draw_file) as draws, np.load(self.split_file) as splits:
            self.draws = {key: draws[key] for key in draws.files}
            self.splits = {key: splits[key] for key in splits.files}
        self.training = self.training_indices(config["holdouts"])
        self.scopes = {"all": np.arange(self.x.shape[0])}
        self.scopes.update({f"holdout_{key}": self.splits[key + "_test"] for key in config["holdouts"]})
        keys = ("pooled_scale_1_5000", "cohort_quota_1_5000", "one_per_exact_composition_1_5000",
                "one_per_exact_composition_full_1_18714", "pooled_at_unique_size_1_18714")
        keys += tuple(f"{name}_{rep}_49" for rep in (1, 2, 3)
                      for name in ("one_per_verified_subject", "verified_subject_pooled"))
        self.scopes.update({key: self.draws[key] for key in keys})

    def training_indices(self, holdouts):
        universe = np.arange(self.x.shape[0])
        training = universe.copy()
        for cohort in holdouts:
            train = self.splits[cohort + "_train"]
            test = self.splits[cohort + "_test"]
            related = self.splits[cohort + "_related"]
            if not np.array_equal(np.sort(np.concatenate((train, test, related))), universe):
                raise ValueError(f"frozen split has an overlap or omission: {cohort}")
            if not np.array_equal(np.sort(test), np.flatnonzero(self.cohorts == cohort)):
                raise ValueError(f"frozen split is not a complete source holdout: {cohort}")
            for identity in ("subject", "biosample"):
                left = {self.rows[i][identity] for i in train}
                right = {self.rows[i][identity] for i in test}
                missing = {"", "NA", "unknown", "UNKNOWN", "unavailable"}
                if (left & right) - missing:
                    raise ValueError(f"{cohort} has training/test {identity} overlap")
            training = np.intersect1d(training, train, assume_unique=True)
        return training

    def input(self, relative):
        return checked(self.c / "input", self.input_manifest["files"], relative)

    def b_file(self, relative):
        return checked(self.b, self.b_manifest["files"], relative)

    def model(self, path):
        return checked(self.c, self.c_manifest["private_model_artifacts"], path)

    def project(self, x, geometry="hellinger"):
        if geometry == "hellinger":
            if sparse.issparse(x):
                x = x.copy()
                x.data = np.sqrt(x.data) / np.sqrt(2.)
            else:
                x = np.sqrt(x) / np.sqrt(2.)
        mean = self.reference[geometry + "_mean"]
        basis = self.reference[geometry + "_basis"]
        return x @ basis - mean @ basis

    def verify(self, out):
        for name, expected in self.input_manifest["E03B_input_sha256"].items():
            if sha256(self.b_file(name)) != expected:
                raise ValueError(f"E03-B/C linked hash mismatch: {name}")
        original = np.load(self.b_file("audit/closed.npy"), mmap_mode="r")
        for start in range(0, self.x.shape[0], 256):
            end = start + 256
            if not np.array_equal(original[start:end], self.x[start:end].toarray()):
                raise ValueError(f"E03-B/C composition mismatch in block {start}")
        if self.b_file("audit/feature_universe.txt").read_text().splitlines() != self.names.tolist():
            raise ValueError("E03-B/C feature order mismatch")
        accepted = read_tsv(self.b_file("audit/admitted.tsv"))
        for index, (brow, crow) in enumerate(zip(accepted, self.rows, strict=True)):
            keys = ("sample_id", "cohort", "biosample", "subject", "analysis_index")
            if any(brow[key] != crow[key] for key in keys) or int(crow["analysis_index"]) != index:
                raise ValueError(f"E03-B/C sample order/identity mismatch at {index}")
        for geometry in ("euclidean", "hellinger"):
            fitted = self.project(self.x, geometry)
            saved = self.real_coords[geometry][:, :fitted.shape[1]]
            if not np.allclose(fitted, saved, rtol=0., atol=3e-12):
                raise ValueError(f"frozen axis projection mismatch: {geometry}")
        config = json.loads((HERE.parent / "e03c/parameters.json").read_text())
        with np.load(self.input("composition_groups.npz")) as groups:
            rebuilt = {f"{method}_{repeat}_{len(indices)}": indices
                       for method, repeat, indices in sensitivity_draws(self.rows, groups["unique"], config)}
        if rebuilt.keys() != self.draws.keys() or any(not np.array_equal(self.draws[k], value) for k, value in rebuilt.items()):
            raise ValueError("E03-C sensitivity draw indices fail seed-based recreation")
        for cohort in self.config["holdouts"]:
            for part, records in zip(("train", "test", "related"), cohort_split(self.rows, cohort), strict=True):
                if not np.array_equal(records, self.splits[f"{cohort}_{part}"]):
                    raise ValueError(f"E03-C identity-connected cohort split mismatch: {cohort} {part}")
        metrics = pair_metrics(focal_abundance(self.x, self.focal_columns))
        wanted = [(1342, 11292), (187, 7189), (460, 5700)]
        counts = [(r["numerator"], r["denominator"]) for r in metrics if r["metric"] in PAIR_NAMES and r["threshold"] == .8]
        if counts != wanted:
            raise ValueError(f"failure to reproduce the preregistered E03-B counts: {counts}")
        write_tsv(out / "observed_gradients.tsv", metrics)
        fields = ("site", "assay", "country", "life_stage", "batch", "subject")
        evidence = [dict(field=key, n_rows=len(accepted),
                         n_known=sum(row.get(key, "").strip().lower() not in {"", "unknown", "na", "not_available", "unavailable"}
                                     for row in accepted),
                         source="E03-B frozen admitted table") for key in fields]
        write_tsv(out / "metadata_coverage.tsv", evidence)
        audit = json.loads(self.b_file("audit/audit_summary.json").read_text())
        write_json(out / "input_audit.json",
                   dict(dimensions=self.x.shape, nnz=self.x.nnz, e03b=self.b_manifest["source_commit"],
                        e03c=self.c_manifest["analysis_source_commits"], fitted_dirichlet_training_rows=len(self.training),
                        cohort_rows=dict(Counter(self.cohorts)), analytic_zero_evidence=audit["missing_cell_interpretation"],
                        e03b_inputs=self.input_manifest["E03B_input_sha256"], e03c_inputs=self.input_manifest["files"],
                        e03b_geometry_sha256=sha256(self.b_file("geometry/fixed_reference.npz")),
                        e03c_split_sha256=sha256(self.split_file), e03c_draw_sha256=sha256(self.draw_file)))
