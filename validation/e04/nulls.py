"""N0 generation, N1 independent permutations, and reversible N2 sparse exchanges."""

from pathlib import Path
import ctypes
import json
import os
import subprocess

import numpy as np
from scipy import sparse
from scipy.special import ndtri
from scipy.stats import rankdata

from core import HERE, focal_abundance, close_matrix, pair_metrics, rng_for, sha256, species_profile, summarize


def row_slots(x):
    return np.repeat(np.arange(x.shape[0], dtype=np.int32), np.diff(x.indptr))


def bin_slots(x, config):
    return np.searchsorted(config["n2_positive_bin_breaks"], x.data, side="right").astype(np.int32)


def key_counts(group, col, n_species, bins=None):
    labels = group.astype(np.int64) * n_species + col
    if bins is not None:
        labels = labels * 7 + bins
    return np.unique(labels, return_counts=True)


def counts_match(first, second):
    return all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))


class Margins:
    """Audit independently of the mutable exchange-state and permutation implementation."""

    def __init__(self, x, groups, config):
        self.x, self.config = x, config
        self.groups = groups
        self.slot_groups = groups[row_slots(x)]
        self.bins = bin_slots(x, config)
        self.counts = key_counts(self.slot_groups, x.indices, x.shape[1])
        self.bin_counts = key_counts(self.slot_groups, x.indices, x.shape[1], self.bins)
        self.order = np.lexsort((x.data, x.indices, self.slot_groups))
        self.sorted_masses = self.x.data[self.order]
        self.species_mean = np.asarray(x.mean(axis=0)).ravel()
        self.richness, self.dominance, self.shannon = species_profile(x)

    def audit(self, simulated, arm, preclosure=None, pre_mass=None):
        n, p = simulated.shape
        if n != self.x.shape[0] or p != self.x.shape[1] or not simulated.has_canonical_format:
            raise ValueError("invalid simulated CSR layout")
        if np.any(~np.isfinite(simulated.data)) or np.any(simulated.data <= 0.):
            raise ValueError("simulated abundance contains invalid positive cells")
        groups = self.groups[row_slots(simulated)]
        prevalence = counts_match(self.counts, key_counts(groups, simulated.indices, p))
        bins = counts_match(self.bin_counts, key_counts(groups, simulated.indices, p, bin_slots(simulated, self.config)))
        mass = np.asarray(simulated.sum(axis=1)).ravel()
        empty = mass == 0.
        nonempty = ~empty
        closure_error = float(np.max(np.abs(mass[nonempty] - 1.), initial=0.))
        sorted_mass = simulated.data[np.lexsort((simulated.data, simulated.indices, groups))]
        species_drift = np.abs(np.asarray(simulated.mean(axis=0)).ravel() - self.species_mean)
        richness, dominance, shannon = species_profile(simulated)
        row_multiset = None
        pre_marginal = None
        max_empty_large = 0.
        if arm == "N1":
            g = self.groups[row_slots(preclosure)]
            ordered = preclosure.data[np.lexsort((preclosure.data, preclosure.indices, g))]
            pre_marginal = counts_match(self.counts, key_counts(g, preclosure.indices, p)) and np.array_equal(
                self.sorted_masses, ordered)
            group_n = np.bincount(self.groups)
            rate = np.bincount(self.groups[empty], minlength=len(group_n)) / np.maximum(group_n, 1)
            max_empty_large = float(rate[group_n >= self.config["n1_large_cohort_min"]].max(initial=0.))
            failure = (not pre_marginal or not prevalence
                       or empty.mean() > self.config["n1_max_empty_fraction"]
                       or max_empty_large > self.config["n1_large_cohort_max_empty_fraction"])
        else:
            row_multiset = arrays_share_row_values(self.x, simulated)
            failure = not prevalence or not row_multiset or (arm == "N2b" and not bins) or np.any(empty)

        return dict(status="pass" if not failure and closure_error <= 5e-14 else "constraint_or_denominator_failed",
                    n=n, empty_rows=int(empty.sum()), max_empty_fraction_large_cohort=max_empty_large,
                    closed_max_abs_error=closure_error, row_value_multiset_exact=row_multiset,
                    cohort_preclosure_marginal_exact=pre_marginal, cohort_prevalence_exact=prevalence,
                    cohort_abundance_bins_exact=bins,
                    preclosure_row_mass_min=float(pre_mass.min()) if pre_mass is not None else None,
                    preclosure_row_mass_median=float(np.median(pre_mass)) if pre_mass is not None else None,
                    preclosure_row_mass_max=float(pre_mass.max()) if pre_mass is not None else None,
                    taxon_mean_absolute_drift=float(species_drift.mean()),
                    taxon_mean_max_drift=float(species_drift.max()),
                    mean_ordered_cohort_taxon_positive_value_drift=float(np.mean(abs(sorted_mass - self.sorted_masses)))
                    if prevalence else None,
                    q95_ordered_cohort_taxon_positive_value_drift=float(np.quantile(abs(sorted_mass - self.sorted_masses), .95))
                    if prevalence else None,
                    richness_mean=float(richness[nonempty].mean()), richness_median=float(np.median(richness[nonempty])),
                    dominant_mass_mean=float(dominance[nonempty].mean()), dominant_mass_median=float(np.median(dominance[nonempty])),
                    shannon_mean=float(shannon[nonempty].mean()), shannon_median=float(np.median(shannon[nonempty])),
                    mean_richness_difference=float(np.mean(richness[nonempty] - self.richness[nonempty])),
                    mean_dominant_mass_difference=float(np.mean(dominance[nonempty] - self.dominance[nonempty])),
                    mean_shannon_difference=float(np.mean(shannon[nonempty] - self.shannon[nonempty])))


def arrays_share_row_values(x, y):
    if not np.array_equal(x.indptr, y.indptr):
        return False
    rows = row_slots(x)
    a = np.lexsort((x.data, rows))
    b = np.lexsort((y.data, rows))
    return np.array_equal(x.data[a], y.data[b])


class Permutations:
    def __init__(self, x, groups):
        self.shape = x.shape
        self.cohorts = []
        for cohort in np.unique(groups):
            rows = np.flatnonzero(groups == cohort)
            source = x[rows].tocsc()
            columns = np.flatnonzero(np.diff(source.indptr))
            self.cohorts.append((cohort, rows, columns, source))

    def freedoms(self):
        for cohort, rows, columns, source in self.cohorts:
            movable = 0
            for col in columns:
                values = source.data[source.indptr[col]:source.indptr[col+1]]
                movable += len(values) < len(rows) or np.ptp(values) > 0
            yield dict(cohort_index=cohort, row_count=len(rows), n_positive_species=len(columns),
                       movable_columns=movable, fixed_columns=source.shape[1] - movable)

    def draw(self, rng):
        out_row, out_col, out_mass = [], [], []
        for _, rows, columns, source in self.cohorts:
            chosen = np.empty(source.nnz, dtype=np.int32)
            for col in columns:
                start, stop = source.indptr[col:col+2]
                chosen[start:stop] = rows[rng.choice(len(rows), stop-start, replace=False)]
            out_row.append(chosen)
            out_col.append(np.repeat(columns, np.diff(source.indptr)[columns]))
            out_mass.append(source.data)
        pre = sparse.csr_matrix((np.concatenate(out_mass), (np.concatenate(out_row), np.concatenate(out_col))),
                                shape=self.shape)
        closed, mass = close_matrix(pre)
        return closed, pre, mass


def fit_dirichlet(training):
    mean = np.asarray(training.mean(axis=0)).ravel()
    variance = np.asarray(training.multiply(training).mean(axis=0)).ravel() - mean**2
    total_variance = float(variance.sum())
    active = mean > 0
    if total_variance <= 0 or active.sum() < 2:
        raise ValueError("Dirichlet concentration is undefined on the training matrix")
    concentration = float((1. - np.dot(mean, mean)) / total_variance - 1.)
    if concentration <= 0:
        raise ValueError("training moments imply nonpositive Dirichlet concentration")
    return concentration * mean, dict(training_n=training.shape[0], active_features=int(active.sum()),
                                      all_zero_features=int((~active).sum()), concentration=concentration,
                                      fitted_training_trace_covariance=total_variance,
                                      training_richness=summarize(np.diff(training.indptr)),
                                      training_dominance=summarize(species_profile(training)[1]))


def dirichlet(n, alpha, rng):
    """Gamma then close in log space. Never silently replace training all-zero columns."""
    positive = alpha > 0
    a = alpha[positive]
    small = a < 1
    draw = np.log(rng.gamma(np.where(small, a + 1., a), size=(n, len(a))))
    if np.any(small):
        draw[:, small] += np.log(np.maximum(rng.random((n, int(small.sum()))), np.finfo(float).tiny)) / a[small]
    draw -= draw.max(axis=1, keepdims=True)
    np.exp(draw, out=draw)
    draw /= draw.sum(axis=1, keepdims=True)
    matrix = np.zeros((n, len(alpha)))
    matrix[:, positive] = draw
    return matrix


def load_kernel(build):
    binary = os.environ.get("VMEL_E04_NATIVE_LIBRARY")
    if binary:
        lib = Path(binary)
        proof = json.loads(lib.with_suffix(".json").read_text())
        if sha256(HERE / "swaps.cpp") != proof["source_sha256"] or sha256(lib) != proof["binary_sha256"]:
            raise ValueError("precompiled exchange kernel differs from its source or binary manifest")
    else:
        lib = build / "e04-swaps.so"
        subprocess.run(["c++", "-O3", "-std=c++17", "-fPIC", "-shared", str(HERE / "swaps.cpp"),
                        "-o", str(lib)], check=True)
    native = ctypes.CDLL(str(lib))
    ints = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    byte = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    counters = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")
    native.e04_exchange.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ints, ints, ints, ints,
                                    ints, ints, ctypes.c_int, ints, ints, byte, counters]
    native.e04_exchange.restype = None
    native.e04_pair.argtypes = [ctypes.c_int, ctypes.c_int, ints, ints, ints, ctypes.c_int, ints, byte]
    native.e04_pair.restype = ctypes.c_int
    return native


class ExchangeSpace:
    def __init__(self, x, groups, arm, config, kernel):
        self.x, self.arm, self.kernel = x, arm, kernel
        self.rows = row_slots(x)
        self.cohorts = np.ascontiguousarray(groups, dtype=np.int32)
        self.ptr = np.ascontiguousarray(x.indptr, dtype=np.int32)
        self.bins = bin_slots(x, config)
        self.n_groups = int(groups.max()) + 1
        self.slots_group = self.cohorts[self.rows]
        key = self.slots_group if arm == "N2a" else 7 * self.slots_group + self.bins
        self.slot_order = np.argsort(key, kind="stable").astype(np.int32)
        sorted_key = key[self.slot_order]
        self.first = np.searchsorted(sorted_key, key, side="left").astype(np.int32)
        self.last = np.searchsorted(sorted_key, key, side="right").astype(np.int32)
        self.original_keys = self.rows.astype(np.int64) * x.shape[1] + x.indices
        maximum = species_profile(x)[1]
        self.dominant = x.data == maximum[self.rows]
        self.original_dominant_keys = self.original_keys[self.dominant]
        prevalence = np.bincount(x.indices, minlength=x.shape[1]) / x.shape[0]
        self.rare = prevalence[x.indices] <= config["n2_rare_prevalence"]
        self.group_fs = np.bincount(self.slots_group, minlength=self.n_groups)
        self.group_rs = np.bincount(self.cohorts, minlength=self.n_groups)

    def start(self, rng):
        return Chain(self, rng)


class Chain:
    def __init__(self, space, rng):
        self.space, self.rng = space, rng
        self.columns = np.ascontiguousarray(space.x.indices.copy(), dtype=np.int32)
        self.visited = np.zeros(len(self.columns), dtype=np.uint8)
        self.count = np.zeros((space.n_groups, 5), dtype=np.uint64)
        self.sweeps = 0

    def step(self, sweeps):
        s = self.space
        s.kernel.e04_exchange(int(self.rng.integers(2**63)), len(self.columns)*sweeps, len(self.columns),
                              s.rows, s.ptr, s.bins, s.slot_order, s.first, s.last, int(s.arm == "N2b"),
                              s.cohorts, self.columns, self.visited, self.count)
        self.sweeps += sweeps

    def matrix(self):
        s = self.space
        x = sparse.csr_matrix((s.x.data.copy(), self.columns.copy(), s.ptr.copy()), shape=s.x.shape)
        x.sort_indices()
        return x

    def diagnostics(self, per_cohort=False):
        s = self.space
        keys = s.rows.astype(np.int64) * s.x.shape[1] + self.columns
        new_support = ~np.isin(keys, s.original_keys, assume_unique=True)
        new_dominant = ~np.isin(keys[s.dominant], s.original_dominant_keys, assume_unique=True)
        changed = np.zeros(s.x.shape[0], dtype=bool)
        changed[s.rows[s.dominant][new_dominant]] = True
        rare_change = (self.columns[s.rare] != s.x.indices[s.rare])
        cohorts = [None]
        if per_cohort:
            cohorts += list(np.flatnonzero(s.group_rs))
        for c in cohorts:
            use_rows = slice(None) if c is None else s.cohorts == c
            use_slots = slice(None) if c is None else s.slots_group == c
            use_rare = slice(None) if c is None else s.slots_group[s.rare] == c
            counts = self.count.sum(axis=0) if c is None else self.count[c]
            attempts, lazy, within, checkerboard, rectangle = (int(a) for a in counts)
            rare_n = rare_change[use_rare].size
            yield dict(cohort_index=c, sweeps=self.sweeps, proposals=attempts, lazy=lazy,
                       within_row=within, checkerboard=checkerboard, rectangle=rectangle,
                       acceptance=(within + checkerboard + rectangle) / attempts if attempts else 0.,
                       support_loss=float(np.mean(new_support[use_slots])),
                       dominant_set_change=float(np.mean(changed[use_rows])),
                       rare_slots=rare_n, rare_slot_change=float(np.mean(rare_change[use_rare])) if rare_n else None,
                       slot_coverage=float(np.mean(self.visited[use_slots])))


def rhat_stat(draws):
    within = np.mean(np.var(draws, axis=1, ddof=1))
    n = draws.shape[1]
    between = n * np.var(draws.mean(axis=1), ddof=1)
    return float(np.sqrt(((n-1)*within + between) / (n*within))) if within > 0 else np.inf


def rank_normalize(draws):
    ranks = rankdata(draws.ravel(), method="average").reshape(draws.shape)
    return ndtri((ranks - .375) / (ranks.size + .25))


def diagnose(trace):
    """Split rank/folded R-hat and rank-based bulk ESS with initial monotone pairs."""
    trace = np.asarray(trace, dtype=float)
    m, n = trace.shape
    if not np.all(np.isfinite(trace)) or np.ptp(trace) == 0 or n < 8:
        return dict(status="undefined_or_constant_trace", rhat=None, ess=None, lag1=None)
    half = n // 2
    split = np.vstack((trace[:, :half], trace[:, -half:]))
    ranked = rank_normalize(split)
    rhat = max(rhat_stat(ranked), rhat_stat(rank_normalize(abs(split - np.median(split)))))
    centered = ranked - ranked.mean(axis=1, keepdims=True)
    cov = np.array([np.sum(centered[:, :half-lag] * centered[:, lag:], axis=1).mean() / half
                    for lag in range(half)])
    within = np.var(ranked, axis=1, ddof=1).mean()
    variance = (half-1) / half * within + np.var(ranked.mean(axis=1), ddof=1)
    ac = 1. - (within - cov) / variance
    ac[0] = 1.
    pair_sums = ac[:half//2*2].reshape(-1, 2).sum(axis=1)
    kept = []
    for pair in pair_sums:
        if pair <= 0:
            break
        kept.append(min(pair, kept[-1]) if kept else pair)
    tau = max(1., -1. + 2. * sum(kept))
    return dict(status="ok" if np.isfinite(rhat) else "infinite_rhat",
                rhat=rhat if np.isfinite(rhat) else None, ess=float(2*m*half/tau), lag1=float(ac[1]))


def chain_ensemble(x, groups, columns, arm, config, kernel, size_code):
    space = ExchangeSpace(x, groups, arm, config, kernel)
    chains = [space.start(rng_for(config, 4, int(arm == "N2b"), size_code, i))
              for i in range(config["n2_chains"])]
    margins = Margins(x, groups, config)
    logs, trace_records = [], []
    safe = False
    last = 0
    for warm in config["n2_warmup_sweeps"]:
        traces, endpoints, constraints = [], [], []
        for chain_number, chain in enumerate(chains):
            chain.step(max(0, warm-last))
            trial = []
            for sample in range(config["n2_diagnostic_draws"]):
                chain.step(config["n2_draw_spacing_sweeps"])
                diag = next(chain.diagnostics())
                focal = focal_abundance(chain.matrix(), columns)
                target = [r for r in pair_metrics(focal, thresholds=(.8,)) if r["metric"] in {"T_G","T_L"}]
                diag.update({r["metric"]: r["value"] for r in target})
                trial.append(diag)
                trace_records.append(dict(arm=arm, n=x.shape[0], warmup_ladder=warm,
                                          chain=chain_number, trace_index=sample, **diag))
            traces.append(trial)
            end = list(chain.diagnostics(per_cohort=True))
            constraint = margins.audit(chain.matrix(), arm)
            constraints.append(constraint)
            endpoints.append(end[0])
            for state in end:
                logs.append(dict(arm=arm, n=x.shape[0], warmup_ladder=warm, chain=chain_number,
                                 record="final_chain_state", **state))
            logs.append(dict(arm=arm, n=x.shape[0], warmup_ladder=warm, chain=chain_number,
                             record="constraint_check", **constraint))
        last = warm
        measures = ("T_G", "T_L", "support_loss", "dominant_set_change", "rare_slot_change")
        checks = {}
        for item in measures:
            metrics = diagnose([[entry[item] for entry in trace] for trace in traces])
            checks[item] = metrics
            logs.append(dict(arm=arm, n=x.shape[0], warmup_ladder=warm, record="mixing",
                             statistic=item, **metrics))
        required = [entry["status"] == "pass" for entry in constraints]
        required.extend(checks[item]["status"] == "ok" and checks[item]["rhat"] <= config["n2_max_rhat"]
                        and checks[item]["ess"] >= config["n2_min_ess"] for item in measures[:4])
        movement = (("acceptance","n2_min_acceptance"), ("support_loss","n2_min_support_loss"),
                    ("dominant_set_change","n2_min_dominant_set_change"), ("rare_slot_change","n2_min_rare_slot_change"))
        failures = [name for name, threshold in movement
                    if any(d[name] is not None and d[name] < config[threshold] for d in endpoints)]
        safe = all(required) and not failures
        logs.append(dict(arm=arm, n=x.shape[0], warmup_ladder=warm, record="gate",
                         status="pass" if safe else "insufficient_mixing_or_constraint_failure",
                         failing_movement=",".join(failures),
                         failing_trace=",".join(item for item in measures[:4] if checks[item]["status"] != "ok"
                                                or checks[item]["rhat"] > config["n2_max_rhat"]
                                                or checks[item]["ess"] < config["n2_min_ess"])))
        if safe:
            break
    return chains, margins, logs, trace_records, safe
