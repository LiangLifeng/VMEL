"""Sampling pools, frozen nested orders and known-identity isolation."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from core import rng_for, write_tsv
from splits import cohort_quota, identity_keys

MISSING = {"", "na", "unknown", "not_available", "unavailable"}


def known(value):
    return value.strip().lower() not in MISSING


def identity_components(rows, exact=None):
    parents = np.arange(len(rows))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    first = {}
    for i, row in enumerate(rows):
        keys = [k for k in identity_keys(row) if known(k[1])]
        if exact is not None:
            keys.append(("composition", exact[i]))
        for key in keys:
            parents[root(i)] = root(first.setdefault(key, i))
    return np.array([root(i) for i in range(len(rows))])


def composition_codes(matrix):
    keys = {}
    codes = []
    for start, stop in zip(matrix.indptr[:-1], matrix.indptr[1:], strict=True):
        key = (matrix.indices[start:stop].tobytes(), matrix.data[start:stop].tobytes())
        codes.append(keys.setdefault(key, len(keys)))
    return np.array(codes)


def first_per_code(pool, codes):
    _, first = np.unique(codes[pool], return_index=True)
    return pool[np.sort(first)]


def one_visit(pool, rows, rng):
    people = defaultdict(list)
    keep = []
    for i in pool:
        subject = rows[i]["subject"]
        if known(subject):
            people[subject].append(i)
        else:
            keep.append(i)
    return np.sort(np.append(np.asarray(keep, dtype=int),
                             [rng.choice(visits) for visits in people.values()])).astype(int)


def drop_related(pool, query, identity):
    return pool[~np.isin(identity[pool], np.unique(identity[query]))]


def quota_order(pool, rows, rng):
    within = cohort_quota([rows[i] for i in pool], len(pool), rng)
    return pool[within]


def sizes_for(capacity, levels, endpoint):
    if capacity == 0:
        return []
    sizes = {n for n in levels if n <= capacity}
    if endpoint or not sizes:
        sizes.add(capacity)
    return sorted(sizes)


@dataclass
class Pool:
    name: str
    population: np.ndarray
    method: str = "uniform_records"
    fixed_orders: tuple = ()

    def orders(self, config, rows, repeats, index, matched=False):
        if self.fixed_orders:
            return self.fixed_orders
        return tuple(self.order(config, rows, index, rep, matched) for rep in range(repeats))

    def order(self, config, rows, index, rep, matched):
        rng = rng_for(config, 12 if matched else 11, index, rep)
        if self.method == "source_quota":
            return quota_order(self.population, rows, rng)
        return rng.permutation(self.population)


def build_pools(frozen, exact, config):
    full = np.arange(len(frozen.rows))
    main = {"G": full, "H": full[frozen.cohorts == "inhouse_China"],
            "O": full[frozen.cohorts != "inhouse_China"]}
    assert len(main["H"]) == 10016 and len(main["O"]) == 9673
    assert np.array_equal(np.sort(np.r_[main["H"], main["O"]]), full)
    pools = [Pool(name, ix) for name, ix in main.items()]
    pools.append(Pool("Q", full, "source_quota"))
    for name, ix in main.items():
        pools.append(Pool(name + "_exact_unique", first_per_code(ix, exact), "uniform_exact_unique"))
        pools.append(Pool(name + "_one_visit",
                          one_visit(ix, frozen.rows, rng_for(config, 13, len(pools))),
                          "uniform_one_visit_known_unknown_retained"))
    for cohort in np.unique(frozen.cohorts):
        pools.append(Pool("C:" + cohort, full[frozen.cohorts == cohort]))
    for stem in ("one_per_verified_subject", "verified_subject_pooled"):
        orders = tuple(frozen.draws[f"{stem}_{j}_49"] for j in (1, 2, 3))
        pop = np.unique(np.concatenate(orders))
        pools.append(Pool("witness49:" + stem, pop, "frozen_49_witness", orders))
    return pools, main


def validate_orders(pool, orders):
    for order in orders:
        if len(np.unique(order)) != len(order) or not np.isin(order, pool.population).all():
            raise ValueError(f"duplicate or nonmember in sampled order {pool.name}")
        if not pool.fixed_orders and len(order) != len(pool.population):
            raise ValueError(f"incomplete permutation {pool.name}")


def identity_summary(out, frozen, main, identity):
    cross = np.intersect1d(identity[main["H"]], identity[main["O"]])
    rows = []
    for name, ix in main.items():
        rows.append(dict(pool=name, records=len(ix), known_subject_rows=sum(known(frozen.subjects[i]) for i in ix),
                         unknown_subject_rows=sum(not known(frozen.subjects[i]) for i in ix),
                         known_biosample_rows=sum(known(frozen.rows[i]["biosample"]) for i in ix),
                         identity_components=len(np.unique(identity[ix])), H_O_cross_components=len(cross),
                         records_in_H_O_cross_components=int(np.isin(identity[ix], cross).sum())))
    write_tsv(out / "identity_audit.tsv", rows)


def cohorts_per_prefix(cohorts, orders, sizes):
    for rep, order in enumerate(orders):
        for n in sizes:
            names, counts = np.unique(cohorts[order[:n]], return_counts=True)
            for name, count in zip(names, counts, strict=True):
                yield dict(repeat=rep, n=n, cohort=name, count=count)
