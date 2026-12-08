"""Whole-cohort holdouts with explicit identity grouping and matched sensitivity draws."""

from collections import defaultdict, deque

import numpy as np


def identity_keys(row):
    return tuple((field, row[field]) for field in ("subject", "biosample") if row[field])


def cohort_split(rows, cohort):
    """Separate a cohort and all rows connected by verified subject or specimen."""
    groups = defaultdict(list)
    keys = [identity_keys(row) for row in rows]
    for i, linked in enumerate(keys):
        for key in linked:
            groups[key].append(i)
    selected = np.array([row["cohort"] == cohort for row in rows])
    evaluation = np.flatnonzero(selected)
    if not len(evaluation):
        raise ValueError(f"empty holdout cohort: {cohort}")
    held = selected.copy()
    queue = deque(evaluation)
    visited = set()
    while queue:
        row = queue.popleft()
        for key in keys[row]:
            if key not in visited:
                visited.add(key)
                for match in groups[key]:
                    if not held[match]:
                        held[match] = True
                        queue.append(match)
    train = np.flatnonzero(~held)
    related = np.flatnonzero(held & ~selected)
    if not len(train):
        raise ValueError(f"no training profiles after identity grouping: {cohort}")
    train_keys = {key for i in train for key in keys[i]}
    hold_keys = {key for i in np.flatnonzero(held) for key in keys[i]}
    if train_keys & hold_keys:
        raise ValueError("verified subject or sample identity crosses the holdout boundary")
    return train, evaluation, related


def cohort_quota(rows, n, rng):
    cohorts = defaultdict(list)
    for i, row in enumerate(rows):
        cohorts[row["cohort"]].append(i)
    members = [rng.permutation(cohorts[name]) for name in rng.permutation(sorted(cohorts))]
    order = [pool[i] for i in range(max(map(len, members))) for pool in members if i < len(pool)]
    return np.asarray(order[:n], dtype=int)


def sensitivity_draws(rows, unique, config):
    n = len(rows)
    count = min(config["sensitivity_size"], n, len(unique))
    subjects = defaultdict(list)
    for i, row in enumerate(rows):
        if row["subject"]:
            subjects[row["subject"]].append(i)
    known = np.asarray([i for visits in subjects.values() for i in visits], dtype=int)
    for repeat in range(1, config["sensitivity_repeats"] + 1):
        generator = np.random.default_rng(config["seed"] + 991 * repeat)
        pool = generator.permutation(n)
        for size in config["sizes"]:
            if size < n:
                yield "pooled_scale", repeat, pool[:size]
        yield "cohort_quota", repeat, cohort_quota(rows, count, generator)
        yield "one_per_exact_composition", repeat, generator.choice(unique, count, replace=False)
        if repeat == 1:
            yield "one_per_exact_composition_full", repeat, generator.permutation(unique)
            yield "pooled_at_unique_size", repeat, pool[:len(unique)]
        if len(subjects) > max(config["sensitivity_dimensions"]):
            yield "one_per_verified_subject", repeat, np.array([generator.choice(subjects[key]) for key in sorted(subjects)])
            yield "verified_subject_pooled", repeat, generator.choice(known, len(subjects), replace=False)
