"""Track density, signed residuals and finite-sample cohort comparisons."""

from collections import defaultdict

import numpy as np
from scipy.stats import hypergeom

from core import METRICS, PAIR_NAMES, rng_for, summarize, write_tsv
from field import count_cells
from grid_analysis import coverage, prefix_counts, total_variation
from null_audit import gradient_counts, measured_gradients
from sampling import Pool, drop_related, one_visit, sizes_for


def expected_count(expected, rows, weights=None):
    table = expected[rows]
    if weights is not None:
        return np.asarray(weights @ table).ravel()
    return np.asarray(table.sum(axis=0)).ravel()


def labelled_counts(values, labels, count):
    return np.bincount(labels, weights=values, minlength=count)


def delta_error(delta, reference, support):
    change = np.abs(delta - reference).sum()
    same = (np.sign(delta) == np.sign(reference)) & (np.abs(reference) > 1e-14)
    mass = abs(reference).sum()
    xy, yy = delta[support], reference[support]
    correlation = float(np.corrcoef(xy, yy)[0,1]) if len(xy) >= 2 and np.ptp(xy)>1e-14 and np.ptp(yy)>1e-14 else None
    return dict(delta_L1=change, delta_L1_half_pp=50*change, delta_correlation=correlation,
                reference_mass_sign_agreement=float(np.abs(reference[same]).sum()/mass) if mass > 1e-14 else None,
                active_cell_count=int(support.sum()))


class Landscape:
    def __init__(self, region, expected, real_flags, null_flags, frozen, config):
        self.bounds, self.bins, self.labels, self.names, self.cells = region[:5]
        self.expected = expected
        self.frozen = frozen
        self.config = config
        self.real_flags = real_flags
        self.null_flags = np.ascontiguousarray(null_flags.swapaxes(0,1))
        self.all_rows = np.arange(len(self.cells))
        self.repeats = len(null_flags)
        self.refs = {}
        self.global_ref = self.reference(self.all_rows)

    def reference(self, members, weights=None):
        observed = self.counts(members, weights)
        null = expected_count(self.expected,members,weights)
        on, od = gradient_counts(self.real_flags[members],weights)
        nn, nd = gradient_counts(self.null_flags[members],weights,axis=0)
        estimates = measured_gradients(on, od, nn, nd)
        n = len(members) if weights is None else float(weights.sum())
        return observed / n, null / n, estimates

    def counts(self, members, weights=None):
        if weights is None:
            return count_cells(self.cells[members], self.bins)
        return np.bincount(self.cells[members],weights=weights,minlength=self.bins**3+1)

    def sample_parts(self, order, sizes):
        obs = np.zeros(self.bins**3+1, dtype=np.int64)
        sim = np.zeros_like(obs, dtype=float)
        on, od = np.zeros(3,dtype=np.int64), np.zeros(3,dtype=np.int64)
        nn, nd = np.zeros((self.repeats,3),dtype=np.int64), np.zeros((self.repeats,3),dtype=np.int64)
        start = 0
        for n in sizes:
            new = order[start:n]
            obs += self.counts(new)
            sim += expected_count(self.expected,new)
            inc_n, inc_d = gradient_counts(self.real_flags[new])
            on += inc_n
            od += inc_d
            inc_n, inc_d = gradient_counts(self.null_flags[new],axis=0)
            nn += inc_n
            nd += inc_d
            if obs.sum() != n or not np.isclose(sim.sum(),n,rtol=3e-13):
                raise ValueError("real or N2b slice denominator changed")
            yield n, obs, sim, measured_gradients(on,od,nn,nd)
            start = n

    def compare(self, n, obs, sim, estimates, reference, zone_ref):
        prob, expected_prob, ref_grad = reference
        p, q = obs/n, sim/n
        delta, ref = p-q, prob-expected_prob
        union = (p + q + prob + expected_prob) > 0
        assert abs(delta.sum()) < 2e-13
        obs_region = labelled_counts(obs,self.labels,len(self.names))
        sim_region = labelled_counts(sim,self.labels,len(self.names))
        reference_region = labelled_counts(prob,self.labels,len(self.names))
        reference_null_region = labelled_counts(expected_prob,self.labels,len(self.names))
        residual = dict(n=n, method="full_null_slice", null_draws=self.repeats, **delta_error(delta,ref,union))
        for j, region in enumerate(self.names):
            residual[region+"_count"] = obs_region[j]
            residual[region+"_N2b_expected_count"] = sim_region[j]
            residual[region+"_mass"] = obs_region[j] / n
            residual[region+"_delta_pp"] = (obs_region[j]-sim_region[j]) * (100/n)
            residual[region+"_reference_mass"] = reference_region[j]
            residual[region+"_reference_delta_pp"] = (reference_region[j] - reference_null_region[j]) * 100
            residual[region+"_delta_bias_pp"] = residual[region+"_delta_pp"] - residual[region+"_reference_delta_pp"]
        residual.update(estimates)
        for key in METRICS:
            value, full_value = estimates[key+"_delta_pp"], ref_grad[key+"_delta_pp"]
            residual[key+"_delta_bias_pp"] = value - full_value if value is not None and full_value is not None else None
        return dict(residual, reference=zone_ref)


def add_density_rows(residual, names):
    meta = {key: residual[key] for key in ("pool", "reference", "grid", "n", "repeat")}
    rows = []
    for region in names:
        rows.append(dict(meta, metric=region+"_mass", value=residual[region+"_mass"],
                         reference_value=residual[region+"_reference_mass"],
                         numerator=residual[region+"_count"], denominator=residual["n"],
                         comparison="empirical_reference_includes_draw"))
    for key in METRICS:
        rows.append(dict(meta, metric=key, value=residual[key], numerator=residual.get(key+"_numerator"),
                         denominator=residual.get(key+"_denominator"), threshold=.8,
                         comparison="empirical_reference_includes_draw"))
    return rows


def pool_residual(land, pools, orders, levels, endpoint):
    base_rows, density = [], []
    cohorts = land.frozen.cohorts
    names, group, sizes = np.unique(cohorts,return_inverse=True,return_counts=True)
    source_weights = 1 / (len(names)*sizes[group])
    for pool in pools:
        name = pool.name
        dataset = orders[name]
        n_values = sizes_for(len(dataset[0]),levels,endpoint)
        ref_name = "own_equal_source_weight" if name == "Q" else "own_records"
        pool_ref = land.reference(pool.population, source_weights if name == "Q" else None)
        for rep, order in enumerate(dataset):
            for n, obs, sim, gradients in land.sample_parts(order,n_values):
                trial = dict(pool=name, n=n, grid=land.bins, repeat=rep, sampling_method=pool.method)
                for rname, ref in (("global_records",land.global_ref),(ref_name,pool_ref)):
                    item = dict(trial, **{k:v for k,v in land.compare(n,obs,sim,gradients,ref,rname).items() if k!="n"})
                    base_rows.append(item)
                    if rname == "global_records" and name in ("G","H","O","Q"):
                        density.extend(add_density_rows(item,land.names))
        print(f"Finished {name} residual prefixes", flush=True)
    return base_rows, density


def independent_density(frozen, cells, comparisons, inventory, identity, levels, config, reps, out):
    bins = config["primary_grid"]
    rows, saved = [], {}
    for case,(query_name, donor_name, query, donor, sizes) in enumerate(comparisons):
        if query_name not in ("G","H","O"):
            continue
        prob = count_cells(cells[query], bins) / len(query)
        shuffled = [rng_for(config,41,case,rep).permutation(donor) for rep in range(reps)]
        saved[f"fixed_witness/{query_name}/{donor_name}/orders"] = shuffled
        saved[f"fixed_witness/{query_name}/{donor_name}/n"] = sizes
        for rep, order in enumerate(shuffled):
            for n, observed in prefix_counts(cells,order,sizes,bins):
                rows.append(dict(pool=donor_name, reference=query_name, grid=bins, n=n, repeat=rep,
                                 comparison="fixed_identity_disjoint_witness", n_eval=len(query),
                                 metric="TV", value=total_variation(observed/n,prob)))
    for q_case, q_name in enumerate(("H","O")):
        donor_name = "O" if q_name == "H" else "H"
        source = inventory[q_name]
        generator = rng_for(config,42,q_case)
        component_order = generator.permutation(np.unique(identity[source]))
        component_rank = np.empty(len(identity),dtype=int)
        component_rank[component_order] = np.arange(len(component_order))
        ordered = source[np.argsort(component_rank[identity[source]],kind="stable")]
        midpoint = len(ordered) // 2
        midpoint = np.searchsorted(component_rank[identity[ordered]],component_rank[identity[ordered[midpoint]]],side="left")
        left, right = ordered[:midpoint], ordered[midpoint:]
        cross = drop_related(inventory[donor_name],right,identity)
        common = sizes_for(min(len(left),len(right),len(cross)),levels,True)
        options = ((q_name,left),(donor_name,cross))
        if not common:
            continue
        saved[f"equal_n/{q_name}/evaluation_pool"] = right
        saved[f"equal_n/{q_name}/same_source_pool"] = left
        saved[f"equal_n/{q_name}/cross_source_pool"] = cross
        saved[f"equal_n/{q_name}/n"] = common
        assert not set(identity[right]).intersection(identity[np.r_[left,cross]])
        for rep in range(reps):
            query = rng_for(config,43,q_case,rep).permutation(right)
            reference = {n: counts.copy()/n for n,counts in prefix_counts(cells,query,common,bins)}
            for a_case, (name, donor) in enumerate(options):
                order = rng_for(config,44,q_case,a_case,rep).permutation(donor)
                for n, counts in prefix_counts(cells,order,common,bins):
                    rows.append(dict(pool=name, reference=q_name, grid=bins, n=n, repeat=rep, n_eval=n,
                                     comparison="equal_n_identity_disjoint_split",metric="TV",
                                     value=total_variation(counts/n,reference[n])))
    pair = defaultdict(dict)
    differences = defaultdict(list)
    for row in rows:
        if row["reference"] in ("H","O"):
            pair[row["comparison"],row["reference"],row["n"],row["repeat"]][row["pool"]] = row["value"]
    for (mode,reference,n,_), values in pair.items():
        if len(values) == 2:
            cross = "O" if reference == "H" else "H"
            differences[mode,reference,n].append(values[cross] - values[reference])
    write_tsv(out/"independent_TV_matched_differences.tsv",
              (dict(comparison=mode,query_domain=reference,n=n,contrast="cross_minus_within",**summarize(values))
               for (mode,reference,n),values in differences.items()))
    np.savez_compressed(out/"tv_split_indices.npz", **{key:np.asarray(a) for key,a in saved.items()})
    return rows


def cohort_matching(land, frozen, inventory, identity, config, reps, out):
    rows, summary, saved = [], [], {}
    measures = ["E01_count","E01_N2b_expected_count","E01_delta_pp","E02_delta_pp","D01_delta_pp","D02_delta_pp",
                "T_L","T_G","T_L_delta_pp","T_G_delta_pp","voxel_1","mass_1","TV"]
    measures += [f"{region}_mass" for region in ("E01", "E02", "D01", "D02")]
    measures += [column for pair in PAIR_NAMES for column in (pair, pair+"_numerator", pair+"_denominator")]
    primary = config["cohort_witnesses"]
    cohort_names = list(dict.fromkeys([*primary, *np.unique(frozen.cohorts)]))
    for j, cohort in enumerate(cohort_names):
        if cohort == "inhouse_China":
            continue
        target = np.flatnonzero(frozen.cohorts == cohort)
        n = len(target)
        global_loo = drop_related(inventory["G"],target,identity)
        ref = land.counts(global_loo) / len(global_loo)
        _, obs, null, grad = next(land.sample_parts(target,[n]))
        info = dict(cohort=cohort,n=n,grid=land.bins,null_draws=land.repeats,method="full_null_slice",
                    coverage_reference="G_excluding_target_and_known_related")
        actual = dict(land.compare(n,obs,null,grad,land.global_ref,"global_records"),
                      **coverage(obs,ref,1),TV=total_variation(obs/n,ref))
        exact_count = int(actual["E01_count"])
        if cohort in primary and (n,exact_count) != {"PRJNA1219227":(698,2),"PRJEB37731":(1316,267),
                                                     "PRJEB74625":(1272,135)}[cohort]:
            raise ValueError(f"cohort witness failed the archived {cohort} E01 denominator")
        rows.append(dict(info, comparator="observed_target", repeat=None,
                         **{key:actual[key] for key in measures}))
        potential = {name:drop_related(inventory[name],target,identity)
                     for name in ("H","O","G") if cohort in primary or name == "G"}
        if cohort in primary:
            potential["Q"] = potential["G"]
            potential["G_one_visit"] = one_visit(potential["G"],frozen.rows,rng_for(config,45,j))
        for k, (name, donor) in enumerate(potential.items()):
            method = "source_quota" if name == "Q" else "uniform_records"
            comparator = Pool(name,donor,method)
            control = dict(info,comparator=name,donor_capacity=len(donor), sampling=method,
                           known_identity_excluded=True)
            if len(donor) < n:
                summary.append(dict(control,status="insufficient_pool",n_defined=0,metric="E01_count",actual=exact_count))
                continue
            orders = comparator.orders(config,frozen.rows,reps,j*10+k,matched=True)
            saved[f"{cohort}/{name}"] = np.asarray([order[:n] for order in orders])
            donor_e01 = int(np.count_nonzero(land.names[land.labels[land.cells[donor]]] == "E01"))
            probability = float(hypergeom.cdf(exact_count,len(donor),donor_e01,n)) if name not in ("Q","G_one_visit") else None
            log10_probability = (float(hypergeom.logcdf(exact_count,len(donor),donor_e01,n))/np.log(10)
                                 if probability is not None else None)
            values = defaultdict(list)
            for rep, order in enumerate(orders):
                _, obs, null, grad = next(land.sample_parts(order,[n]))
                result = dict(land.compare(n,obs,null,grad,land.global_ref,"global_records"),
                              **coverage(obs,ref,1),TV=total_variation(obs/n,ref))
                present = {key:result[key] for key in measures}
                rows.append(dict(control,repeat=rep,**present))
                for key,value in present.items():
                    if value is not None:
                        values[key].append(value)
            for metric in measures:
                val = values[metric]
                measurement = actual[metric]
                summary.append(dict(control,status="ok",metric=metric, actual=measurement,**summarize(val),
                                    sample_fraction_le_observed=np.mean(np.asarray(val) <= measurement)
                                    if measurement is not None and val else None,
                                    donor_E01=donor_e01 if metric=="E01_count" else None,
                                    hypergeometric_reference_probability_le_actual=probability if metric=="E01_count" else None,
                                    hypergeometric_log10_probability=log10_probability if metric=="E01_count" else None))
    write_tsv(out/"cohort_size_matched.tsv",summary)
    write_tsv(out/"cohort_matched_replicates.tsv",rows)
    np.savez_compressed(out/"cohort_matched_indices.npz",**saved)


def summarize_density(rows, config):
    grouped = defaultdict(list)
    keys = ("pool","reference","grid","comparison","n","metric")
    for row in rows:
        if row["value"] is not None:
            grouped[tuple(row[key] for key in keys)].append(row["value"])
    curves = defaultdict(list)
    for key, values in grouped.items():
        info = dict(zip(keys,key,strict=True))
        stats = dict(info,**summarize(values))
        if info["metric"] == "TV":
            stats.update({f"fraction_le_{t:.2f}":np.mean(np.asarray(values)<=t) for t in config["tv_targets"]})
        curves[key[:4] + key[5:]].append(stats)
    cuts = []
    for curve in curves.values():
        curve.sort(key=lambda row:row["n"])
        if curve[0]["metric"] != "TV":
            continue
        for left,right in zip(curve[:-1],curve[1:],strict=True):
            right["mean_improvement_per_1000"] = 1000*(left["mean"]-right["mean"])/(right["n"]-left["n"])
        for target in config["tv_targets"]:
            fraction = f"fraction_le_{target:.2f}"
            first = next((r for r in curve if r[fraction] >= config["repeat_target"]),None)
            med = next((r["n"] for r in curve if r["median"]<=target),None)
            cuts.append(dict({k:curve[0][k] for k in ("pool","reference","grid","comparison","metric")},
                             stratum="all",target=target,required_repeat_fraction=config["repeat_target"],
                             minimum_n=first["n"] if first else "not_reached",
                             median_crossing=med or "not_reached",attained_fraction=first[fraction] if first else None,
                             max_evaluated_n=curve[-1]["n"],max_n_median=curve[-1]["median"],
                             status="reached" if first else "not_reached"))
    return [row for curve in curves.values() for row in curve], cuts
