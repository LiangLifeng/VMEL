"""Replay the accepted E04-B null and locate signed composition and spatial residuals."""

from collections import defaultdict
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parent
E04 = HERE.parent / "e04"
sys.path.insert(0, str(E04))
from core import (PAIR_NAMES, THRESHOLDS, file_records, focal_abundance, gradient_values, pair_metrics,
                  read_tsv, sha256, write_json, write_tsv)
from nulls import chain_ensemble, load_kernel
from run import arguments, joint_count, load_frozen
from field import CompositionMass, count_cells, grid_index
from summaries import composition_tables, spatial_tables


def checked_metrics(stage, metrics, observed, iteration):
    for found in metrics:
        key = (observed, iteration, found["metric"], found["threshold"])
        expected = stage[key]
        for field in ("n", "numerator", "denominator", "n_double_zero", "n_empty"):
            if field in found and int(expected[field]) != found[field]:
                raise ValueError(f"E04 count did not reproduce: {key} {field}")
        actual = found["value"]
        archived = float(expected["value"]) if expected["value"] else None
        if actual != archived or found["status"] != expected["status"]:
            raise ValueError(f"E04 composition statistic did not reproduce: {key}")


def identical_csr(first, second):
    return first.shape == second.shape and all(np.array_equal(getattr(first,key),getattr(second,key))
                                               for key in ("indptr","indices","data"))


def n2b_stream(frozen, x, groups, legacy, build, repetitions, pilot):
    if pilot:
        yield sparse.load_npz(legacy/"witness_inputs/rep-000.npz").tocsr()
        return
    kernel = load_kernel(build)
    chains, margins, audit, _, passed = chain_ensemble(x, groups, frozen.focal_columns,
                                                       "N2b",frozen.config,kernel,x.shape[0])
    if not passed:
        raise ValueError("the archived N2b mixing gate did not reproduce")
    historical_gate = [r for r in read_tsv(legacy/"null_chain_diagnostics.tsv") if r["record"]=="gate"]
    replay_gate = [r for r in audit if r["record"]=="gate"]
    if [(int(r["warmup_ladder"]),r["status"]) for r in historical_gate] != \
       [(r["warmup_ladder"],r["status"]) for r in replay_gate]:
        raise ValueError("N2b warm-up history differs from E04")
    write_tsv(build/"replay_warmup.tsv", replay_gate)
    for iteration in range(repetitions):
        chain = chains[iteration % len(chains)]
        chain.step(frozen.config["n2_draw_spacing_sweeps"])
        candidate = chain.matrix()
        check = margins.audit(candidate,"N2b")
        if check["status"] != "pass":
            raise ValueError(f"N2b constraint failed after replay draw {iteration}")
        if iteration < 20:
            witness = sparse.load_npz(legacy/f"witness_inputs/rep-{iteration:03d}.npz").tocsr()
            if not identical_csr(candidate,witness):
                raise ValueError(f"Sparse E04 witness did not reproduce for draw {iteration}")
        yield candidate


def n2b_provenance(root, legacy, pilot, repetitions, frozen, n):
    manifest_path = root/"delivery-1040025/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    published = json.loads((E04/"results/manifest.json").read_text())
    if sha256(manifest_path) != published["delivery_manifest_sha256"]:
        raise ValueError("E04 delivery manifest differs from the published digest")
    receipt_path = legacy/"stage.json"
    relative = str(receipt_path.relative_to(root))
    if sha256(receipt_path) != manifest["run_receipts"][relative]["sha256"]:
        raise ValueError("E04 N2b stage receipt changed")
    stage = json.loads(receipt_path.read_text())
    if (stage["status"] != "pass" or stage["valid"] != repetitions or stage["n"] != n
            or stage["parameters_sha256"] != sha256(E04/"parameters.json")
            or not pilot and not stage["retained_mixing_pass"]):
        raise ValueError("expected the accepted E04 N2b evidence")
    return dict(e04_delivery_sha256=sha256(manifest_path), e04_stage_sha256=sha256(receipt_path),
                e03b_reference_sha256=sha256(frozen.b_file("geometry/fixed_reference.npz")),
                e03c_closed_sha256=frozen.input_manifest["files"]["closed_csr.npz"]["sha256"],
                e04_pair_archive_sha256=sha256(legacy/"null_replicate_metrics.tsv"),
                e04_joint_archive_sha256=sha256(legacy/"pair_joint_histograms.npz"))


def primary_band_flux(focal, cell, bins, threshold):
    """Each row of the array sums to the pair's conditional middle fraction."""
    counts = np.zeros((len(PAIR_NAMES),bins**3 + 1))
    for i,(_,total,ratio) in enumerate(gradient_values(focal)):
        eligible = (total>=threshold) & np.isfinite(ratio)
        if not np.any(eligible):
            return None
        middle = eligible & (ratio>=.2) & (ratio<.8)
        counts[i] = count_cells(cell[middle],bins) / eligible.sum()
    return counts


def analyse(frozen, upstream, directory, pilot, commit, configuration):
    started = monotonic()
    directory.mkdir()
    review = directory/"review"
    review.mkdir()
    bounds_ref = frozen.real_coords["hellinger"][:, :3]
    bounds = np.vstack((bounds_ref.min(axis=0),bounds_ref.max(axis=0)))
    grids = configuration["grid_sizes"]
    main = configuration["primary_grid"]
    arm = "pilot-2000-N2b" if pilot else "full-N2b"
    legacy = upstream/arm
    positions = frozen.draws["pooled_scale_1_2000"] if pilot else np.arange(len(bounds_ref))
    x = frozen.x[positions]
    n, p = x.shape
    requested = frozen.config["pilot_repeats"] if pilot else frozen.config["full_repeats"]
    repetitions = 1 if pilot else requested
    sources = n2b_provenance(upstream,legacy,pilot,requested,frozen,n)
    observed_focal = focal_abundance(x,frozen.focal_columns)
    observed_metrics = pair_metrics(observed_focal)
    verified = {(row["arm"],int(row["replicate"]),row["metric"],float(row["threshold"])):row
                for row in read_tsv(legacy/"null_replicate_metrics.tsv")}
    checked_metrics(verified,observed_metrics,"observed",0)
    actual = frozen.project(x)[:, :3]
    if not np.allclose(actual,bounds_ref[positions],rtol=0,atol=3e-12):
        raise ValueError("frozen Hellinger coordinates did not reproduce")
    real_grid = {k:grid_index(bounds_ref[positions],bounds,k) for k in grids}
    real_counts = {k:count_cells(real_grid[k],k) for k in grids}
    sim_counts = {k:np.empty((repetitions,k**3 + 1),dtype=np.int32) for k in grids}
    real_mass, null_mass = CompositionMass(main,p), CompositionMass(main,p)
    real_mass.add(x,real_grid[main])
    membership = dict(frozen.scopes) if not pilot else {}
    if not pilot:
        membership.pop("all")
        is_inhouse = frozen.cohorts == "inhouse_China"
        if np.any(is_inhouse):
            membership["inhouse_China"] = np.flatnonzero(is_inhouse)
            membership["outside_inhouse_China"] = np.flatnonzero(~is_inhouse)
    scopes = {name:(ix,count_cells(real_grid[main][ix],main),
                    np.empty((repetitions,main**3+1),dtype=np.int32)) for name,ix in membership.items()}
    observed_joint = joint_count(observed_focal,np.ones(n,dtype=bool))
    simulator_joint = np.empty((repetitions,*observed_joint.shape),dtype=np.int32)
    pair_reference = defaultdict(list)
    threshold = configuration["composition_band_threshold"]
    observed_flux = primary_band_flux(observed_focal,real_grid[main],main,threshold)
    simulated_flux = np.zeros_like(observed_flux) if observed_flux is not None else None
    valid_flux = 0

    for j,matrix in enumerate(n2b_stream(frozen,x,frozen.groups[positions],legacy,directory,repetitions,pilot)):
        focal = focal_abundance(matrix,frozen.focal_columns)
        metrics = pair_metrics(focal)
        checked_metrics(verified,metrics,"N2b",j)
        for row in metrics:
            pair_reference[row["metric"],row["threshold"]].append(row)
        simulator_joint[j] = joint_count(focal,np.ones(n,dtype=bool))
        coords = frozen.project(matrix)[:, :3]
        for k in grids:
            cell = grid_index(coords,bounds,k)
            sim_counts[k][j] = count_cells(cell,k)
            if k == main:
                primary = cell
        null_mass.add(matrix,primary)
        for indices,_,stored in scopes.values():
            stored[j] = count_cells(primary[indices],main)
        flux = primary_band_flux(focal,primary,main,threshold)
        if simulated_flux is not None and flux is not None:
            simulated_flux += flux
            valid_flux += 1
        if (j+1) % 25 == 0 or j+1 == repetitions:
            print(f"Replayed N2b {j+1}/{repetitions}",flush=True)

    with np.load(legacy/"pair_joint_histograms.npz") as npz:
        if not np.array_equal(observed_joint,npz["observed"]):
            raise ValueError("observed E04 joint distribution differed")
        if not pilot and not np.array_equal(simulator_joint.sum(axis=0),npz["simulated"]):
            raise ValueError("the aggregate E04 N2b joint distributions differed")
    for k in grids:
        if real_counts[k].sum()!=n or not np.all(sim_counts[k].sum(axis=1)==n):
            raise ValueError("grid overflow or denominator accounts are incomplete")
    real_mass.verify(real_counts[main])
    null_mass.verify(sim_counts[main].sum(axis=0))
    composition_tables(review, observed_metrics, pair_reference, observed_joint, simulator_joint,n,configuration)
    structure = spatial_tables(review, directory, frozen, bounds, real_counts, sim_counts, real_mass, null_mass,
                               scopes, observed_flux, simulated_flux / valid_flux if valid_flux else None, configuration)
    write_json(directory/"manifest.json",
               dict(commit=commit, method="R1-A/B", pilot=pilot, n=n, p=p, repetitions=repetitions,
                    checked_archived_csr=1 if pilot else 20, checked_archived_gradient_repeats=repetitions,
                    checked_archived_aggregate_histogram=not pilot, parameters=configuration,
                    E04_inputs=sources, elapsed_seconds=monotonic()-started, **structure,
                    files=file_records(directory,sorted(p for p in directory.rglob("*") if p.is_file()))))
    print(f"R1-A/B passed with {n} profiles, {repetitions} certified N2b draws",flush=True)


def main():
    parser = arguments()
    parser.add_argument("--e04-run",type=Path,required=True)
    parser.add_argument("--commit",required=True)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    frozen = load_frozen(args)
    configuration = json.loads((HERE/"parameters.json").read_text())
    analyse(frozen,args.e04_run,args.output,args.pilot,args.commit,configuration)


if __name__ == "__main__":
    main()
