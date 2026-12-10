"""Read back the E04-R1.1 delivery and verify independent output invariants."""

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream,delimiter="\t"))


def verify(root, expected_sha):
    manifest = json.loads((root/"sampling_manifest.json").read_text())
    assert manifest["source_commit"] == expected_sha and manifest["status"] == "pass"
    assert manifest["shape"] == [19689,2102] and manifest["nnz"] == 276041
    assert set(manifest["files"]) == {p.name for p in root.iterdir()} - {"sampling_manifest.json"}
    for name, proof in manifest["files"].items():
        path = root/name
        assert path.stat().st_size == proof["bytes"]
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream,"sha256").hexdigest() == proof["sha256"]
    params = json.loads((root/"parameters.json").read_text())
    pilot = manifest["run"] == "pilot"
    assert manifest["null"]["repetitions"] == params["n2b_pilot" if pilot else "n2b_full"]
    grids = table(root/"coverage_summary.tsv")
    for b in params["grid_bins"]:
        for group in ("G","H","O","Q"):
            rows = [r for r in grids if r["pool"]==group and int(r["grid"])==b
                    and r["reference"]=="global_records" and r["metric"]=="voxel_1" and r["stratum"]=="all"]
            assert rows
            last = max(rows,key=lambda r:int(r["n"]))
            if not pilot:
                assert int(last["n"]) == {"G":19689,"H":10016,"O":9673,"Q":19689}[group]
                assert int(last["n_defined"]) == 100
                if group in ("G","Q"):
                    assert float(last["median"]) == 1.
    theory = [r for r in grids if r["theory_mean"]]
    assert theory and all(r["theory_status"] == "pass" and not r["theory_reason"] for r in theory)
    missing_theory = [r for r in grids if not r["theory_mean"]]
    assert missing_theory and all(r["theory_status"] == "not_applicable" and r["theory_reason"]
                                  for r in missing_theory)
    with np.load(root/"fullspace_indices.npz") as archive:
        domains = {key.split("/")[0] for key in archive.files}
        for domain in domains:
            test = archive[domain+"/query"]
            a = archive[domain+"/calibration_queries"]
            b = archive[domain+"/calibration_anchors"]
            assert not len(np.intersect1d(test,np.r_[a,b])) and not len(np.intersect1d(a,b))
            for key in archive.files:
                if key.startswith(domain+"/") and key.endswith("/train_orders"):
                    assert not np.isin(archive[key],test).any()
    cuts = table(root/"saturation_thresholds.tsv")
    assert all(r["status"] != "reached" or int(r["minimum_n"]) <= int(r["max_evaluated_n"]) for r in cuts)
    pairs = table(root/"cohort_size_matched.tsv")
    for cohort, actual in (("PRJNA1219227",2),("PRJEB37731",267),("PRJEB74625",135)):
        values = [r for r in pairs if r["cohort"]==cohort and r["metric"]=="E01_count"]
        assert {r["comparator"] for r in values} == {"G","H","O","Q","G_one_visit"}
        assert all(float(r["actual"]) == actual and r["status"]=="ok" for r in values)
    for name in ("landscape_rarefaction","fullspace_representativeness","density_residual_convergence","matched_cohort_comparison"):
        with (root/(name+".png")).open("rb") as stream:
            assert stream.read(8) == b"\x89PNG\r\n\x1a\n"
    html = (root/"landscape_coverage_3d.html").read_text()
    assert "%%LANDSCAPE_DATA%%" not in html and "http://" not in html and "https://" not in html
    data = json.loads(html.split('<script type="application/json" id="data">',1)[1].split("</script>",1)[0])
    assert len(data["points"]) == 1296 and len(data["draws"]) >= 12
    assert all(len(d["covered"]) == len(data["points"]) for d in data["draws"])
    return dict(status="pass",sha=expected_sha,mode=manifest["run"],files_verified=len(manifest["files"]),
                analytic_expectations_checked=len(theory),coverage_summaries=len(grids),saturation_rows=len(cuts))


if __name__=="__main__":
    print(json.dumps(verify(Path(sys.argv[1]),sys.argv[2]),indent=2))
