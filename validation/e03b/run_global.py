#!/usr/bin/env python3
"""Run or resume the auditable E03-B analysis stages in a fixed output directory."""

import argparse
import json
import os
import platform
from pathlib import Path
from time import monotonic

import numpy as np
import scipy

from audit import audit
from common import sha256, write_json
from ecology import characterize
from geometry import geometry
from robustness import robustness


STAGES = ("audit", "geometry", "analysis", "robustness", "figures")
DEPENDENCIES = {"audit": (), "geometry": ("audit",), "analysis": ("audit", "geometry"),
                "robustness": ("audit", "geometry"), "figures": STAGES[:-1]}


def execute(args):
    config = json.loads(args.config.read_text())
    args.output.mkdir(exist_ok=True, parents=True)
    folders = {stage: args.output / stage for stage in STAGES}
    configuration = sha256(args.config)
    target_stages = STAGES if args.stage == "all" else (args.stage,)
    for stage in target_stages:
        for dependency in DEPENDENCIES[stage]:
            marker = json.loads((folders[dependency] / "stage.json").read_text())
            if marker["config_sha256"] != configuration or marker["source_commit"] != args.source_commit:
                raise ValueError("configuration or candidate differs from completed inputs")
        target = folders[stage]
        target.mkdir(exist_ok=False)
        start = monotonic()
        if stage == "audit":
            audit(config, target)
        elif stage == "geometry":
            geometry(config, folders["audit"], target, args.workers)
        elif stage == "analysis":
            characterize(config, folders["audit"], folders["geometry"], target)
        elif stage == "robustness":
            robustness(config, folders["audit"], folders["geometry"], target, args.workers)
        else:
            from figures import figures
            figures(config, folders["audit"], folders["geometry"], folders["analysis"], folders["robustness"], target)
        write_json(target / "stage.json", dict(config_sha256=configuration, source_commit=args.source_commit,
                                               elapsed_seconds=monotonic() - start))
        print(f"stage_complete={stage} seconds={monotonic() - start:.2f}", flush=True)
    if (folders["figures"] / "stage.json").exists():
        manifest = {"source_commit": args.source_commit, "config_sha256": configuration,
                    "slurm_job": os.environ.get("SLURM_JOB_ID"), "python": platform.python_version(),
                    "numpy": np.__version__, "scipy": scipy.__version__, "workers": args.workers, "files": {}}
        for file in sorted(p for p in args.output.rglob("*") if p.is_file() and p.name != "manifest.json"):
            manifest["files"][str(file.relative_to(args.output))] = {"bytes": file.stat().st_size, "sha256": sha256(file)}
        write_json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    execute(parser.parse_args())
