#!/usr/bin/env python3
"""Initialize a new evidence/review record; never execute or approve pipeline stages."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

STAGES = {
    "S0": "evidence_and_contract",
    "S1": "assets",
    "S2": "verifier",
    "S3": "reset",
    "S4": "vla_deployment",
    "S5": "diagnosis_and_delivery",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--task-root", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path,
                        help="New dedicated directory; an existing directory is never overwritten")
    parser.add_argument("--stages", nargs="+", choices=tuple(STAGES), default=list(STAGES))
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.task_id):
        parser.error("task-id must contain only letters, digits, underscores or hyphens")
    dataset = args.dataset.expanduser().resolve()
    task_root = args.task_root.expanduser().resolve()
    run_dir = args.run_dir.expanduser().resolve()
    if not dataset.is_dir():
        parser.error(f"dataset directory does not exist: {dataset}")
    if not task_root.is_dir():
        parser.error(f"task-root directory does not exist: {task_root}")
    if run_dir == dataset or dataset in run_dir.parents:
        parser.error("run-dir must be outside the read-only source dataset")
    if run_dir.exists():
        parser.error(f"run-dir already exists; read its record to resume: {run_dir}")
    selected = set(args.stages)
    record = {
        "schema_version": 1,
        "task_id": args.task_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": {"stages": [s for s in STAGES if s in selected],
                  "task_root": str(task_root), "physical_execution_authorized": False,
                  "note": "Record existing user decisions and authorized scope before execution."},
        "inputs": {"dataset": str(dataset)},
        "stages": {s: {"name": name, "status": "pending" if s in selected else "not_applicable",
                       "evidence": [], "next_action": None}
                   for s, name in STAGES.items()},
        "reviews": {f"H{s[1:]}": {"status": "pending" if s in selected else "not_applicable",
                                  "artifact_versions": [], "decision_reference": None}
                    for s in STAGES},
        "artifacts": {},
        "limits": [],
    }
    # exist_ok=False also protects against a concurrent initializer.
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    (run_dir / "events.jsonl").touch(exist_ok=False)
    print(json.dumps({"run_record": str(run_dir / "run.json"),
                      "message": "Initialized; no pipeline work or human approval performed."}))


if __name__ == "__main__":
    main()
