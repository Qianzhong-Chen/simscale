"""Backfill: strip /home/david_chen/yamlab/ from JSON/JSONL written by the pim recorders (pim-scenario; lead's request).

CLAUDE.md forbids /home/<user>/yamlab paths in registries/manifests/results. The recorder now writes repo-relative
paths (common/recorder/paths.py); this rewrites what was written before. For every *.json / *.jsonl under
policy_improve/{object,scenario} in yamlab_assets and yamlab_output:
  * back up the file first to BACKUP/<path relative to /nfs_us_2/david_chen/> (never overwritten once made);
  * replace the exact prefix "/home/david_chen/yamlab/" by "" in every string (JSON-aware; JSONL line by line);
    any OTHER /home/... string is left untouched and listed in the report;
  * metadata.json / raw_metadata.json: sim.code.git_commit_backfilled = "2a967e8" (git_commit is NOT set) and
    sim.code.pre_validator_v3_1 (+ _basis): exported metadata.json uses its export_log "at" time, raw_metadata.json
    its start_time_unix, vs the v3.1 install time V31_CUTOFF;
  * atomic write (tmp + rename); skip files modified in the last SKIP_RECENT_S seconds and files under a record dir
    with a live record_drive process (they are picked up by the final pass).
    ~/miniforge3/envs/yam_lab/bin/python backfill_home_paths.py [--dry-run] [--report <json>]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

NFS = Path("/nfs_us_2/david_chen")
ROOTS = [NFS / f"{top}/mvp_dish/policy_improve/{m}" for top in ("yamlab_assets", "yamlab_output") for m in ("object", "scenario")]
BACKUP = NFS / "yamlab_output/mvp_dish/policy_improve/backfill_home_paths_20261117"
PREFIX = "/home/david_chen/yamlab/"
COMMIT = "2a967e8"
V31_CUTOFF = dt.datetime.fromisoformat("2026-11-17T02:45:00-08:00").timestamp()
SKIP_RECENT_S = 600
HOME_RE = re.compile(r"/home/[^\"'\s,\]\}]*")


def active_record_dirs() -> list[Path]:
    out = subprocess.run(["ps", "-eo", "args="], capture_output=True, text=True).stdout.splitlines()
    dirs = []
    for line in out:
        if "record_drive.py" in line and "--record-dir" in line:
            parts = line.split()
            dirs.append(Path(parts[parts.index("--record-dir") + 1]))
    return dirs


def strip(obj):
    if isinstance(obj, str):
        return obj.replace(PREFIX, "")
    if isinstance(obj, dict):
        return {strip(k) if isinstance(k, str) else k: strip(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [strip(v) for v in obj]
    return obj


def export_times(record_dir: Path) -> dict:
    times = {}
    log = record_dir / "export_log.jsonl"
    if log.exists():
        for line in log.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("exported") and r.get("at"):
                times[r["episode"]] = dt.datetime.strptime(r["at"], "%Y-%m-%dT%H:%M:%S%z").timestamp()
    return times


def record_dir_of(path: Path) -> Path | None:
    for parent in path.parents:
        if (parent / "episodes.jsonl").exists() or (parent / "export_log.jsonl").exists():
            return parent
    return None


def annotate(meta: dict, path: Path, cache: dict) -> None:
    sim = meta.setdefault("sim", {})
    code = sim.setdefault("code", {}) if isinstance(sim, dict) else None
    if code is None:
        return
    code["git_commit_backfilled"] = COMMIT
    if path.name == "raw_metadata.json" and meta.get("start_time_unix"):
        code["pre_validator_v3_1"] = float(meta["start_time_unix"]) < V31_CUTOFF
        code["pre_validator_v3_1_basis"] = "start_time_unix"
    elif path.name == "metadata.json":
        rd = record_dir_of(path)
        if rd is not None:
            times = cache.setdefault(rd, export_times(rd))
            at = times.get(path.parent.name)
            if at is not None:
                code["pre_validator_v3_1"] = at < V31_CUTOFF
                code["pre_validator_v3_1_basis"] = "export_log.at"


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.backfill_tmp")
    tmp.write_text(text)
    shutil.copymode(path, tmp)
    os.replace(tmp, path)


def scan() -> list[Path]:
    files = []
    for root in ROOTS:
        if root.exists():
            files += [p for p in root.rglob("*") if p.suffix in (".json", ".jsonl") and p.is_file()
                      and not p.name.startswith(".")]
    return files


def count(files: list[Path]) -> dict:
    out = {"files_with_home": 0, "files_with_home_yamlab": 0, "by_name": {}}
    for p in files:
        try:
            t = p.read_text()
        except (OSError, UnicodeDecodeError):
            continue
        if "/home/" in t:
            out["files_with_home"] += 1
            out["by_name"][p.name if p.name in ("metadata.json", "raw_metadata.json", "result.json", "plan.json",
                                                "summary_result.json", "episodes.jsonl") else "other"] = \
                out["by_name"].get(p.name if p.name in ("metadata.json", "raw_metadata.json", "result.json", "plan.json",
                                                        "summary_result.json", "episodes.jsonl") else "other", 0) + 1
        if PREFIX in t:
            out["files_with_home_yamlab"] += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--paths", nargs="*", type=Path,
                    help="process only these files (owner-confirmed safe: the active-dir skip is not applied)")
    ap.add_argument("--report", type=Path, default=BACKUP / f"report_{time.strftime('%Y%m%dT%H%M%S')}.json")
    args = ap.parse_args()
    files = scan()
    before = {str(r): count([p for p in files if r in p.parents]) for r in ROOTS}
    active = [] if args.paths else active_record_dirs()
    work = [p.resolve() for p in args.paths] if args.paths else files
    now = time.time()
    done, skipped, other_home, errors, cache = [], [], set(), [], {}
    for p in work:
        text = p.read_text()
        is_meta = p.name in ("metadata.json", "raw_metadata.json")
        needs_meta = is_meta and '"git_commit_backfilled"' not in text and '"sim"' in text
        if PREFIX not in text and not needs_meta:
            other_home.update(HOME_RE.findall(text))
            continue
        if now - p.stat().st_mtime < SKIP_RECENT_S or any(a in p.parents for a in active):
            skipped.append(str(p))
            continue
        try:
            if p.suffix == ".jsonl":
                lines = []
                for line in text.splitlines():
                    lines.append(json.dumps(strip(json.loads(line))) if line.strip() else line)
                new = "\n".join(lines) + ("\n" if text.endswith("\n") else "")
            else:
                obj = strip(json.loads(text))
                if is_meta:
                    annotate(obj, p, cache)
                indent = 1 if p.name == "raw_metadata.json" else 2
                new = json.dumps(obj, indent=indent) + "\n"
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{p}: {type(exc).__name__}: {exc}")
            continue
        other_home.update(HOME_RE.findall(new))
        if not args.dry_run:
            bk = BACKUP / p.relative_to(NFS)
            if not bk.exists():
                bk.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, bk)
            atomic_write(p, new)
        done.append(str(p))
    files = scan()
    after = {str(r): count([p for p in files if r in p.parents]) for r in ROOTS}
    report = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "dry_run": args.dry_run, "before": before, "after": after,
              "rewritten": len(done), "skipped_recent_or_active": skipped, "active_record_dirs": [str(a) for a in active],
              "other_home_paths": sorted(other_home), "errors": errors}
    if not args.dry_run:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k not in ("skipped_recent_or_active",)} |
                     {"skipped": len(skipped)}, indent=1))


if __name__ == "__main__":
    main()
