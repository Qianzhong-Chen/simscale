"""AlphaNIST-J v2 expert collection in balanced rounds (pim-alphanist, 2026-11-18; the user: "collect 1hour robot
time data" with the approved cut 0.3 s before cut_after_release's end).

Each round runs the recorder (collect_drive.py --start rest -> record_drive.py -> record_runner.py; recorder code not
modified) through the GPU gate on unused single-dish scenes, then cuts every new exported episode
(cut_after_release.py --end-offset, inside-at-cut check, validator v3.1) into the final folder, runs the black-bin
scan gate (common/scan_gate.py) over the final folder, and rewrites manifest.json. Rollouts are allocated per
(dish, bin) cell: cells below their target get ceil(missing / yield) rollouts (yield = (kept + 1) / (rollouts + 2)),
scaled to the round size; a cell with >= --abandon-after rollouts and a cut-kept yield below --abandon-yield is
abandoned (reported, no more rollouts). The per-cell target is the robot-time target spread over the active cells.
Stops when the kept, cut robot time reaches --target-seconds (or every active cell is out of scenes / --max-rounds).

    ~/miniforge3/envs/yam_lab/bin/python src/mvp_dish/policy_improve/alphanist/anj/collect_rounds.py \
        --root <yamlab_output>/mvp_dish/policy_improve/alphanist/an_j_collect_v1/1hour_collection \
        --scenes-dir <yamlab_assets>/mvp_dish/policy_improve/alphanist/scenes_collect_1h_v1 \
        --checkpoint <ckpt> [--envs 64 --batches-per-round 3 --seconds 10 --end-offset -9 --target-seconds 3600]

Layout under --root: record/ (record_drive dir: raw/, episodes.jsonl, export, runs/, cut_log.jsonl, round logs),
place_the_mixed_dishes_into_the_plastic_bin/ (final cut episodes), manifest.json. Resumable: all state is read back
from those files each round. Refuses to start when the collection code differs from the git HEAD (the commit is
recorded by the recorder in sim.code and by the cut in sim.cut_after_release.git_commit).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
PY = Path.home() / "miniforge3/envs/yam_lab/bin/python"
GATE = HERE.parents[1] / "common" / "gpu_gate.sh"
SCAN = HERE.parents[1] / "common" / "scan_gate.py"
DATASET = "place_the_mixed_dishes_into_the_plastic_bin"
CODE = [HERE / n for n in ("anj_expert.py", "obs.py", "fk.py", "collect_drive.py", "cut_after_release.py",
                           "collect_rounds.py")]
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))


def git(*a) -> str:
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def state(root: Path, index: dict) -> dict:
    """Everything the allocator needs, read back from the record dir and the final folder."""
    rec = root / "record"
    cell_of = {sid: (v["target"], v["bin"]) for sid, v in index.items()}
    lines = read_jsonl(rec / "episodes.jsonl")
    cuts = {r["episode"]: r for r in read_jsonl(rec / "cut_log.jsonl")}
    scans = {r["episode"]: r for r in read_jsonl(rec / "scan_rejected.jsonl")}
    exported = {p.name for p in (rec / DATASET).glob("episode_*")} if (rec / DATASET).exists() else set()
    cells = defaultdict(lambda: Counter())
    seconds = defaultdict(float)
    drops = Counter()
    used = set()
    for line in lines:
        sid = line["scene_id"]
        used.add(sid)
        c = cell_of.get(sid)
        if c is None:
            continue
        cells[c]["rollouts"] += 1
        if not line.get("kept"):
            drops[f"verifier_{line.get('finish_reason') or 'fail'}"] += 1
            continue
        cells[c]["verifier_pass"] += 1
        ep = line["episode"]
        if ep not in exported:
            drops["export_rejected (validator v3.1 at export)"] += 1
            continue
        cells[c]["exported"] += 1
        row = cuts.get(ep)
        if row is None:
            cells[c]["uncut"] += 1
            continue
        if row["status"] != "cut":
            reason = row.get("reason") or row.get("error", "")
            drops["cut_" + ("not_inside_at_cut" if "not inside" in reason else "validator" if "validator" in reason
                            else row["status"])] += 1
            continue
        if ep in scans:
            drops["scan_gate"] += 1
            continue
        cells[c]["kept"] += 1
        seconds[c] += float(row["seconds"])
    guard = len(list((rec / "runs").glob("*/superseded_black_bins/*"))) if (rec / "runs").exists() else 0
    return {"cells": cells, "seconds": seconds, "drops": drops, "used": used, "bin_guard_aborted_batches": guard,
            "uncut": [line["episode"] for line in lines if line.get("kept") and line["episode"] in exported
                      and line["episode"] not in cuts]}


def allocate(st: dict, index: dict, args, abandoned: set) -> tuple[dict, dict, float]:
    """Rollouts per cell for the next round, the per-cell targets, and the mean cut seconds."""
    all_cells = sorted({(v["target"], v["bin"]) for v in index.values()})
    kept_s = sum(st["seconds"].values())
    kept_n = sum(st["cells"][c]["kept"] for c in all_cells)
    mean_s = kept_s / kept_n if kept_n else args.expected_seconds
    for c in all_cells:
        n, k = st["cells"][c]["rollouts"], st["cells"][c]["kept"]
        if n >= args.abandon_after and k / n < args.abandon_yield:
            abandoned.add(c)
    active = [c for c in all_cells if c not in abandoned]
    target_n = math.ceil(args.target_seconds / max(len(active), 1) / mean_s)
    # cells that cannot reach target_n (abandoned) leave their share to the others
    target = {c: target_n for c in active}
    free = {c: sorted(s for s, v in index.items() if (v["target"], v["bin"]) == c and s not in st["used"])
            for c in active}
    want = {}
    for c in active:
        missing = target[c] - st["cells"][c]["kept"]
        if missing <= 0 or not free[c]:
            continue
        y = (st["cells"][c]["kept"] + 1) / (st["cells"][c]["rollouts"] + 2)
        want[c] = min(len(free[c]), math.ceil(missing / max(y, args.abandon_yield) * 1.1))
    budget = args.envs * args.batches_per_round
    total = sum(want.values())
    if total > budget:  # proportional, largest remainders first, every wanted cell at least one rollout
        share = {c: w * budget / total for c, w in want.items()}
        scaled = {c: max(1, math.floor(s)) for c, s in share.items()}
        order = sorted(want, key=lambda c: (share[c] - math.floor(share[c]), want[c]), reverse=True)
        k = 0
        while sum(scaled.values()) < budget and order:
            c = order[k % len(order)]
            if scaled[c] < want[c]:
                scaled[c] += 1
            k += 1
            if k > 10 * len(order):
                break
        while sum(scaled.values()) > budget:
            scaled[max(scaled, key=scaled.get)] -= 1
        want = scaled
    picks = {c: free[c][:w] for c, w in want.items() if w > 0}
    return picks, target, mean_s


def cut_new(root: Path, st: dict, args) -> list[dict]:
    from anj.cut_after_release import cut_many
    rec = root / "record"
    eps = [rec / DATASET / e for e in st["uncut"]]
    if not eps:
        return []
    return cut_many(eps, root / DATASET, end_offset=args.end_offset, inside_check=True, log_path=rec / "cut_log.jsonl")


def scan(root: Path) -> dict:
    """scan_gate over the final folder; flagged episodes are moved to record/scan_rejected/ and logged."""
    rec = root / "record"
    report = rec / "scan_gate_report.json"
    r = subprocess.run([str(PY), str(SCAN), str(root), "--report", str(report)], capture_output=True, text=True)
    out = json.loads(report.read_text()) if report.exists() else {}
    flagged = [e for e in out.get("flagged", out.get("episodes_flagged", [])) if isinstance(e, dict)]
    moved = []
    for e in flagged:
        name = e.get("episode")
        src = root / DATASET / str(name)
        if name and src.exists():
            dest = rec / "scan_rejected" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dest)
            moved.append(name)
            with open(rec / "scan_rejected.jsonl", "a") as fh:
                fh.write(json.dumps({"episode": name, "scan": e}) + "\n")
    return {"returncode": r.returncode, "verdict": out.get("verdict"), "moved": moved,
            "summary": {k: out.get(k) for k in ("episodes", "black_frame0", "flat_frame0", "black_later", "warn",
                                                 "errors")}}


def write_manifest(root: Path, st: dict, index: dict, targets: dict, abandoned: set, rounds: list, args, scan_out,
                   commit: str) -> dict:
    cells = sorted({(v["target"], v["bin"]) for v in index.values()})
    per_cell = {}
    for c in cells:
        x = st["cells"][c]
        per_cell[f"{c[0]}|{c[1]}"] = {
            "rollouts": x["rollouts"], "verifier_pass": x["verifier_pass"], "exported": x["exported"],
            "kept": x["kept"], "seconds": round(st["seconds"][c], 2),
            "yield": round(x["kept"] / x["rollouts"], 3) if x["rollouts"] else None,
            "target": targets.get(c), "abandoned": c in abandoned}
    per_dish, per_bin = defaultdict(lambda: {"kept": 0, "seconds": 0.0}), defaultdict(lambda: {"kept": 0, "seconds": 0.0})
    for (d, b), v in zip(cells, per_cell.values()):
        for agg, key in ((per_dish, d), (per_bin, b)):
            agg[key]["kept"] += v["kept"]
            agg[key]["seconds"] = round(agg[key]["seconds"] + v["seconds"], 2)
    kept = sum(v["kept"] for v in per_cell.values())
    secs = sum(v["seconds"] for v in per_cell.values())
    rollouts = sum(v["rollouts"] for v in per_cell.values())
    manifest = {
        "dataset": str(root / DATASET), "record_dir": str(root / "record"), "scenes_dir": str(args.scenes_dir),
        "git_commit": commit, "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "settings": {"checkpoint": args.checkpoint, "start": "rest", "source": "ALPHANIST", "seconds_cap": args.seconds,
                     "envs_per_launch": args.envs, "batches_per_round": args.batches_per_round,
                     "end_offset_frames": args.end_offset, "target_seconds": args.target_seconds,
                     "abandon": {"after_rollouts": args.abandon_after, "below_yield": args.abandon_yield},
                     "filters": ["verifier pass", "validator v3.1 (export and after the cut)",
                                 "bin guard v2 (abort)", "dish inside the bin at the cut frame", "scan_gate"]},
        "totals": {"rollouts": rollouts, "kept": kept, "seconds": round(secs, 2), "hours": round(secs / 3600, 3),
                   "yield": round(kept / rollouts, 3) if rollouts else None,
                   "bin_guard_aborted_batches": st["bin_guard_aborted_batches"]},
        "per_dish": dict(sorted(per_dish.items())), "per_bin": dict(sorted(per_bin.items())), "per_cell": per_cell,
        "abandoned_cells": sorted(f"{d}|{b}" for d, b in abandoned),
        "drops_by_reason": dict(st["drops"]), "rounds": rounds, "last_scan_gate": scan_out}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def run_round(root: Path, args, picks: dict, number: int) -> dict:
    rec = root / "record"
    sids = [s for c in sorted(picks) for s in picks[c]]
    expert = json.dumps({"checkpoint": args.checkpoint})
    name = f"round_{number:03d}"
    log = rec / "runs" / "drive_logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["bash", str(GATE), str(args.gate_gb), f"pim-alphanist-1h-r{number}", "--", "timeout", f"{args.round_timeout}m",
           str(PY), str(HERE / "collect_drive.py"), "--start", "rest", "--", "--record-dir", str(rec),
           "--scenes-dir", str(args.scenes_dir), "--episodes", *sids, "--max-envs", str(args.envs),
           "--policy", f"py:{HERE / 'anj_expert.py'}:AnJExpert", "--expert-args", expert, "--source", "ALPHANIST",
           "--write", "success", "--seconds", str(args.seconds), "--run-name", name, "--bin-guard", "abort"]
    started = time.time()
    with open(log, "w") as fh:
        rc = subprocess.run(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT).returncode
    return {"round": number, "rollouts": len(sids), "returncode": rc, "wall_s": round(time.time() - started, 1),
            "log": str(log)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--scenes-dir", type=Path, required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--envs", type=int, default=64, help="envs per Isaac launch (record_drive --max-envs)")
    ap.add_argument("--batches-per-round", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=10.0, help="rollout cap (record_drive --seconds)")
    ap.add_argument("--end-offset", type=int, default=-9)
    ap.add_argument("--target-seconds", type=float, default=3600.0)
    ap.add_argument("--expected-seconds", type=float, default=2.75, help="cut episode length before data exists")
    ap.add_argument("--abandon-after", type=int, default=30)
    ap.add_argument("--abandon-yield", type=float, default=0.05)
    ap.add_argument("--gate-gb", type=int, default=24)
    ap.add_argument("--round-timeout", type=int, default=40, help="minutes per round (gpu_gate timeout)")
    ap.add_argument("--max-rounds", type=int, default=100)
    ap.add_argument("--allow-dirty", action="store_true", help="development only: skip the committed-code check")
    ap.add_argument("--dry-run", action="store_true", help="print the next allocation and exit")
    args = ap.parse_args()
    dirty = git("status", "--porcelain", "--", *map(str, CODE))
    if dirty and not args.allow_dirty:
        sys.exit(f"collection code differs from HEAD; commit first:\n{dirty}")
    commit = git("rev-parse", "HEAD")
    index = json.loads((args.scenes_dir / "index.json").read_text())
    root = args.root
    (root / "record").mkdir(parents=True, exist_ok=True)
    (root / DATASET).mkdir(parents=True, exist_ok=True)
    rounds = json.loads((root / "manifest.json").read_text()).get("rounds", []) if (root / "manifest.json").exists() else []
    abandoned: set = set()
    scan_out = None
    for _ in range(args.max_rounds):
        st = state(root, index)
        if st["uncut"]:
            cut_new(root, st, args)
            scan_out = scan(root)
            st = state(root, index)
        picks, targets, mean_s = allocate(st, index, args, abandoned)
        manifest = write_manifest(root, st, index, targets, abandoned, rounds, args, scan_out, commit)
        total = manifest["totals"]
        print("STATE " + json.dumps({"kept": total["kept"], "seconds": total["seconds"], "rollouts": total["rollouts"],
                                     "mean_cut_s": round(mean_s, 2), "abandoned": manifest["abandoned_cells"],
                                     "next_rollouts": sum(map(len, picks.values()))}), flush=True)
        if total["seconds"] >= args.target_seconds or not picks or args.dry_run:
            if args.dry_run:
                print("PLAN " + json.dumps({f"{d}|{b}": len(v) for (d, b), v in sorted(picks.items())}), flush=True)
            break
        before = (total["kept"], total["seconds"])
        info = run_round(root, args, picks, len(rounds) + 1)
        st = state(root, index)
        cut_new(root, st, args)
        scan_out = scan(root)
        st = state(root, index)
        kept = sum(c["kept"] for c in st["cells"].values())
        secs = sum(st["seconds"].values())
        hours = info["wall_s"] / 3600
        info.update(kept=kept - before[0], robot_seconds=round(secs - before[1], 2),
                    kept_per_hour=round((kept - before[0]) / hours, 1) if hours else None,
                    robot_seconds_per_hour=round((secs - before[1]) / hours, 1) if hours else None)
        rounds.append(info)
        print("ROUND " + json.dumps(info), flush=True)
        if info["returncode"] not in (0, 1):  # 1 = some batch failed (FAIL lines in the log); others are fatal
            write_manifest(root, state(root, index), index, targets, abandoned, rounds, args, scan_out, commit)
            print(f"STOP round {info['round']} exited {info['returncode']}; see {info['log']}", flush=True)
            return 1
    st = state(root, index)
    if st["uncut"]:
        cut_new(root, st, args)
        scan_out = scan(root)
        st = state(root, index)
    _, targets, _ = allocate(st, index, args, abandoned)
    manifest = write_manifest(root, st, index, targets, abandoned, rounds, args, scan_out, commit)
    print("DONE " + json.dumps(manifest["totals"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
