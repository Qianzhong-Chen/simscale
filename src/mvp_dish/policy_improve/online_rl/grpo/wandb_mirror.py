"""Mirror a train_multi.py run's metrics.jsonl (synced to us05 by lambda/sync_back.sh) into W&B, from us05.

The Lambda instance holds no W&B credentials; this process (us05's existing login) tails the synced metrics file and
logs every row against an `update` x-axis (define_metric): update row u at x = u (its rollouts ran the policy after u
updates) and eval row eval_uNNNN at x = NNNN, so a rollout and an eval of the same policy share x. Rows are logged
without an explicit step, so each one shows up at once (an explicit step holds the newest row back until the next
step arrives). Runs mirrored before this change (state file without "scheme") keep the old step = u + 1 layout; there
the open step is committed at the end of each poll unless an eval row is still due at that step (eval_uNNNN shares
step NNNN with update row NNNN - 1), so the newest update shows without waiting for the next one.
Scalars only by default: the
user (2026-11-20) "future runs don't upload video to wandb, current runs can keep as is"; the videos stay in the NFS
run folder. `--videos` (or a `.wandb_videos` file in the run dir, kept for orl_fgrpo_8x32_20261120) also uploads the
kept rollout/eval videos once synced. Restart-safe: a fixed run id resumes the same W&B run and rows already logged
(state file) are skipped.
    python wandb_mirror.py --run-dir <synced run dir> [--project r2s2r_online-rl] [--videos]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import wandb


def numeric(row: dict) -> dict:
    return {k: v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
            and k not in ("update",)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--project", default="r2s2r_online-rl")
    ap.add_argument("--poll-s", type=float, default=60)
    ap.add_argument("--videos", action="store_true", help="also upload videos (off by default)")
    ap.add_argument("--wandb-id", default=None, help="W&B run id (default: the run dir name)")
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    videos = args.videos or (run_dir / ".wandb_videos").exists()
    name = run_dir.name
    state_f = run_dir / ".wandb_mirror_state.json"
    state = json.loads(state_f.read_text()) if state_f.exists() else \
        {"lines": 0, "pending_videos": [], "scheme": "update_x"}
    legacy = state.get("scheme") != "update_x"
    while not (run_dir / "config.json").exists():
        time.sleep(args.poll_s)
    config = json.loads((run_dir / "config.json").read_text())
    run = wandb.init(project=args.project, name=name, id=(args.wandb_id or name).replace(".", "-")[:64],
                     resume="allow", config=config, dir=str(run_dir.parent / ".wandb_mirror"))
    if not legacy:
        run.define_metric("update")
        run.define_metric("*", step_metric="update")

    def log(data: dict, x: int) -> None:
        if legacy:
            run.log(data, step=max(x, run.step))
        else:
            run.log({**data, "update": x})

    eval_every = int(config.get("eval_every") or 0)
    done = False
    while not done:
        open_step, eval_due = None, False
        lines = (run_dir / "metrics.jsonl").read_text().splitlines() if (run_dir / "metrics.jsonl").exists() else []
        for line in lines[state["lines"]:]:
            row = json.loads(line)
            kind = row.get("kind")
            if kind == "update":
                step = row["update"] + 1 if legacy else row["update"]
                log(numeric(row), step)
                open_step, eval_due = run.step, bool(eval_every) and step % eval_every == 0
            elif kind == "eval":
                step = row["update"]
                log(numeric(row), step)
                open_step, eval_due = run.step, False
                for scene, rel in (row.get("videos") or {}).items() if videos else ():
                    state["pending_videos"].append([f"video_eval/{scene}", rel, step, f"{row['tag']} {scene}"])
            elif kind == "group" and row.get("scene") and videos:
                step = row["update"] + 1 if legacy else row["update"]
                for tag in ("best", "worst"):
                    if row.get(f"video_{tag}"):
                        state["pending_videos"].append([f"video_rollout/{row['scene'][:6]}_{tag}", row[f"video_{tag}"],
                                                        step, f"u{row['update']} {row['scene'][:6]} {tag}"])
            elif kind == "done":
                done = True
            state["lines"] += 1
        still = []
        for key, rel, step, caption in state["pending_videos"]:
            f = run_dir / rel
            if f.exists() and f.stat().st_size > 0:
                try:
                    log({key: wandb.Video(str(f), caption=caption, format="mp4")}, step)
                except Exception:
                    still.append([key, rel, step, caption])
            else:
                still.append([key, rel, step, caption])
        state["pending_videos"] = still[-200:]
        if legacy and open_step is not None and not eval_due and run.step == open_step:
            run.log({}, step=open_step, commit=True)        # publish the newest row now
        state_f.write_text(json.dumps(state))
        if not done:
            time.sleep(args.poll_s)
    wandb.finish()


if __name__ == "__main__":
    main()
