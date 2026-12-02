# Review gates and execution record

## Required human judgment

These gates implement the user's request for explicit human checks. They do not require approval for ordinary reversible preparation. Before asking, finish the relevant evidence bundle and self-check it. A single review can cover multiple ready gates when the decision remains understandable.

| Gate | Required judgment | Concrete review bundle |
|---|---|---|
| H0 | Confirm task semantics and evidence scope | Targets/distractors, positive alternatives, proposed predicates, representative source states, missing evidence |
| H1 | Accept new asset geometry/appearance for its declared scope | Every-asset source/mask/render gallery, complementary views, collider checks, contact diagnostics, uncertainty and version |
| H2 | Accept verifier meaning and boundaries | Independently labeled valid/invalid cases, predicate reports, current-checker attacks and regressions, measurement limitations |
| H3 | Accept initial-scene distribution | Seeded scene montage, coverage/rejection statistics, physical/station validation, unresolved selections |
| H4 | Accept VLA interface alignment | Real/sim views at known poses, state/action mapping, timing/controller config, short instrumented rollouts |
| H5 | Accept release or material repair | Fixed-policy comparison, versioned release manifest, supported scope, failures/unknowns and physical-validation limits |

Record an explicit existing user instruction/decision when reusing approval; do not manufacture one. Reopen only affected gates when inputs or scope materially change. A gate may be `not_applicable` for a partial task, with reason. A gate awaiting user judgment stays `awaiting_review`; candidate execution can continue where independent, but acceptance-dependent promotion cannot.

When requesting review, say which gate, which artifact/version, what the user must judge, and what remains uncertain. If the skill causes a pause, link this file and quote the relevant requirement. Do not attribute the pause to tool permissions or safety policy.

## Run record

Use `scripts/init_run.py` for a new dedicated run directory; it writes `run.json` and an empty `events.jsonl`. It does not run reconstruction, simulation, create a task package, or approve gates. Resume by reading the existing files rather than rerunning initialization.

Example from the skill directory (use a new versioned run directory and existing task/data roots):

```bash
python scripts/init_run.py --task-id new-task \
  --dataset /nfs_us/david_chen/dataset/new-task \
  --task-root /home/david_chen/yamlab/src/mvp_dish \
  --run-dir /nfs_us/david_chen/yamlab_output/new-task/run-001 \
  --stages S0 S1 S2 S3
```

The example paths must be replaced with the actual task inputs. For a partial run, inspect any existing upstream approvals; omitted stages are not certified by this initializer.

Populate the run record as evidence arrives:

- `scope`: requested stage(s), task intent, authorized boundaries and storage roots.
- `inputs`: source manifest, robot/camera/controller, catalog, contract and checkpoint; hash/version where available.
- `stages`: status, commands, outputs, measurements, failures, next action.
- `reviews`: gate, applicable artifact versions, decision source, reviewer/user message reference, timestamp and limits.
- `artifacts`: source manifest, catalog, contract, reset report, rollout report and release index, as applicable.
- `limits`: assumptions, unmeasured parameters and unavailable evidence.
- `events.jsonl`: append timestamped commands/results/review decisions/cost records. Record provider token usage only when available; otherwise use unknown, not invented totals.

Stage statuses: `pending`, `running`, `blocked`, `ready_for_review`, `passed`, `not_applicable`. Review statuses: `pending`, `awaiting_review`, `accepted`, `changes_requested`, `not_applicable`. `passed` requires its applicable machine checks and human judgment; a human acceptance does not erase failed technical checks.

Provide `review/index.md` in the run directory when evidence is ready. Link the artifacts, versions, concise results and exact decision request. A final release should distinguish visual fidelity, simulator plausibility, real-probe validation and policy transfer instead of using one undifferentiated “verified” flag.
