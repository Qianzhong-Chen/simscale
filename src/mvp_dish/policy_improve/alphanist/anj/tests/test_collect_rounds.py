"""collect_rounds: state read back from the record dir, per-cell allocation (budget, yield weighting, abandonment)."""
import json
import math
from types import SimpleNamespace

import pytest


def make_index(per_cell=10, dishes=("a_plate", "b_cup"), bins=("gray_bin", "blue_crate")):
    index, seed = {}, 0
    for d in dishes:
        for b in bins:
            for _ in range(per_cell):
                index[f"{d}__{b}__s{seed:06d}"] = {"target": d, "bin": b, "seed": seed}
                seed += 1
    return index


def args(**kw):
    base = dict(envs=8, batches_per_round=1, target_seconds=40 * 2.75, expected_seconds=2.75, abandon_after=6,
                abandon_yield=0.05)
    base.update(kw)
    return SimpleNamespace(**base)


def write_state(root, index, outcomes):
    """outcomes: {scene_id: 'kept' | 'fail' | 'drop'}; kept/drop are exported, kept is cut (3 s)."""
    from anj.collect_rounds import DATASET
    rec = root / "record"
    (rec / DATASET).mkdir(parents=True)
    lines, cuts = [], []
    for k, (sid, what) in enumerate(outcomes.items()):
        ep = f"episode_{k:04d}"
        lines.append({"scene_id": sid, "episode": ep, "kept": what != "fail", "written": what != "fail",
                      "finish_reason": "time_limit" if what == "fail" else "verifier_pass"})
        if what != "fail":
            (rec / DATASET / ep).mkdir()
            cuts.append({"status": "cut", "episode": ep, "seconds": 3.0} if what == "kept" else
                        {"status": "drop", "episode": ep, "reason": "dish not inside the bin at the cut frame 80"})
    (rec / "episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    (rec / "cut_log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in cuts))


def test_state_counts_cells_and_drops(tmp_path):
    from anj.collect_rounds import state
    index = make_index()
    sids = list(index)
    write_state(tmp_path, index, {sids[0]: "kept", sids[1]: "fail", sids[2]: "drop", sids[10]: "kept"})
    st = state(tmp_path, index)
    a = st["cells"][("a_plate", "gray_bin")]
    assert (a["rollouts"], a["verifier_pass"], a["exported"], a["kept"]) == (3, 2, 2, 1)
    assert st["seconds"][("a_plate", "gray_bin")] == 3.0 and st["cells"][("a_plate", "blue_crate")]["kept"] == 1
    assert st["drops"] == {"verifier_time_limit": 1, "cut_not_inside_at_cut": 1}
    assert st["used"] == {sids[0], sids[1], sids[2], sids[10]} and st["uncut"] == []


def test_allocate_fills_the_budget_weights_by_yield_and_abandons_dead_cells(tmp_path):
    from anj.collect_rounds import allocate, state
    index = make_index(per_cell=20)
    cells = {}
    for sid, v in index.items():
        cells.setdefault((v["target"], v["bin"]), []).append(sid)
    outcomes = {}
    outcomes.update({s: "kept" for s in cells[("a_plate", "gray_bin")][:4]})     # 4/4
    outcomes.update({s: "fail" for s in cells[("a_plate", "blue_crate")][:6]})   # 0/6 -> abandoned
    outcomes.update({s: "kept" if i % 2 else "fail" for i, s in enumerate(cells[("b_cup", "gray_bin")][:4])})  # 2/4
    write_state(tmp_path, index, outcomes)
    st = state(tmp_path, index)
    abandoned = set()
    picks, targets, mean_s = allocate(st, index, args(envs=12), abandoned)
    assert abandoned == {("a_plate", "blue_crate")} and ("a_plate", "blue_crate") not in picks
    assert sum(map(len, picks.values())) == 12  # the whole budget is used
    assert mean_s == pytest.approx(3.0) and set(targets) == set(cells) - abandoned
    assert targets[("a_plate", "gray_bin")] == math.ceil(40 * 2.75 / 3 / 3.0)  # target spread over 3 active cells
    used = {s for v in picks.values() for s in v}
    assert not used & set(outcomes)  # only unused scenes
    # the lower-yield cell with the same missing count gets more rollouts than the high-yield one
    assert len(picks[("b_cup", "gray_bin")]) > len(picks[("a_plate", "gray_bin")])
