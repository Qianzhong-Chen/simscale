"""Provisional outcome verifier for saved YAM/Isaac interaction reports.

Grasp technique is deliberately not part of the task outcome. Missing decisive
orientation/support evidence yields ``unknown``; it is never silently passed.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import argparse
import json
from math import sqrt


def combine(checks: dict[str, dict]) -> str:
    states = {value["status"] for value in checks.values()}
    if "fail" in states:
        return "fail"
    if "unknown" in states:
        return "unknown"
    return "pass"


def check(status: str, evidence: str, note: str = "") -> dict:
    if status not in {"pass", "fail", "unknown"}:
        raise ValueError(status)
    return {"status": status, "evidence": evidence, "note": note}


def yes_no_unknown(value: object, evidence: str, note: str = "") -> dict:
    return check("unknown" if value is None else "pass" if value is True else "fail", evidence, note)


def functional_up_cosine(final_wxyz: list[float], local_axis: list[float]) -> float:
    """World-up component of a declared local food/opening-facing axis."""
    w, x, y, z = (float(v) for v in final_wxyz)
    q_norm = sqrt(w*w + x*x + y*y + z*z)
    axis = [float(v) for v in local_axis]
    a_norm = sqrt(sum(v*v for v in axis))
    if q_norm < 1e-8 or a_norm < 1e-8:
        raise ValueError("zero quaternion or functional axis")
    w, x, y, z = (v/q_norm for v in (w, x, y, z))
    ax, ay, az = (v/a_norm for v in axis)
    return 2*(x*z - w*y)*ax + 2*(y*z + w*x)*ay + (1 - 2*(x*x + y*y))*az


def verify_report(report: dict, visual: dict | None = None, contract: dict | None = None) -> dict:
    visual = visual or {}
    contract = contract or {}
    orientation_rule = next((rule for rule in contract.get("required_outcomes", [])
                             if rule.get("id") == "functional_orientation"), {})
    minimum_upright_cosine = float(orientation_rule.get("orientation_cosine_min", -0.5))
    outcomes = report.get("objects") or []
    final = report.get("final_checks") or {}
    names = [row.get("asset") for row in outcomes]
    name_counts = Counter(names)
    identities = [row.get("instance_id", row.get("asset")) for row in outcomes]
    expected = report.get("requested_assets")
    expected_ids = report.get("requested_instances")
    identities_unique = None not in identities and len(set(identities)) == len(identities)
    assets_match = expected is None or Counter(names) == Counter(expected)
    ids_match = expected_ids is None or Counter(identities) == Counter(expected_ids)
    inventory_ok = (bool(names) and None not in names and identities_unique and
                    set(identities).issubset(final) and assets_match and ids_match)
    per_object = []
    for row, identity in zip(outcomes, identities):
        name = row.get("asset")
        # A legacy asset name cannot identify two physical instances. Never
        # duplicate one final state across two rows merely because names match.
        state = final.get(identity, {}) if identities_unique else {}
        review = (visual.get(identity, visual.get(name, {}) if name_counts[name] == 1 else {})
                  if identities_unique else {})
        opening = review.get("functional_orientation")
        support = review.get("support")
        measured_support = state.get("supported_by_bin_or_object")
        visual_containment = review.get("inside_bin")
        final_quat = (report.get("final_object_quaternions_wxyz") or {}).get(identity)
        local_axis = row.get("functional_up_axis_local", (report.get("functional_up_axes_local") or {}).get(identity))
        orientation_cosine = functional_up_cosine(final_quat, local_axis) if final_quat and local_axis else None
        visual_orientation_status = ("pass" if opening in {"up", "side"} else
                                     "fail" if opening == "down" else "unknown")
        orientation_check = (
            check("unknown", "conflicting_sim_orientation_and_visual_review",
                  f"functional_up_cosine={orientation_cosine:.3f}; visual_review={opening}; "
                  f"{review.get('evidence', 'visual evidence unspecified')}")
            if orientation_cosine is not None and visual_orientation_status != "unknown" and
            (orientation_cosine >= minimum_upright_cosine) != (visual_orientation_status == "pass") else
            check("pass" if orientation_cosine >= minimum_upright_cosine else "fail", "sim_final_quaternion_and_declared_functional_axis",
                  f"functional_up_cosine={orientation_cosine:.3f}")
            if orientation_cosine is not None else
            check(visual_orientation_status,
                  review.get("evidence", "missing_final_quaternion_or_visual_review"),
                  f"review={opening or 'missing'}")
        )
        dwell = state.get("dwell_2s_stable")
        bounds_containment = state.get("projected_bounds_containment")
        if bounds_containment is not None and bounds_containment not in {"pass", "fail", "unknown"}:
            raise ValueError(f"invalid projected-bounds status for {name}: {bounds_containment}")
        rule_label = state.get("containment_rule", "sim_rotated_local_bounds_vs_nominal_bin_rectangle")
        rule_note = ", ".join(state.get("containment_flags") or [])
        containment_check = (
            check(bounds_containment, rule_label, rule_note)
            if bounds_containment in {"pass", "fail"} else
            check("pass" if visual_containment == "yes" else "fail" if visual_containment == "no" else "unknown",
                  review.get("evidence", "visual_final_state_review"),
                  f"visual_containment={visual_containment}")
            if visual_containment is not None else
            check(bounds_containment, rule_label,
                  rule_note or "A protruding bounding-box corner is inconclusive, so it yields unknown.")
            if bounds_containment is not None else
            yes_no_unknown(state.get("inside_bin"), "sim_final_radius_proxy",
                           "Positive results are provisional until full rotated geometry is checked.")
        )
        checks = {
            "inside_bin": containment_check,
            "released": yes_no_unknown(row.get("gripper_clear_after_release"), "sim_gripper_distance_proxy"),
            "stable": yes_no_unknown(dwell if dwell is not None else state.get("settled"),
                                     "sim_two_second_dwell" if dwell is not None else "sim_final_speed_snapshot",
                                     "Legacy reports have only a final speed sample." if dwell is None else ""),
            "functional_orientation": orientation_check,
            "supported": (yes_no_unknown(measured_support, "sim_support_contact_graph")
                          if measured_support is not None else
                          check("unknown" if support is None else "pass" if support == "yes" else
                                "fail" if support == "no" else "unknown",
                                review.get("evidence", "missing_contact_graph_or_visual_review"))),
        }
        per_object.append({"asset": name, "instance_id": identity,
                           "checks": checks, "status": combine(checks)})
    if inventory_ok:
        inventory_status = "pass" if expected is not None or expected_ids is not None else "unknown"
    elif not identities_unique and assets_match and ids_match:
        inventory_status = "unknown"
    else:
        inventory_status = "fail"
    all_checks = {"inventory": check(
        inventory_status,
        "requested_assets_and_instance_ids_vs_final_checks",
        "Repeated asset names require unique instance IDs and distinct final states." if not identities_unique else
        "Requested object inventory was not available." if expected is None and expected_ids is None else "",
    )}
    all_checks.update({f"{index}:{row['instance_id']}:{key}": val
                       for index, row in enumerate(per_object) for key, val in row["checks"].items()})
    limits = []
    if any((final.get(identity) or {}).get("dwell_2s_stable") is None for identity in identities):
        limits.append("no verified two-second dwell for at least one object")
    if any((final.get(identity) or {}).get("projected_bounds_containment") is None for identity in identities):
        limits.append("at least one object uses legacy radius-only containment unless visually reviewed")
    if any((visual.get(identity) or {}).get("support") is not None and
           (final.get(identity) or {}).get("supported_by_bin_or_object") is None
           for identity in identities):
        limits.append("support based on visual review, not measured contact graph")
    if any((report.get("final_object_quaternions_wxyz") or {}).get(identity) is None
           for identity in identities):
        limits.append("at least one orientation based on visual review or unresolved")
    return {
        "video": report.get("video"),
        "old_strict_validation_passed": report.get("strict_validation_passed"),
        "status": combine(all_checks),
        "confidence": "provisional" if combine(all_checks) == "pass" else "insufficient_evidence" if combine(all_checks) == "unknown" else "failure_supported_by_available_evidence",
        "objects": per_object,
        "execution_diagnostics": report.get("review_flags", []),
        "limits": limits,
    }


def retest(root: Path, annotations: dict, contract: dict | None = None) -> dict:
    entries = []
    for path in sorted(root.glob("*/output/interactions/**/*.json")):
        report = json.loads(path.read_text())
        if report.get("requested_assets") is None and report.get("recipe"):
            recipe_path = Path(report["recipe"])
            if recipe_path.is_file():
                recipe = json.loads(recipe_path.read_text())
                report["requested_assets"] = [item["asset"] for item in recipe.get("objects", [])]
        key = str(path.relative_to(root).with_suffix(".mp4"))
        entry = verify_report(report, annotations.get(key, {}), contract)
        entry["report"] = str(path)
        entry["key"] = key
        entries.append(entry)
    return {
        "schema_version": 1,
        "contract": "task_contract.json",
        "count": len(entries),
        "status_counts": dict(Counter(row["status"] for row in entries)),
        "old_strict_passes": sum(row["old_strict_validation_passed"] is True for row in entries),
        "new_outcomes": entries,
    }


def markdown_summary(result: dict) -> str:
    lines = [
        "# Initial outcome-verifier retest",
        "",
        f"Evaluated {result['count']} saved interaction reports. Old strict passes: "
        f"{result['old_strict_passes']}. New provisional outcomes: "
        + ", ".join(f"{name} {result['status_counts'].get(name, 0)}" for name in ("pass", "fail", "unknown")) + ".",
        "",
        "A **pass is provisional**: positive containment is radius-based, historic stability is a final-speed sample, "
        "and visual orientation/support labels are agent review of final frames. Unknown means the available evidence "
        "cannot establish the outcome. Grasp style and finger closure are execution diagnostics, not task predicates.",
        "",
        "| Batch / video | Old strict | Outcome | Deciding checks |",
        "|---|---|---|---|",
    ]
    for row in result["new_outcomes"]:
        problems = [f"{obj['asset']}: {name} {check['status']}"
                    for obj in row["objects"] for name, check in obj["checks"].items()
                    if check["status"] != "pass"]
        video = f"../../ab_test/{row['key']}"
        lines.append(f"| [{row['key']}]({video}) | {row['old_strict_validation_passed']} | "
                     f"{row['status']} | {'; '.join(problems) if problems else 'all current checks pass'} |")
    lines.extend(["", "The source contract and telemetry gaps are recorded in "
                  "[task_contract.json](../task_contract.json). The episode evidence index is "
                  "[episode_index.json](episode_index.json).", ""])
    return "\n".join(lines)


def decision_changes_markdown(result: dict) -> str:
    rows = result["new_outcomes"]
    flips = [row for row in rows if row["status"] != "unknown" and
             row["status"] != ("pass" if row["old_strict_validation_passed"] else "fail")]
    withdrawn = [row for row in rows if row["status"] == "unknown"]
    lines = [
        "# Changed interaction decisions",
        "",
        f"Compared the old `strict_validation_passed` label with the first-pass outcome verifier "
        f"for all {len(rows)} saved A/B/hybrid videos. **{len(flips)} labels changed; "
        f"{len(withdrawn)} old failure label{'s' if len(withdrawn) != 1 else ''} became unknown.** "
        "The new passes are provisional "
        "because older reports lack orientation and contact telemetry for many clips.",
        "",
        "The table lists repository-relative video paths. The `.mp4` files are locally present "
        "but ignored by Git, so the links will not resolve in a clone without the media.",
        "",
        "## Changed labels",
        "",
        "| Video path | Old → new | Deciding evidence |",
        "|---|---|---|",
    ]
    for row in flips:
        old = "pass" if row["old_strict_validation_passed"] else "fail"
        evidence = [f"{obj['asset']}: {name} {value['status']}"
                    for obj in row["objects"] for name, value in obj["checks"].items()
                    if value["status"] == "fail"]
        reason = "; ".join(evidence) if evidence else "Outcome checks pass; old grasp-style checks failed"
        lines.append(f"| [`src/mvp_dish/real2sim/ab_test/{row['key']}`](../../ab_test/{row['key']}) | "
                     f"{old} → {row['status']} | {reason} |")
    lines.extend(["", "## Withdrawn old failure labels: now unknown", "",
                  "These videos require orientation or support evidence before a task-success decision.",
                  "", "| Video path | Missing evidence |", "|---|---|"])
    for row in withdrawn:
        missing = sorted({name for obj in row["objects"] for name, value in obj["checks"].items()
                          if value["status"] == "unknown"})
        lines.append(f"| [`src/mvp_dish/real2sim/ab_test/{row['key']}`](../../ab_test/{row['key']}) | "
                     f"{', '.join(missing)} |")
    lines.extend(["", "Full per-object results and the unchanged decisions are in "
                  "[interaction_retest.md](interaction_retest.md).", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ab-root", type=Path, required=True)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--contract", type=Path, default=Path(__file__).with_name("task_contract.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    annotations = json.loads(args.annotations.read_text()) if args.annotations else {}
    contract = json.loads(args.contract.read_text())
    result = retest(args.ab_root, annotations, contract)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    args.output.with_suffix(".md").write_text(markdown_summary(result))
    (args.output.parent / "decision_changes.md").write_text(decision_changes_markdown(result))
    print(json.dumps({key: result[key] for key in ("count", "status_counts", "old_strict_passes")}, indent=2))


if __name__ == "__main__":
    main()
