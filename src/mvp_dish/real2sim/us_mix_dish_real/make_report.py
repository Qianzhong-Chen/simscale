"""Assemble the sim-vs-real report (markdown) from the analysis outputs of one or more runs.

    ~/miniforge3/envs/yam_lab/bin/python make_report.py <main run dir> [<ablation run dir>]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ASSETS = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real")


def pct(x):
    return "–" if x is None else f"{100 * x:.0f}%"


def scene_table(an: dict, ab: dict | None) -> list[str]:
    abs_ = {s["episode"]: s for s in ab["per_scene"]} if ab else {}
    head = "| episode | real | real in bin | real s | sim strict | sim reviewed | sim objs in bin | sim placement s (median) |"
    sep = "|---|---|---|---|---|---|---|---|"
    if ab:
        head += " low-friction reviewed |"
        sep += "---|"
    lines = [head, sep]
    for s in an["per_scene"]:
        n = len(s["objects"])
        st = s["sim_status"]
        placement = "–" if s["sim_median_placement_s"] is None else f'{s["sim_median_placement_s"]:.0f}'
        row = (f'| {s["group"]} {s["episode"][:6]} ({", ".join(o.replace("_", " ") for o in s["objects"])}) | '
               f'{"success" if s["real_success"] else "fail"} | {s["real_objects_in_bin"]}/{n} | {s["real_duration_s"]:.0f} | '
               f'{st["pass"]}/{s["sim_rollouts"]} (u{st["unknown"]}) | {pct(s["sim_reviewed_success_rate"])} | '
               f'{s["sim_reviewed_object_fraction"] * n:.1f}/{n} | '
               f'{placement} |')
        if ab:
            a = abs_.get(s["episode"])
            row += f' {pct(a["sim_reviewed_success_rate"]) if a else "–"} |'
        lines.append(row)
    return lines


def main() -> None:
    main_run = Path(sys.argv[1])
    abl_run = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    an = json.loads((main_run / "analysis.json").read_text())
    ab = json.loads((abl_run / "analysis.json").read_text()) if abl_run and (abl_run / "analysis.json").exists() else None
    rm = json.loads((main_run / "reset_match_metrics.json").read_text())
    out = ["# Jam real VLA eval vs matched simulation (pi05 10k)", ""]
    findings = main_run / "findings.md"
    if findings.exists():
        out += findings.read_text().splitlines()[1:] + ["", "---", ""]
    out += ["## Group summary", "", "| group | scenes | real success | sim strict | sim reviewed | sim placed within real time | real objects in bin | sim objects in bin (reviewed) |",
            "|---|---|---|---|---|---|---|---|"]
    for g, v in an["groups"].items():
        out.append(f'| {g} | {v["scenes"]} | {pct(v["real_success_rate"])} | {pct(v["sim_success_rate"])} | '
                   f'{pct(v["sim_reviewed_success_rate"])} | {pct(v["sim_success_within_real_time"])} | '
                   f'{pct(v["real_object_fraction"])} | {pct(v["sim_reviewed_object_fraction"])} |')
    out += ["", f'Scene-level agreement (sim reviewed majority vs real label): {an["episode_agreement_majority_reviewed"]}; '
            f'strict: {an["episode_agreement_majority"]}. AUC of sim reviewed success rate for real success vs fail: '
            f'{an["auc_reviewed"]:.2f}.' if an.get("auc_reviewed") is not None else "", ""]
    if ab:
        out += ["Contact-physics revision (raw object friction, pads 1.0/0.8, v2 bins): "
                + ", ".join(f'{g} reviewed {pct(v["sim_reviewed_success_rate"])}' for g, v in ab["groups"].items())
                + f'; agreement {ab["episode_agreement_majority_reviewed"]}, AUC {ab["auc_reviewed"]:.2f}.', ""]
    out += ["## Per scene", ""] + scene_table(an, ab) + [""]
    out += ["## Per object (main run, verifier inside_bin at episode end, all rollouts)", ""]
    out.append(", ".join(f'{k.replace("_", " ")} {v["in_bin"]}/{v["appearances"]}' for k, v in an["per_identity_in_bin"].items()))
    out += ["", "## Reset match (sim first frame vs real first frame, top camera)", "",
            f'{rm["instances"]} instances: mean mask IoU {rm["iou_mean"]:.2f} (unoccluded {rm["iou_mean_unoccluded"]:.2f}), '
            f'centroid error median {100 * rm["centroid_m_median"]:.1f} cm, p90 {100 * rm["centroid_m_p90"]:.1f} cm.', ""]
    (main_run / "REPORT.md").write_text("\n".join(out) + "\n")
    print(main_run / "REPORT.md")


if __name__ == "__main__":
    main()
