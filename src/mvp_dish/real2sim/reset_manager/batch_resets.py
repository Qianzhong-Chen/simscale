"""Generate two validated first-frame resets for each object count 1–5."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reset_manager.reset_loop import run_locked_selection  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed-base", type=int, default=20261016)
    parser.add_argument("--max-sim-attempts", type=int, default=8)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for count in range(1, 6):
        for replica in range(2):
            seed = args.seed_base + count*10 + replica
            run_dir = output / f"count_{count}" / f"seed_{seed}"
            report = run_locked_selection(number_of_objects=count, seed=seed,
                                          max_sim_attempts=args.max_sim_attempts,
                                          output_dir=run_dir)
            accepted = report["status"] == "pass"
            attempt_dir = Path(report["attempts"][-1]["directory"]) if report["attempts"] else None
            image = attempt_dir / "reset_first_frame.png" if attempt_dir else None
            row = {"object_count": count, "replica": replica, "seed": seed,
                   "status": report["status"],
                   "attempt_count": len(report["attempts"]),
                   "asset_selection": report["asset_selection"],
                   "first_frame": str(image) if image and image.exists() else None,
                   "run_report": str(run_dir / "reset_run.json")}
            rows.append(row)
            (output / "batch_manifest.json").write_text(json.dumps(rows, indent=2) + "\n")
            print(f"{len(rows)}/10 count={count} seed={seed} status={row['status']} "
                  f"attempts={row['attempt_count']}", flush=True)
    cell_w, cell_h, label_h = 640, 480, 28
    sheet = np.full((5*(cell_h+label_h), 2*cell_w, 3), 235, dtype=np.uint8)
    for index, row in enumerate(rows):
        x = (index % 2)*cell_w
        y = (index // 2)*(cell_h+label_h)
        label = f"{row['object_count']} objects  seed {row['seed']}  {row['status']}"
        cv2.putText(sheet, label, (x+12, y+20), cv2.FONT_HERSHEY_SIMPLEX,
                    .60, (20, 20, 20), 2, cv2.LINE_AA)
        if row["first_frame"]:
            frame = cv2.imread(row["first_frame"])
            if frame is not None:
                sheet[y+label_h:y+label_h+cell_h, x:x+cell_w] = cv2.resize(
                    frame, (cell_w, cell_h))
    if not cv2.imwrite(str(output / "contact_sheet.png"), sheet):
        raise RuntimeError("could not save batch contact sheet")
    summary = {"count": len(rows), "passed": sum(row["status"] == "pass" for row in rows),
               "failed": [row["seed"] for row in rows if row["status"] != "pass"],
               "contact_sheet": str(output / "contact_sheet.png")}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    if summary["passed"] != 10:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
