"""Run independent, source-bin IK checks and archive unsuccessful attempts."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[2]
RUN = Path("/nfs_us/david_chen/yamlab_output/mvp_dish/real2sim") / "reset_2026_10_13"
MANIFEST = RUN / "variants/seed_20261013/manifest.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("assets", nargs="+")
    args = parser.parse_args()
    accepted = RUN / "ik_demos/single_asset_checks"
    failed = RUN / "failed_attempts/single_asset_checks"
    logs = ROOT / "reports/reset_2026_10_13/single_asset_logs"
    for path in (accepted, failed, logs):
        path.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["OMNI_KIT_ACCEPT_EULA"] = "YES"
    env["PYTHONPATH"] = str(WORKSPACE / "src")
    for name in args.assets:
        recipe = ROOT / f"configs/singles/single_{name}.json"
        if not recipe.is_file():
            raise FileNotFoundError(recipe)
        stem = f"single_{name}_seed_20261013"
        report = accepted / (stem + ".json")
        if report.is_file() and json.loads(report.read_text()).get("strict_validation_passed"):
            print(name, "already accepted", flush=True)
            continue
        command = [sys.executable, str(ROOT / "scripts/run_yam_ik_multi_place.py"),
                   "--recipe", str(recipe), "--variants-manifest", str(MANIFEST),
                   "--output-dir", str(accepted), "--headless", "--enable_cameras",
                   "--batch-exit"]
        with (logs / (name + ".log")).open("w") as stream:
            status = subprocess.run(command, cwd=WORKSPACE, env=env,
                                    stdout=stream, stderr=subprocess.STDOUT).returncode
        passed = status == 0 and report.is_file() and json.loads(report.read_text()).get("strict_validation_passed")
        if not passed:
            for extension in (".json", ".mp4", ".raw.mp4"):
                path = accepted / (stem + extension)
                if path.is_file():
                    shutil.move(str(path), str(failed / path.name))
        print(name, "accepted" if passed else "failed", f"exit={status}", flush=True)


if __name__ == "__main__":
    main()
