"""Make isolated, source-bin IK checks for every transferred object."""

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"


def main():
    out = CONFIG / "singles"
    out.mkdir(parents=True, exist_ok=True)
    for episode_index in range(1, 6):
        source = json.loads((CONFIG / f"complex_{episode_index:02d}.json").read_text())
        for item in source["objects"]:
            recipe = copy.deepcopy(source)
            recipe["name"] = "single_" + item["asset"]
            recipe["require_both_arms"] = False
            recipe["objects"] = [copy.deepcopy(item)]
            path = out / (recipe["name"] + ".json")
            path.write_text(json.dumps(recipe, indent=2) + "\n")
            print(path)


if __name__ == "__main__":
    main()
