"""Remove batch folders from the compiled real2sim asset catalog.

Source batch and method remain in catalog.json. Only duplicate asset names
receive neutral variant suffixes. Old A/B paths keep compatibility symlinks;
obsolete root-level reset USD and texture links are removed.
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSET_ROOT = Path("/nfs_us/david_chen/yamlab_assets/mvp_dish/real2sim")
LIBRARY = ASSET_ROOT / "objects/real2sim"
CATALOG = LIBRARY / "catalog.json"
WALKAROUND = Path("/nfs_us/david_chen/yamlab_output/mvp_dish/real2sim") / "full_asset_walkaround/manifest.json"
SOURCE_REGISTRIES = {
    ("cumulative_reset", "object"): LIBRARY / "registry.json",
    ("ab_team_a", "object"): ROOT / "ab_test/team_a/assets/registry.json",
    ("ab_team_a", "bin"): ROOT / "ab_test/team_a/bins/registry.json",
    ("hybrid_batch_02", "object"): ROOT / "ab_test/hybrid_batch_02/assets/registry.json",
    ("hybrid_batch_02", "bin"): ROOT / "ab_test/hybrid_batch_02/bins/registry.json",
    ("hybrid_batch_20_accepted", "object"):
        ROOT / "ab_test/hybrid_batch_20/accepted/assets/registry.json",
}


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def main() -> None:
    data = json.loads(CATALOG.read_text())
    entries = data["assets"]
    registries = {}
    for key, path in SOURCE_REGISTRIES.items():
        registries[key] = {row.get("id") or row.get("name"): row
                           for row in json.loads(path.read_text())["assets"]}
    for item in entries:
        registry = SOURCE_REGISTRIES[(item["batch"], item["kind"])]
        record = registries[(item["batch"], item["kind"])][item["id"]]
        evidence = record.get("evidence", {})
        source = {"registry": str(registry.relative_to(ROOT) if registry.is_relative_to(ROOT) else registry),
                  "episode_id": record.get("episode_id"),
                  "video": record.get("source_video") or evidence.get("source_video"),
                  "frame": record.get("source_frame", evidence.get("source_frame"))}
        item["source"] = {key: value for key, value in source.items() if value is not None}
    if all(Path(item["usd"]).parent == LIBRARY / item["class"] for item in entries):
        write_json(CATALOG, data)
        print(f"Already class-flat: {len(entries)} assets; source metadata refreshed")
        return
    counts = Counter((item["class"], item["id"]) for item in entries)
    duplicate_number: dict[tuple[str, str], int] = defaultdict(int)
    paths: dict[str, str] = {}
    reset_textures: dict[str, str] = {}
    moved = 0
    for item in entries:
        old = Path(item["usd"])
        key = (item["class"], item["id"])
        duplicate_number[key] += 1
        folder = (item["id"] if counts[key] == 1 else
                  f"{item['id']}__variant_{duplicate_number[key]:02d}")
        dest_dir = LIBRARY / item["class"] / folder
        new = dest_dir / old.name
        if old == new:
            continue
        if dest_dir.exists():
            raise FileExistsError(dest_dir)
        original_link = Path(item["original_usd_link"])
        if not old.is_file() or not original_link.is_symlink():
            raise ValueError(f"Broken catalog source: {old}")
        old.parent.rename(dest_dir)
        moved += 1
        paths[str(old)] = str(new)
        paths[str(original_link)] = str(new)
        if item["batch"] == "cumulative_reset":
            original_link.unlink()
            texture_link = LIBRARY / "textures" / f"{item['id']}.png"
            texture_new = dest_dir / "textures" / f"{item['id']}.png"
            if texture_link.is_symlink():
                reset_textures[str(texture_link)] = str(texture_new)
                texture_link.unlink()
            item.pop("original_usd_link")
        else:
            original_link.unlink()
            original_link.symlink_to(Path(os.path.relpath(new, original_link.parent)))
            for texture in (dest_dir / "textures").glob("*"):
                old_texture_link = original_link.parent / "textures" / texture.name
                if old_texture_link.is_symlink():
                    old_texture_link.unlink()
                    old_texture_link.symlink_to(Path(os.path.relpath(
                        texture, old_texture_link.parent)))
        item["usd"] = str(new)
        old_snapshot = Path(item["snapshot"])
        new_snapshot = LIBRARY / item["class"] / "snapshot" / f"{folder}.png"
        if not old_snapshot.is_file() or new_snapshot.exists():
            raise ValueError(f"Cannot move snapshot: {old_snapshot} -> {new_snapshot}")
        old_snapshot.rename(new_snapshot)
        item["snapshot"] = str(new_snapshot)

    # The reset registry is still used by demos and randomization. Record the
    # new compiled and texture locations there instead of keeping root aliases.
    reset_registry = LIBRARY / "registry.json"
    reset_data = json.loads(reset_registry.read_text())
    for entry in reset_data["assets"]:
        old_usd = ASSET_ROOT / entry["usd"] if not Path(entry["usd"]).is_absolute() else Path(entry["usd"])
        old_texture = ASSET_ROOT / entry["texture"] if not Path(entry["texture"]).is_absolute() else Path(entry["texture"])
        if str(old_usd) not in paths or str(old_texture) not in reset_textures:
            raise ValueError(f"No flattened path for {entry['name']}")
        entry["usd"] = str(Path(paths[str(old_usd)]).relative_to(ASSET_ROOT))
        entry["texture"] = str(Path(reset_textures[str(old_texture)]).relative_to(ASSET_ROOT))
    write_json(reset_registry, reset_data)

    # The walkaround manifest is the source of truth for its rendered set.
    walkaround = json.loads(WALKAROUND.read_text())
    for entry in walkaround["assets"]:
        if entry["usd"] in paths:
            entry["usd"] = paths[entry["usd"]]
    write_json(WALKAROUND, walkaround)
    write_json(CATALOG, data)
    for cls in ("dishes", "bowls", "cups", "mugs", "tumblers", "bins"):
        for batch_dir in (LIBRARY / cls).iterdir():
            if batch_dir.is_dir() and batch_dir.name != "snapshot" and not any(batch_dir.iterdir()):
                batch_dir.rmdir()
    print(f"Flattened {moved} asset folders; removed 40 reset USD and texture aliases")


if __name__ == "__main__":
    main()
