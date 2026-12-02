"""Finalize the active library as one USD per class, plus snapshots/."""

from __future__ import annotations

import json
import os
from pathlib import Path

from pxr import Sdf, Usd

ROOT = Path(__file__).resolve().parents[1]
ASSET_ROOT = Path("/nfs_us/david_chen/yamlab_assets/mvp_dish/real2sim")
LIB = ASSET_ROOT / "objects/real2sim"
CATALOG = LIB / "catalog.json"
ARCHIVE = ROOT / "archive/assets"
MANIFEST = Path("/nfs_us/david_chen/yamlab_output/mvp_dish/real2sim") / "full_asset_walkaround/manifest.json"


def relink(link: Path, target: Path) -> None:
    if not link.is_symlink():
        raise ValueError(f"Expected compatibility link: {link}")
    link.unlink()
    link.symlink_to(Path(os.path.relpath(target, link.parent)))


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def main() -> None:
    data = json.loads(CATALOG.read_text())
    assets = data["assets"]
    if all(Path(item["usd"]).parent == LIB / item["class"] for item in assets):
        print(f"Already flat: {len(assets)} assets")
        return
    retired = [item for item in assets if "__variant_01" in Path(item["usd"]).parent.name]
    keep = [item for item in assets if item not in retired]
    if len(retired) != 2 or len(keep) != 101:
        raise ValueError(f"Expected two retired, 101 kept; found {len(retired)}, {len(keep)}")
    names = [(item["class"], item["id"]) for item in keep]
    if len(names) != len(set(names)):
        raise ValueError("Repeated active class/asset name")
    bounds = {(item["batch"], item["id"]): item["bounds_m"] for item in
              json.loads(MANIFEST.read_text())["assets"]}
    source_registry = json.loads((LIB / "registry.json").read_text())
    reset_by_name = {item["name"]: item for item in source_registry["assets"]}
    archive_index_path = ARCHIVE / "archive_index.json"
    archive_index = json.loads(archive_index_path.read_text())
    (LIB / "textures").mkdir(exist_ok=True)

    for item in retired:
        old = Path(item["usd"])
        destination = ARCHIVE / "retired_duplicate_candidates" / item["id"] / old.name
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        old.rename(destination)
        old.parent.rmdir()
        snapshot = Path(item["snapshot"])
        snapshot.rename(destination.parent / "snapshot.png")
        relink(Path(item["original_usd_link"]), destination)
        archive_index["archived_compiled_assets"].append({
            "old_path": str(old), "archived_path": str(destination),
            "reason": "removed duplicate variant_01 from active library"})

    for item in keep:
        old = Path(item["usd"])
        cls, name = item["class"], item["id"]
        target = LIB / cls / f"{name}.usd"
        if target.exists():
            raise FileExistsError(target)
        stage = Usd.Stage.Open(str(old))
        if stage is None:
            raise ValueError(old)
        dependencies = []
        for prim in stage.Traverse():
            for attr in prim.GetAttributes():
                value = attr.Get()
                if isinstance(value, Sdf.AssetPath) and value.path:
                    source = Path(value.resolvedPath)
                    if not source.is_file() or source.parent != old.parent / "textures":
                        raise ValueError(f"Unexpected asset dependency: {old}, {value.path}")
                    dependencies.append((source, attr.GetPath(), value.path))
        old.rename(target)
        item["usd"] = str(target)
        stage = Usd.Stage.Open(str(target))
        for source, attr_path, old_path in dependencies:
            texture = LIB / "textures" / cls / f"{name}__{source.name}"
            if texture.exists():
                raise FileExistsError(texture)
            texture.parent.mkdir(parents=True, exist_ok=True)
            source.rename(texture)
            relative = os.path.relpath(texture, target.parent)
            stage.GetAttributeAtPath(attr_path).Set(Sdf.AssetPath(relative))
            old_texture_alias = (Path(item["original_usd_link"]).parent / "textures" /
                                 source.name) if item.get("original_usd_link") else None
            if old_texture_alias and old_texture_alias.is_symlink():
                relink(old_texture_alias, texture)
            if item["batch"] == "cumulative_reset":
                reset_by_name[name]["texture"] = str(texture.relative_to(ASSET_ROOT))
        stage.GetRootLayer().Save()
        texture_folder = old.parent / "textures"
        if texture_folder.exists():
            texture_folder.rmdir()
        old.parent.rmdir()
        if item.get("original_usd_link"):
            relink(Path(item["original_usd_link"]), target)
        if item["batch"] == "cumulative_reset":
            reset_by_name[name]["usd"] = str(target.relative_to(ASSET_ROOT))
        item["bounds_m"] = bounds[(item["batch"], name)]
        old_snapshot = Path(item["snapshot"])
        new_snapshot = LIB / cls / "snapshots" / f"{name}.png"
        new_snapshot.parent.mkdir(exist_ok=True)
        if new_snapshot.exists():
            raise FileExistsError(new_snapshot)
        old_snapshot.rename(new_snapshot)
        item["snapshot"] = str(new_snapshot)

    for cls in ("dishes", "bowls", "cups", "mugs", "tumblers", "bins"):
        (LIB / cls / "snapshot").rmdir()
    data["assets"] = keep
    write_json(CATALOG, data)
    write_json(LIB / "registry.json", source_registry)
    write_json(archive_index_path, archive_index)
    print("Active catalog: 92 objects, 9 bins; two variant_01 candidates retired")


if __name__ == "__main__":
    main()
