"""Organize compiled object/bin USDs using the full walkaround manifest.

Physical USD/texture files move into the class catalog or archive. Relative
symlinks at old locations preserve historical registries and reproducibility.
Raw source imagery, meshes, reports, and non-object assets are not relocated.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from pxr import Sdf, Usd

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = Path("/nfs_us/david_chen/yamlab_assets/mvp_dish/real2sim") / "objects/real2sim"
ARCHIVE = ROOT / "archive/assets"
OUTPUT_ROOT = Path("/nfs_us/david_chen/yamlab_output/mvp_dish/real2sim")
MANIFEST = OUTPUT_ROOT / "full_asset_walkaround/manifest.json"
CLASSES = ("dishes", "bowls", "cups", "mugs", "tumblers", "bins")


def asset_class(item: dict) -> str:
    if item["kind"] == "bin":
        return "bins"
    name = item["id"].lower()
    if "mug" in name:
        return "mugs"
    if "tumbler" in name:
        return "tumblers"
    if "cup" in name:
        return "cups"
    if "bowl" in name:
        return "bowls"
    return "dishes"


def asset_dependencies(usd: Path) -> list[Path]:
    stage = Usd.Stage.Open(str(usd))
    if stage is None:
        raise ValueError(f"Cannot open USD: {usd}")
    deps = set()
    for prim in stage.Traverse():
        for attr in prim.GetAttributes():
            value = attr.Get()
            if isinstance(value, Sdf.AssetPath) and value.path and not Path(value.path).is_absolute():
                rel = Path(value.path)
                if ".." in rel.parts:
                    raise ValueError(f"Dependency escapes asset folder: {usd}: {rel}")
                source = usd.parent / rel
                if not source.is_file():
                    raise FileNotFoundError(source)
                deps.add(rel)
    return sorted(deps)


def relocate(source: Path, destination: Path) -> None:
    if source.is_symlink():
        if source.resolve() != destination.resolve():
            raise ValueError(f"Unexpected existing link: {source}")
        return
    if not source.is_file() or destination.exists():
        raise ValueError(f"Cannot move {source} to {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    source.rename(destination)
    source.symlink_to(Path(os.path.relpath(destination, source.parent)))


def candidates() -> list[Path]:
    roots = [LIBRARY, ROOT / "ab_test"]
    result = []
    for base in roots:
        for path in base.rglob("*"):
            if path.suffix not in (".usd", ".usda", ".usdc") or path.is_symlink():
                continue
            if base == ROOT / "ab_test" and not any(
                part in ("assets", "bins") for part in path.relative_to(base).parts
            ):
                continue
            result.append(path)
    return sorted(result)


def archive_output_variants(apply: bool) -> None:
    variant_dir = OUTPUT_ROOT / "reset_2026_10_13/variants"
    variants = sorted(path for path in variant_dir.rglob("*.usd") if not path.is_symlink())
    print(f"Output variant USDs to archive: {len(variants)}")
    if not apply:
        return
    archive_index = ARCHIVE / "archive_index.json"
    index = json.loads(archive_index.read_text())
    for source in variants:
        stage = Usd.Stage.Open(str(source))
        if stage is None:
            raise ValueError(source)
        # Variant textures live in the active catalog. Make those references
        # absolute before moving the variant so the archive remains loadable.
        for prim in stage.Traverse():
            for attr in prim.GetAttributes():
                value = attr.Get()
                if isinstance(value, Sdf.AssetPath) and value.path and not Path(value.path).is_absolute():
                    resolved = (source.parent / value.path).resolve()
                    if not resolved.is_file():
                        raise FileNotFoundError(resolved)
                    attr.Set(Sdf.AssetPath(str(resolved)))
        stage.GetRootLayer().Save()
        destination = ARCHIVE / "output" / source.relative_to(OUTPUT_ROOT)
        relocate(source, destination)
        index["archived_compiled_assets"].append({
            "old_path": str(source), "archived_path": str(destination)})
    archive_index.write_text(json.dumps(index, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--archive-variants", action="store_true")
    args = parser.parse_args()
    if args.archive_variants:
        archive_output_variants(args.apply)
        return
    included = json.loads(MANIFEST.read_text())["assets"]
    selected = {Path(item["usd"]): item for item in included}
    if len(selected) != len(included):
        raise ValueError("Walkaround has duplicate compiled USD paths")
    catalog_path = LIBRARY / "catalog.json"
    if catalog_path.is_file():
        catalog = json.loads(catalog_path.read_text())["assets"]
        catalog_keys = {(entry["batch"], entry["id"], entry["kind"]) for entry in catalog}
        included_keys = {(entry["batch"], entry["id"], entry["kind"]) for entry in included}
        if catalog_keys == included_keys and all(Path(entry["usd"]).is_file()
                                                for entry in catalog):
            for entry in catalog:
                stage = Usd.Stage.Open(entry["usd"])
                if stage is None:
                    raise ValueError(f"Cannot open catalog USD: {entry['usd']}")
                for prim in stage.Traverse():
                    for attr in prim.GetAttributes():
                        value = attr.Get()
                        if isinstance(value, Sdf.AssetPath) and value.path:
                            if not Path(value.resolvedPath).is_file():
                                raise FileNotFoundError(value.path)
            print(f"Already organized: {len(catalog)} catalog assets")
            return
    existing = candidates()
    missing = set(selected) - set(existing)
    if missing:
        raise ValueError(f"Missing walkaround assets: {sorted(missing)}")
    plan = []
    for source in existing:
        item = selected.get(source)
        if item:
            cls = asset_class(item)
            destination = LIBRARY / cls / item["batch"] / item["id"] / ("asset" + source.suffix)
            status = "included"
        else:
            cls = None
            destination = ARCHIVE / source.relative_to(ROOT)
            status = "archived"
        plan.append({"source": source, "destination": destination,
                     "status": status, "class": cls,
                     "dependencies": asset_dependencies(source)})
    if len([p for p in plan if p["status"] == "included"]) != 103:
        raise ValueError("Expected exactly 103 included compiled assets")
    destinations = [p["destination"] for p in plan]
    if len(destinations) != len(set(destinations)):
        raise ValueError("Destination collision")
    summary = Counter((p["status"], p["class"]) for p in plan)
    print("Plan:", dict(summary))
    if not args.apply:
        return
    for cls in CLASSES:
        (LIBRARY / cls / "snapshot").mkdir(parents=True, exist_ok=True)
    catalog = []
    for item in plan:
        source, destination = item["source"], item["destination"]
        for rel in item["dependencies"]:
            relocate(source.parent / rel, destination.parent / rel)
        relocate(source, destination)
        if item["status"] == "included":
            original = selected[source]
            entry = {"id": original["id"], "batch": original["batch"],
                     "kind": original["kind"], "method": original["method"],
                     "class": item["class"], "usd": str(destination),
                     "original_usd_link": str(source),
                     "snapshot": str(LIBRARY / item["class"] / "snapshot"
                                     / f"{original['batch']}__{original['id']}.png")}
            catalog.append(entry)
    # Verify relative materials resolve from the new canonical locations.
    for entry in catalog:
        asset_dependencies(Path(entry["usd"]))
    (LIBRARY / "catalog.json").write_text(json.dumps({"assets": catalog}, indent=2) + "\n")
    (ARCHIVE / "archive_index.json").write_text(json.dumps({
        "source_manifest": str(MANIFEST),
        "archived_compiled_assets": [
            {"old_path": str(p["source"]), "archived_path": str(p["destination"])}
            for p in plan if p["status"] == "archived"],
        "note": "Historical paths are compatibility links to the archived files."
    }, indent=2) + "\n")
    print(f"Wrote catalog with {len(catalog)} included assets; archived "
          f"{sum(p['status'] == 'archived' for p in plan)} compiled assets")


if __name__ == "__main__":
    main()
