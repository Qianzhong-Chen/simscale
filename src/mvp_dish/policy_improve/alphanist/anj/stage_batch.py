"""Sdf-level helpers for scene authoring checks (plain pxr; CPU tests need no Isaac).

env.py authors the pad materials, bin flags and object physics at spawn time (fast_spawn.py), so nothing is
edited per env after the scene exists. These helpers record what an authoring step writes (snapshot/delta/record),
replay or copy it to other env paths (replay/copy_subtree; used by the CPU tests to show the copies equal per-env
authoring) and produce the order-free, env-independent dumps that check_authoring.py compares (canonical).
Measured at 4096 envs: replaying ~3.7M specs in Python, or Sdf.CopySpec of the finger subtrees after the scene
exists, both stalled for >5 min, while the same copies on a bare layer take 15 s: the cost is the live stage's
change processing, which spawn-time authoring avoids.
"""
from __future__ import annotations

from pxr import Sdf

_LISTOP_ITEMS = ("explicitItems", "addedItems", "prependedItems", "appendedItems", "deletedItems", "orderedItems")


def _relative(path: Sdf.Path, root: Sdf.Path) -> str:
    return "." if path == root else str(path.MakeRelativePath(root))


def snapshot(layer: Sdf.Layer, root: str) -> dict:
    """{relative spec path: (kind, {info key: value})} for every prim/property spec under `root` in `layer`."""
    root = Sdf.Path(root)
    out = {}
    if not layer.GetPrimAtPath(root):
        return out

    def visit(path):
        spec = layer.GetObjectAtPath(path)
        if isinstance(spec, Sdf.PrimSpec):
            kind = "prim"
        elif isinstance(spec, Sdf.AttributeSpec):
            kind = "attribute"
        elif isinstance(spec, Sdf.RelationshipSpec):
            kind = "relationship"
        else:
            return
        out[_relative(path, root)] = (kind, {k: spec.GetInfo(k) for k in spec.ListInfoKeys()})
    layer.Traverse(root, visit)
    return out


def delta(before: dict, after: dict) -> list:
    """Specs added or changed between two snapshots: [(relative path, kind, {changed info}, is_new)], parents first.
    Removals are not expected from the authoring we record; they raise."""
    removed = sorted(set(before) - set(after))
    if removed:
        raise ValueError(f"recorded authoring removed specs: {removed[:5]}")
    out = []
    for path in sorted(after, key=lambda p: (p.count("/"), p)):
        kind, info = after[path]
        old = before.get(path)
        if old is None:
            out.append((path, kind, dict(info), True))
            continue
        if old[0] != kind:
            raise ValueError(f"spec kind changed at {path}")
        dropped = set(old[1]) - set(info)
        if dropped:
            raise ValueError(f"recorded authoring cleared {sorted(dropped)} at {path}")
        changed = {k: v for k, v in info.items() if k not in old[1] or old[1][k] != v}
        if changed:
            out.append((path, kind, changed, False))
    return out


def remap(value, src: Sdf.Path, dst: Sdf.Path):
    """Replace the `src` prefix by `dst` in path-valued data (paths, path list ops, lists)."""
    if isinstance(value, Sdf.Path):
        return value.ReplacePrefix(src, dst) if value.HasPrefix(src) else value
    if isinstance(value, Sdf.PathListOp):
        out = Sdf.PathListOp()
        if value.isExplicit:
            out.explicitItems = [remap(p, src, dst) for p in value.explicitItems]
        for name in _LISTOP_ITEMS[1:]:
            items = getattr(value, name)
            if items:
                setattr(out, name, [remap(p, src, dst) for p in items])
        return out
    if isinstance(value, (list, tuple)):
        return type(value)(remap(v, src, dst) for v in value)
    return value


def _join(root: Sdf.Path, rel: str) -> Sdf.Path:
    if rel == ".":
        return root
    if rel.startswith("."):  # a property of the root prim: ".name"
        return root.AppendProperty(rel[1:])
    return root.AppendPath(Sdf.Path(rel))


def replay(layer: Sdf.Layer, changes: list, src_root: str, dst_root: str) -> int:
    """Author `changes` (from delta) under dst_root, remapping src_root paths. Call inside one Sdf.ChangeBlock.
    The dst prims that existed in the source before the recording must exist (same composition)."""
    src, dst = Sdf.Path(src_root), Sdf.Path(dst_root)
    count = 0
    for rel, kind, info, is_new in changes:
        path = _join(dst, rel)
        if kind == "prim":
            spec = layer.GetPrimAtPath(path)
            if spec is None:
                if not is_new:
                    raise ValueError(f"{path} is missing in the destination (different composition?)")
                spec = Sdf.CreatePrimInLayer(layer, path)
            for key, value in info.items():
                spec.SetInfo(key, remap(value, src, dst))
        else:
            prim = layer.GetPrimAtPath(path.GetPrimPath())
            if prim is None:
                prim = Sdf.CreatePrimInLayer(layer, path.GetPrimPath())
            spec = layer.GetPropertyAtPath(path)
            info = dict(info)
            if spec is None:
                if kind == "attribute":
                    type_name = info.pop("typeName")
                    if not isinstance(type_name, Sdf.ValueTypeName):
                        type_name = Sdf.ValueTypeNames.Find(str(type_name))
                    spec = Sdf.AttributeSpec(prim, path.name, type_name,
                                             info.pop("variability", Sdf.VariabilityVarying),
                                             info.pop("custom", False))
                else:
                    spec = Sdf.RelationshipSpec(prim, path.name, info.pop("custom", False),
                                                info.pop("variability", Sdf.VariabilityUniform))
            targets = info.pop("targetPaths", None)
            connections = info.pop("connectionPaths", None)
            for key, value in info.items():
                spec.SetInfo(key, remap(value, src, dst))
            for listop, editor in ((targets, "targetPathList"), (connections, "connectionPathList")):
                if listop is None:
                    continue
                remapped = remap(listop, src, dst)
                target = getattr(spec, editor)
                if remapped.isExplicit:
                    target.explicitItems = list(remapped.explicitItems)
                for name in _LISTOP_ITEMS[1:]:
                    items = getattr(remapped, name)
                    if items:
                        setattr(target, name, list(items))
        count += 1
    return count


def record(layer: Sdf.Layer, roots: list, author) -> dict:
    """Run `author()` (normal Usd/Isaac Lab API on one env) and return {root: delta} for the given subtree roots."""
    before = {root: snapshot(layer, root) for root in roots}
    author()
    return {root: delta(before[root], snapshot(layer, root)) for root in roots}


def canonical(layer: Sdf.Layer, root: str, env_root: str, generic_root: str = "/ENV") -> dict:
    """Order-free, env-independent dump of every spec under root (paths rewritten env_root -> generic_root)."""
    src, dst = Sdf.Path(env_root), Sdf.Path(generic_root)
    out = {}
    for rel, (kind, info) in snapshot(layer, root).items():
        key = str(_join(Sdf.Path(root), rel).ReplacePrefix(src, dst))
        out[key] = {k: _text(remap(v, src, dst)) for k, v in sorted(info.items())}
        out[key]["_kind"] = kind
    return out


def _text(value):
    if isinstance(value, Sdf.PathListOp):
        return {n: sorted(str(p) for p in getattr(value, n)) for n in _LISTOP_ITEMS if getattr(value, n)}
    if isinstance(value, Sdf.TokenListOp):
        return {n: list(getattr(value, n)) for n in _LISTOP_ITEMS if getattr(value, n)}
    if isinstance(value, float):
        return round(value, 9)
    return str(value)


def check_clone_identical(layer: Sdf.Layer, rep_root: str, others: list) -> None:
    """Raise unless each of `others` holds the same specs as rep_root (paths relative), e.g. before authoring."""
    reference = canonical(layer, rep_root, rep_root)
    for other in others:
        if canonical(layer, other, other) != reference:
            raise ValueError(f"{other} is not clone-identical to {rep_root}; use replay() instead of copy_subtree()")


def outside(changes: dict, roots: list) -> list:
    """Changed spec paths (from record() on a parent root) that are not under any of `roots` (relative names)."""
    out = []
    for parent, items in changes.items():
        for rel, *_ in items:
            if rel == "." or not any(rel == r or rel.startswith(r + "/") or rel.startswith(r + ".") for r in roots):
                out.append(f"{parent}/{rel}")
    return out


def copy_subtree(layer: Sdf.Layer, src_root: str, dst_root: str) -> None:
    """Replace dst_root's spec subtree by src_root's (Sdf.CopySpec remaps paths inside the subtree)."""
    if not Sdf.CopySpec(layer, Sdf.Path(src_root), layer, Sdf.Path(dst_root)):
        raise RuntimeError(f"CopySpec {src_root} -> {dst_root} failed")
