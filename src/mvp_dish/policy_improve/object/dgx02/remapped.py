"""Run a yamlab script with its hard-coded host paths remapped (hosts without /nfs_us_2, e.g. dgx02).

    PIM_PATH_MAP="/nfs_us_2/david_chen/yamlab_assets=/nfs_data/...,..." python remapped.py <script.py> [args...]

Loads <script.py> as a module (its `if __name__ == "__main__"` block does not run), pre-imports the modules whose
constants hold asset/output roots (eval_matched, reset_manager.core, run_openpi_sim), then rewrites every module-level
str / Path (and str/Path values inside module-level dicts, lists and tuples) that starts with an old prefix, in every
loaded module whose file lives in this checkout. Then it calls the script's main(). Later imports of those modules
return the patched objects, and argparse defaults built inside main() see the patched globals.

Extra (optional):
  PIM_CHILD_PY   path written into the script's PY / ISAAC_PY globals, so subprocesses it launches (record_drive ->
                 record_runner / export) also run through this wrapper (use object/dgx02/pyremap).
  PIM_REMAP_DRY  "1": print every rewritten constant and exit without calling main().
Physics, cameras, policy I/O and verifier code are untouched: only path strings change.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path, PurePath

REPO = Path(__file__).resolve().parents[5]


def parse_map() -> list[tuple[str, str]]:
    pairs = []
    for item in filter(None, os.environ.get("PIM_PATH_MAP", "").split(",")):
        old, new = item.split("=", 1)
        pairs.append((old.rstrip("/"), new.rstrip("/")))
    return sorted(pairs, key=lambda p: -len(p[0]))  # longest prefix first


def remap_value(v, pairs, changed, where):
    if isinstance(v, (str, PurePath)):
        s = str(v)
        for old, new in pairs:
            if s == old or s.startswith(old + "/"):
                out = new + s[len(old):]
                changed.append((where, s, out))
                return type(v)(out) if isinstance(v, PurePath) else out
        return v
    if isinstance(v, dict):
        for k in list(v):
            v[k] = remap_value(v[k], pairs, changed, f"{where}[{k!r}]")
        return v
    if isinstance(v, list):
        for i, x in enumerate(v):
            v[i] = remap_value(x, pairs, changed, f"{where}[{i}]")
        return v
    if isinstance(v, tuple) and not hasattr(v, "_fields"):
        return tuple(remap_value(x, pairs, changed, f"{where}[{i}]") for i, x in enumerate(v))
    return v


def patch_modules(pairs) -> list:
    changed = []
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if not f or not str(Path(f).resolve()).startswith(str(REPO) + "/"):
            continue
        for attr, val in list(vars(mod).items()):
            if attr.startswith("__"):
                continue
            new = remap_value(val, pairs, changed, f"{name}.{attr}")
            if new is not val:
                setattr(mod, attr, new)
    return changed


def main() -> None:
    script = Path(sys.argv[1]).resolve()
    sys.argv = [str(script), *sys.argv[2:]]
    pairs = parse_map()
    for p in (REPO / "src/mvp_dish/real2sim/us_mix_dish_real", REPO / "src/mvp_dish/policy/vla/scripts", REPO / "src"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    for name in ("eval_matched", "mvp_dish.real2sim.reset_manager.core", "run_openpi_sim"):
        try:
            importlib.import_module(name)
        except Exception as e:  # noqa: BLE001  (not every script needs every module)
            print(f"[remapped] pre-import {name} skipped: {type(e).__name__}: {e}", flush=True)
    spec = importlib.util.spec_from_file_location(script.stem, script)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[script.stem] = mod
    sys.path.insert(0, str(script.parent))
    spec.loader.exec_module(mod)
    changed = patch_modules(pairs)
    child = os.environ.get("PIM_CHILD_PY")
    if child:
        for g in ("PY", "ISAAC_PY"):
            if hasattr(mod, g):
                setattr(mod, g, Path(child))
                changed.append((f"{script.stem}.{g}", "-", child))
    print(f"[remapped] {script.name}: {len(changed)} path constants rewritten", flush=True)
    if os.environ.get("PIM_REMAP_DRY") == "1":
        for where, old, new in changed:
            print(f"  {where}: {old} -> {new}")
        return
    mod.main()


if __name__ == "__main__":
    main()
