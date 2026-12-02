"""Host roots for AlphaNIST-J. Configs and generated JSON store root-relative paths; this module resolves them.

Roots come from src/mvp_dish/paths.py (YAMLAB_ASSETS, YAMLAB_OUTPUT, YAMLAB_CKPT, YAMLAB_DATA; unset = workstation
NFS). The older per-stack variables still work and take precedence:
    ANJ_ASSET_ROOT   copy of /nfs_us_2/david_chen/yamlab_assets       (mvp_dish/... below it)
    ANJ_OUTPUT_ROOT  copy of /nfs_us_2/david_chen/yamlab_output
    ANJ_CKPT_ROOT    copy of /nfs_us/david_chen/rl_ckpt                (warm-start checkpoint, new runs)
    ANJ_DATA_ROOT    copy of /nfs_us_2/david_chen/dataset              (only to rebuild the start pool)
YAML values may use ${ASSETS}, ${OUTPUT}, ${CKPT} and ${DATA}; JSON written here stores paths relative to a root.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

try:
    from mvp_dish import paths
except ModuleNotFoundError:  # anj/ or alphanist/ on sys.path without src/
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from mvp_dish import paths

NFS_ASSETS = paths.ROOTS["ASSETS"][2]
NFS_OUTPUT = paths.ROOTS["OUTPUT"][2]
NFS_CKPT = paths.ROOTS["RL_CKPT"][2]
NFS_DATA = paths.ROOTS["DATA"][2]
_ENV = {"ASSETS": "ANJ_ASSET_ROOT", "OUTPUT": "ANJ_OUTPUT_ROOT", "CKPT": "ANJ_CKPT_ROOT", "DATA": "ANJ_DATA_ROOT"}
# NFS prefixes (live and stale, from paths.py) that may appear in catalogs/configs, mapped to a root key here.
_PREFIXES = tuple((prefix, {"RL_CKPT": "CKPT"}.get(name, name)) for prefix, name in paths.PREFIXES
                  if name in ("ASSETS", "OUTPUT", "RL_CKPT", "DATA"))
AN_J_V1 = "mvp_dish/policy_improve/alphanist/an_j_v1"  # generated inputs (relative to ASSETS)
BUILD_REPORTS = "mvp_dish/policy_improve/alphanist/an_j_build"  # relative to OUTPUT


def root(key: str) -> Path:
    value = os.environ.get(_ENV[key])
    return Path(value) if value else paths.root(key)


def expand(value):
    """Expand ${ASSETS}/${OUTPUT}/${CKPT}/${DATA} in strings, recursively in dicts/lists."""
    if isinstance(value, dict):
        return {k: expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v) for v in value]
    if isinstance(value, str) and "${" in value:
        for key in _ENV:
            value = value.replace("${" + key + "}", str(root(key)))
        if "${" in value:
            raise ValueError(f"unknown root variable in {value!r}")
    return value


def asset_path(path: str | Path) -> Path:
    """A catalog/manifest path: relative to ASSETS, an NFS absolute path (remapped to this host), or local absolute."""
    text = str(path)
    if not text.startswith("/"):
        return root("ASSETS") / text
    for prefix, key in _PREFIXES:
        if text == prefix or text.startswith(prefix + "/"):
            return root(key) / text[len(prefix):].lstrip("/")
    return Path(text)


def relative_to_assets(path: str | Path) -> str:
    """Store an asset path relative to the asset root (never a /home path)."""
    text = str(path)
    for prefix, key in _PREFIXES + (((str(root("ASSETS"))), "ASSETS"),):
        if key == "ASSETS" and (text == prefix or text.startswith(prefix + "/")):
            return text[len(prefix):].lstrip("/")
    if text.startswith("/home/"):
        raise ValueError(f"refusing to store a home path: {text}")
    return text


def an_j_dir() -> Path:
    return root("ASSETS") / AN_J_V1


def build_reports_dir() -> Path:
    return root("OUTPUT") / BUILD_REPORTS
