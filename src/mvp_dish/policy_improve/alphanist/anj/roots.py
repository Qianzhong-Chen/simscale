"""Host roots for AlphaNIST-J. Configs and generated JSON store root-relative paths; this module resolves them.

Defaults are the workstation NFS roots. Another host (dgx02 has no /nfs_us_2 or /nfs_us) sets
    ANJ_ASSET_ROOT   copy of /nfs_us_2/david_chen/yamlab_assets       (mvp_dish/... below it)
    ANJ_OUTPUT_ROOT  copy of /nfs_us_2/david_chen/yamlab_output
    ANJ_CKPT_ROOT    copy of /nfs_us/david_chen/rl_ckpt                (warm-start checkpoint, new runs)
    ANJ_DATA_ROOT    copy of /nfs_us/david_chen/dataset                (only to rebuild the start pool)
YAML values may use ${ASSETS}, ${OUTPUT}, ${CKPT} and ${DATA}; JSON written here stores paths relative to a root.
"""
from __future__ import annotations

import os
from pathlib import Path

NFS_ASSETS = "/nfs_us_2/david_chen/yamlab_assets"
NFS_OUTPUT = "/nfs_us_2/david_chen/yamlab_output"
NFS_CKPT = "/nfs_us/david_chen/rl_ckpt"
NFS_DATA = "/nfs_us/david_chen/dataset"
_ENV = {"ASSETS": ("ANJ_ASSET_ROOT", NFS_ASSETS), "OUTPUT": ("ANJ_OUTPUT_ROOT", NFS_OUTPUT),
        "CKPT": ("ANJ_CKPT_ROOT", NFS_CKPT), "DATA": ("ANJ_DATA_ROOT", NFS_DATA)}
# Stale or host-specific prefixes that may appear in older catalogs/configs, mapped to a root key.
_PREFIXES = (("/nfs_us/david_chen/yamlab_assets", "ASSETS"), (NFS_ASSETS, "ASSETS"),
             ("/nfs_us/david_chen/yamlab_output", "OUTPUT"), (NFS_OUTPUT, "OUTPUT"),
             (NFS_CKPT, "CKPT"), (NFS_DATA, "DATA"))
AN_J_V1 = "mvp_dish/policy_improve/alphanist/an_j_v1"  # generated inputs (relative to ASSETS)
BUILD_REPORTS = "mvp_dish/policy_improve/alphanist/an_j_build"  # relative to OUTPUT


def root(key: str) -> Path:
    variable, default = _ENV[key]
    return Path(os.environ.get(variable) or default)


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
