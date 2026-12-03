"""Host roots for the mvp_dish RL code (online RL and AlphaNIST-J).

Code and asset JSON written on our machines carry absolute NFS paths. Another host sets these variables and keeps
the same layout below its own roots; an unset variable keeps today's NFS location, so our machines see no change.

    YAMLAB_ASSETS  copy of /nfs_us_2/david_chen/yamlab_assets (mvp_dish/... below it)
    YAMLAB_OUTPUT  copy of /nfs_us_2/david_chen/yamlab_output (run outputs are written here)
    YAMLAB_CKPT    checkpoints: rl_ckpt/ (NFS /nfs_us/david_chen/rl_ckpt) and pi05_ckpt/ (NFS /nfs_us_2/david_chen/pi05_ckpt)
    YAMLAB_DATA    datasets (NFS /nfs_us_2/david_chen/dataset); yam_station_eval/ and real2sim2real_data/ below it

The first AlphaNIST runs read a reset bank and a geometry cache from NFS real2sim2real_data/; those two inputs ship in
the asset bundle and resolve to $YAMLAB_ASSETS/mvp_dish/real2sim2real_data/{alphanist_reset_bank,alphanist_geometry_cache}.
Stale prefixes (/nfs_us/david_chen/yamlab_*, /nfs_us/david_chen/dataset, /nfs_us/david_chen/pi05_ckpt) map to the
same roots, and /home/david_chen/yamlab (old configs) to the repo holding this file. Stored paths may also be relative
to the asset root (mvp_dish/...) or start with a ${ROOT} token (${ASSETS}, ${OUTPUT}, ${DATA}, ${CKPT} = ${RL_CKPT},
${PI05_CKPT}, ${STATION_EVAL}, ${R2S2R_DATA}, ${R2S2R_BANKS}, ${R2S2R_GEOMETRY}, ${REPO}).
Standard library only: Isaac, openpi and plain-CPU processes all import it.
"""
from __future__ import annotations

import os
from pathlib import Path

# root -> (variable, folder below the variable's directory, NFS location when the variable is unset)
ROOTS = {
    "ASSETS": ("YAMLAB_ASSETS", "", "/nfs_us_2/david_chen/yamlab_assets"),
    "OUTPUT": ("YAMLAB_OUTPUT", "", "/nfs_us_2/david_chen/yamlab_output"),
    "DATA": ("YAMLAB_DATA", "", "/nfs_us_2/david_chen/dataset"),
    "RL_CKPT": ("YAMLAB_CKPT", "rl_ckpt", "/nfs_us/david_chen/rl_ckpt"),
    "PI05_CKPT": ("YAMLAB_CKPT", "pi05_ckpt", "/nfs_us_2/david_chen/pi05_ckpt"),
    "STATION_EVAL": ("YAMLAB_DATA", "yam_station_eval", "/nfs_us_2/david_chen/yam_station_eval"),
    "R2S2R_DATA": ("YAMLAB_DATA", "real2sim2real_data", "/nfs_us/david_chen/real2sim2real_data"),
    "R2S2R_BANKS": ("YAMLAB_ASSETS", "mvp_dish/real2sim2real_data/alphanist_reset_bank",
                    "/nfs_us/david_chen/real2sim2real_data/alphanist_reset_bank"),
    "R2S2R_GEOMETRY": ("YAMLAB_ASSETS", "mvp_dish/real2sim2real_data/alphanist_geometry_cache",
                       "/nfs_us/david_chen/real2sim2real_data/alphanist_geometry_cache"),
    "REPO": ("", "", str(Path(__file__).resolve().parents[2])),  # this checkout; no variable
}
ALIASES = {"CKPT": "RL_CKPT"}  # AlphaNIST-J configs: ${CKPT} is the rl_ckpt root
# Known NFS prefixes, live and stale, and the root each one maps to.
PREFIXES = (
    ("/nfs_us_2/david_chen/yamlab_assets", "ASSETS"),
    ("/nfs_us/david_chen/yamlab_assets", "ASSETS"),  # moved to /nfs_us_2
    ("/nfs_us_2/david_chen/yamlab_output", "OUTPUT"),
    ("/nfs_us/david_chen/yamlab_output", "OUTPUT"),  # moved to /nfs_us_2
    ("/nfs_us_2/david_chen/dataset", "DATA"),
    ("/nfs_us/david_chen/dataset", "DATA"),  # moved to /nfs_us_2
    ("/nfs_us/david_chen/rl_ckpt", "RL_CKPT"),
    ("/nfs_us_2/david_chen/pi05_ckpt", "PI05_CKPT"),
    ("/nfs_us/david_chen/pi05_ckpt", "PI05_CKPT"),  # moved to /nfs_us_2
    ("/nfs_us_2/david_chen/yam_station_eval", "STATION_EVAL"),
    ("/nfs_us/david_chen/real2sim2real_data/alphanist_reset_bank", "R2S2R_BANKS"),  # before the general entry
    ("/nfs_us/david_chen/real2sim2real_data/alphanist_geometry_cache", "R2S2R_GEOMETRY"),
    ("/nfs_us/david_chen/real2sim2real_data", "R2S2R_DATA"),
    ("/home/david_chen/yamlab", "REPO"),  # old configs point at the shared checkout
)


def root(name: str) -> Path:
    """This host's directory for a root name (ASSETS, OUTPUT, DATA, RL_CKPT/CKPT, PI05_CKPT, ...)."""
    variable, folder, default = ROOTS[ALIASES.get(name, name)]
    value = os.environ.get(variable) if variable else None
    return Path(value) / folder if value else Path(default)


def assets(*parts: str) -> Path:
    return root("ASSETS").joinpath(*parts)


def output(*parts: str) -> Path:
    return root("OUTPUT").joinpath(*parts)


def data(*parts: str) -> Path:
    return root("DATA").joinpath(*parts)


def split_nfs(path) -> tuple[str, str] | None:
    """(root name, rest) when `path` starts with a known NFS prefix, else None."""
    text = str(path)
    for prefix, name in PREFIXES:
        if text == prefix or text.startswith(prefix + "/"):
            return name, text[len(prefix):].lstrip("/")
    return None


def expand(text: str) -> str:
    """Replace ${ROOT} tokens with this host's directories."""
    if "${" not in text:
        return text
    for name in (*ROOTS, *ALIASES):
        text = text.replace("${" + name + "}", str(root(name)))
    if "${" in text:
        raise ValueError(f"unknown root variable in {text!r}")
    return text


def resolve(path) -> Path:
    """A stored path on this host: ${ROOT} tokens expanded, known NFS prefixes remapped, a relative path taken as
    relative to the asset root (mvp_dish/...); any other absolute path is returned unchanged."""
    text = expand(str(path))
    hit = split_nfs(text)
    if hit is not None:
        name, rest = hit
        return root(name) / rest if rest else root(name)
    if not text.startswith("/"):
        return root("ASSETS") / text
    return Path(text)


def resolve_str(path) -> str:
    return str(resolve(path))


def remap(value):
    """resolve() for every stored path in a config/JSON value (dicts, lists, tuples recursively): strings that start
    with a known NFS prefix or a ${ROOT} token. Other strings, root-relative ones included, are returned unchanged."""
    if isinstance(value, dict):
        return {k: remap(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(remap(v) for v in value)
    if isinstance(value, str) and (value.startswith("${") or split_nfs(value) is not None):
        return resolve_str(value)
    return value
