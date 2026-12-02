"""Repo-path hygiene for everything the recorder writes (CLAUDE.md: never write /home/<user>/yamlab/... paths).

`sanitize(obj)` returns a copy of a JSON-like object in which every string that contains a yamlab checkout root
(this checkout, wherever it lives, plus the known workstation / dgx02 roots) has that root stripped, so
"/home/david_chen/yamlab/src/mvp_dish/x.py" -> "src/mvp_dish/x.py" and
"py:/home/david_chen/yamlab/src/.../expert.py:Cls" -> "py:src/.../expert.py:Cls". NFS paths are left absolute.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]  # .../<checkout>/src/mvp_dish/policy_improve/common/recorder/paths.py
KNOWN_ROOTS = ("/home/david_chen/yamlab", "/data/david_chen/yamlab", "/data/david_chen/yamlab_mvp_20261116")
_ROOTS = sorted({str(REPO_ROOT), *KNOWN_ROOTS}, key=len, reverse=True)


def rel(text: str) -> str:
    for root in _ROOTS:
        text = text.replace(root + "/", "")
    return text


def sanitize(obj):
    if isinstance(obj, str):
        return rel(obj)
    if isinstance(obj, dict):
        return {sanitize(k) if isinstance(k, str) else k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    return obj


def git_state() -> dict:
    def git(*cmd):
        return subprocess.run(["git", "-C", str(REPO_ROOT), *cmd], capture_output=True, text=True).stdout

    head = git("rev-parse", "HEAD").strip()
    dirty = bool(git("status", "--porcelain").strip())
    return {"git_commit": head or None, "git_dirty": dirty}
