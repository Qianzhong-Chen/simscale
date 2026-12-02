"""common/recorder/check_format_gate.py on already-exported episodes, e.g. the cut_after_release.py output
(pim-alphanist). The gate's own step 1 re-exports raw recorder episodes; here that one call is replaced by a copy of
--episodes-dir into the gate's export folder, so steps 2-4 (layout/shape/dtype/video/metadata checks, gripper
checks, converter, pi05 dataloader) run unchanged on the given episodes. check_format_gate.py is imported, not edited.

    ~/openpi/.venv/bin/python src/mvp_dish/policy_improve/alphanist/anj/format_gate_cut.py \
        --episodes-dir <dir with episode_*> -- --record-dir <scratch dir> --lerobot-home <scratch> --report <json>

The gate writes <record-dir>/format_gate_NOT_TRAINING/... (use a scratch --record-dir).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDER = HERE.parents[1] / "common" / "recorder"
ENV_KEY = "ANJ_GATE_EPISODES_DIR"  # survives the gate's os.execve re-exec


class _ExportShim:
    """subprocess stand-in for check_format_gate: its export_raw_to_yam.py call copies the given episodes instead."""

    def __init__(self, episodes: Path):
        self.episodes = episodes

    def __getattr__(self, name):
        return getattr(subprocess, name)

    def run(self, cmd, *args, **kwargs):
        if len(cmd) > 1 and Path(str(cmd[1])).name == "export_raw_to_yam.py":
            out = Path(cmd[cmd.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            eps = sorted(p for p in self.episodes.glob("episode_*") if p.is_dir())
            for ep in eps:
                if not (out / ep.name).exists():
                    shutil.copytree(ep, out / ep.name)
            return subprocess.CompletedProcess(cmd, 0, stdout=f"copied {len(eps)} episodes from {self.episodes}",
                                               stderr="")
        return subprocess.run(cmd, *args, **kwargs)


def main() -> None:
    argv = sys.argv[1:]
    if os.environ.get(ENV_KEY):
        episodes = Path(os.environ[ENV_KEY])
    else:
        if len(argv) < 2 or argv[0] != "--episodes-dir":
            sys.exit(__doc__)
        episodes = Path(argv[1]).resolve()
        argv = argv[2:]
        if argv[:1] == ["--"]:
            argv = argv[1:]
        os.environ[ENV_KEY] = str(episodes)
        sys.argv = [sys.argv[0], *argv]
    if not any(episodes.glob("episode_*")):
        sys.exit(f"no episode_* under {episodes}")
    sys.path.insert(0, str(RECORDER))
    import check_format_gate as gate
    gate.subprocess = _ExportShim(episodes)
    gate.main()


if __name__ == "__main__":
    main()
