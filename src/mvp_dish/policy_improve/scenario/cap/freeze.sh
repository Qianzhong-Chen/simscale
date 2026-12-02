#!/usr/bin/env bash
# Freeze the CaP code for a GPU job: copies kinematics.py, cap_core.py and expert_*.py into frozen/<tag>/ (write-once)
# and prints the sha256 list. Jobs then use --policy py:<cap>/frozen/<tag>/expert_<scene>.py:<Class>, so editing the
# working files never changes a queued or running job.
set -euo pipefail
TAG=${1:?tag}
HERE=$(cd "$(dirname "$0")" && pwd)
DST=$HERE/frozen/$TAG
[[ -e $DST ]] && { echo "$DST exists (write-once)"; exit 1; }
mkdir -p "$DST"
cp "$HERE"/kinematics.py "$HERE"/cap_core.py "$HERE"/collision.py "$HERE"/expert_*.py "$DST"/
chmod a-w "$DST"/*.py
sha256sum "$DST"/*.py
