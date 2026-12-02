"""Batch task-outcome verification and reset-scene evidence adapter.

The verifier consumes plain scene/evidence dictionaries; it does not generate
resets or import the reset manager.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .outcome import verify_report

DEFAULT_CONTRACT = Path(__file__).with_name("task_contract.json")
STATUS_CODE = {"pass": 1, "fail": 0, "unknown": -1, "error": -2}


@dataclass
class VerificationBatchResult:
    """Per-environment decisions plus dense status codes in ``env_ids`` order."""

    env_ids: tuple[int, ...]
    results: dict[int, dict]
    status_codes: np.ndarray


def _verification_batch(results: dict[int, dict]) -> VerificationBatchResult:
    ids = tuple(sorted(results))
    codes = np.asarray([STATUS_CODE[results[i]["status"]] for i in ids], dtype=np.int8)
    return VerificationBatchResult(ids, results, codes)


def verify_outcome_batch(reports: Mapping[int, dict], *,
                         visuals: Mapping[int, dict] | None = None,
                         contract: dict | None = None) -> VerificationBatchResult:
    """Evaluate task outcomes independently; missing evidence stays unknown."""
    contract = contract if contract is not None else json.loads(DEFAULT_CONTRACT.read_text())
    results = {}
    for env_id, report in reports.items():
        try:
            results[env_id] = verify_report(report, (visuals or {}).get(env_id), contract)
        except (ValueError, KeyError, TypeError) as exc:
            results[env_id] = {"status": "error", "reason": str(exc)}
    return _verification_batch(results)


def outcome_report_from_reset(scene: dict, evidence: Mapping[str, dict]) -> dict:
    """Adapt instance-keyed end-state telemetry to the outcome verifier schema.

    For each object, evidence may contain ``inside_bin``,
    ``projected_bounds_containment`` (pass/fail/unknown), ``released``,
    ``dwell_2s_stable``, ``supported_by_bin_or_object``,
    ``final_quaternion_wxyz``, and ``functional_up_axis_local``. Missing decisive
    measurements remain unknown in the verifier; they are never synthesized.
    """
    entries = scene["objects"]
    ids = [row["instance_id"] for row in entries]
    if len(set(ids)) != len(ids):
        raise ValueError("reset scene has repeated object instance IDs")
    rows, final, quaternions = [], {}, {}
    for entry in entries:
        identity = entry["instance_id"]
        measured = evidence.get(identity, {})
        rows.append({"asset": entry["asset_id"], "instance_id": identity,
                     "functional_up_axis_local": measured.get("functional_up_axis_local"),
                     "gripper_clear_after_release": measured.get("released")})
        final[identity] = {key: measured.get(key) for key in
                           ("inside_bin", "projected_bounds_containment",
                            "dwell_2s_stable", "supported_by_bin_or_object",
                            "containment_rule", "containment_flags")}
        if measured.get("final_quaternion_wxyz") is not None:
            quaternions[identity] = measured["final_quaternion_wxyz"]
    return {"requested_assets": [row["asset_id"] for row in entries],
            "requested_instances": ids,
            "objects": rows, "final_checks": final,
            "final_object_quaternions_wxyz": quaternions}


def verify_episode(scene: dict, evidence: Mapping[str, dict], *,
                   contract: dict | None = None) -> dict:
    """Single-scene task outcome from measured, instance-keyed end-state data."""
    contract = contract if contract is not None else json.loads(DEFAULT_CONTRACT.read_text())
    report = outcome_report_from_reset(scene, evidence)
    return verify_report(report, contract=contract)


def verify_episode_batch(scenes: Mapping[int, dict],
                         evidence: Mapping[int, Mapping[str, dict]], *,
                         contract: dict | None = None) -> VerificationBatchResult:
    """Verify end states for multiple resets without legacy IK-report glue."""
    contract = contract if contract is not None else json.loads(DEFAULT_CONTRACT.read_text())
    results = {}
    for env_id, scene in scenes.items():
        try:
            results[env_id] = verify_episode(scene, evidence.get(env_id, {}),
                                             contract=contract)
        except (ValueError, KeyError, TypeError) as exc:
            results[env_id] = {"status": "error", "reason": str(exc)}
    return _verification_batch(results)
