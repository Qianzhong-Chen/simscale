"""Batch reset and outcome adapters keep environment slots independent."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reset_manager import (generate_reset_batch, pack_reset_batch,
                           resample_reset_batch, verify_reset_batch)
from verifier import verify_episode, verify_episode_batch


def test_reset_batch_packs_ragged_objects_and_keeps_background_on_retry():
    batch = generate_reset_batch(3, number_of_objects=[1, 2, 3],
                                 varying_object_number=False,
                                 randomize_background=[True, False, True])
    assert not batch.errors and not batch.unplaced
    assert [batch.scenes[i]["seed"] for i in range(3)] == [42, 43, 44]
    assert batch.scenes[1]["background"] is None
    checked = verify_reset_batch(batch.scenes)
    assert checked.status_codes.tolist() == [1, 1, 1]
    packed = pack_reset_batch(batch.scenes, env_origins_m={1: (2, 0, 0)})
    assert packed.object_positions_w_m.shape == (3, 3, 3)
    assert packed.object_mask.tolist() == [[True, False, False],
                                           [True, True, False],
                                           [True, True, True]]
    assert np.isnan(packed.object_positions_w_m[0, 1]).all()
    assert packed.object_instance_ids[0] == ("object_0", None, None)
    assert np.isclose(packed.bin_positions_w_m[1, 0],
                      batch.scenes[1]["bin"]["position_m"][0] + 2)
    retried = resample_reset_batch(batch, [0])
    assert retried.scenes[0]["asset_selection"] == batch.scenes[0]["asset_selection"]
    assert retried.scenes[0]["background"] == batch.scenes[0]["background"]
    assert retried.scenes[1] == batch.scenes[1]


def test_batch_physics_scales_and_single_verifier_api():
    batch = generate_reset_batch(2, object_mass_scale=[.65, 1.],
                                 object_static_friction_scale=[1.6, 1.],
                                 object_dynamic_friction_scale=[1.45, 1.])
    packed = pack_reset_batch(batch.scenes)
    assert np.isclose(packed.object_mass_kg[0, 0],
                      batch.scenes[0]["objects"][0]["physics"]["mass_kg"])
    assert packed.object_mass_kg[0, 0] < batch.scenes[0]["objects"][0]["physics"]["source_mass_kg"]
    assert packed.object_static_friction[0, 0] > batch.scenes[0]["objects"][0]["physics"]["source_static_friction"]
    assert verify_episode(batch.scenes[0], {})["status"] == "unknown"


def test_outcome_batch_keeps_pass_fail_unknown_separate():
    batch = generate_reset_batch(3, number_of_objects=1,
                                 randomize_background=False)

    def measured(scene, quat):
        identity = scene["objects"][0]["instance_id"]
        return {identity: {"inside_bin": True, "released": True,
                           "dwell_2s_stable": True,
                           "supported_by_bin_or_object": True,
                           "final_quaternion_wxyz": quat,
                           "functional_up_axis_local": [0, 0, 1]}}

    evidence = {0: measured(batch.scenes[0], [1, 0, 0, 0]),
                1: measured(batch.scenes[1], [0, 1, 0, 0])}
    result = verify_episode_batch(batch.scenes, evidence)
    assert result.status_codes.tolist() == [1, 0, -1]
    assert result.results[1]["objects"][0]["checks"]["functional_orientation"]["status"] == "fail"


def test_bad_request_is_isolated_to_its_environment():
    batch = generate_reset_batch(3, number_of_objects=[1, 0, 2])
    assert set(batch.scenes) == {0, 2}
    assert 1 in batch.errors


def test_malformed_episode_slot_does_not_abort_other_verifications():
    batch = generate_reset_batch(2, randomize_background=False)
    malformed = dict(batch.scenes[1])
    malformed.pop("objects")
    result = verify_episode_batch({0: batch.scenes[0], 1: malformed}, {})
    assert result.status_codes.tolist() == [-1, -2]
