"""Reset generation must be reproducible and reject invalid initial geometry."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reset_manager import generate_reset, resample_reset, verify_reset_scene  # noqa: E402


def test_seeded_reset_is_reproducible_and_separated():
    first = generate_reset(number_of_objects=5, seed=42, varying_object_number=False)
    assert first == generate_reset(number_of_objects=5, seed=42, varying_object_number=False)
    assert first != generate_reset(number_of_objects=5, seed=43, varying_object_number=False)
    assert len(first["objects"]) == 5
    assert len({row["asset_class"] for row in first["objects"]}) == 5
    assert first["reset_validation"]["status"] == "pass"
    assert min(row["aabb_gap_m"] for row in first["reset_validation"]["pair_gaps"]) >= .015


def test_requested_type_fills_available_slots_before_other_types():
    scene = generate_reset(number_of_objects=5, object_type="bowl", seed=42,
                           varying_object_number=False)
    assert all(row["asset_class"] == "bowls" for row in scene["objects"])
    assert len({row["asset_id"] for row in scene["objects"]}) == 5
    nearly_exhausted = generate_reset(number_of_objects=4, object_type="tumbler", seed=42,
                                      varying_object_number=False)
    assert sum(row["asset_class"] == "tumblers" for row in nearly_exhausted["objects"]) == 3


def test_physical_invalidity_is_reported_separately_from_outcome():
    scene = generate_reset(number_of_objects=2, seed=42, varying_object_number=False)
    bad = copy.deepcopy(scene)
    bad["objects"][1]["position_m"] = bad["objects"][0]["position_m"][:]
    result = verify_reset_scene(bad)
    assert result["status"] == "fail"
    assert any("object_0 and object_1" in reason for reason in result["reasons"])
    below_table = copy.deepcopy(scene)
    below_table["objects"][0]["position_m"][2] -= .02
    assert verify_reset_scene(below_table)["status"] == "fail"


def test_pose_retry_preserves_selected_assets_and_bin():
    first = generate_reset(number_of_objects=5, seed=42, varying_object_number=False)
    retry = resample_reset(first)
    assert retry["asset_selection"] == first["asset_selection"]
    assert retry["layout_attempt"] > first["layout_attempt"]
    assert retry["bin"]["position_m"] != first["bin"]["position_m"]
    assert retry["reset_validation"]["status"] == "pass"
    assert first["bin"]["asset_id"] == retry["bin"]["asset_id"]
    assert retry["background"] == first["background"]


def test_runtime_physics_tuning_is_resolved_and_locked_on_retry():
    from reset_manager.physics import ObjectPhysicsTuning, physics_for_asset

    scene = generate_reset(number_of_objects=3, seed=42,
                           object_mass_scale=.65,
                           object_static_friction_scale=1.6,
                           object_dynamic_friction_scale=1.45)
    tuning = ObjectPhysicsTuning(.65, 1.6, 1.45)
    for entry in scene["objects"]:
        assert entry["physics"] == physics_for_asset(entry["asset_id"], tuning)
    retry = resample_reset(scene)
    assert [row["physics"] for row in retry["objects"]] == [
        row["physics"] for row in scene["objects"]]
    assert retry["object_physics_tuning"] == scene["object_physics_tuning"]
    bad = copy.deepcopy(scene)
    bad["objects"][0]["physics"]["mass_kg"] = -1
    assert verify_reset_scene(bad)["status"] == "fail"
    with pytest.raises(ValueError, match="mass scale"):
        generate_reset(object_mass_scale=1.2)


def test_background_randomization_can_be_disabled_or_pinned():
    random_scene = generate_reset(seed=42)
    assert random_scene["background"] is not None
    assert random_scene["asset_selection"]["background_episode_id"] == random_scene["background"]["episode_id"]
    plain = generate_reset(seed=42, randomize_background=False)
    assert plain["background"] is None
    episode = random_scene["background"]["episode_id"]
    pinned = generate_reset(seed=99, randomize_background=False,
                            background_episode=episode)
    assert pinned["background"]["episode_id"] == episode
    altered = copy.deepcopy(random_scene)
    altered["background"] = None
    assert verify_reset_scene(altered)["status"] == "fail"


def test_bin_reaches_both_sides_of_workspace_without_crossing_edges():
    scenes = [generate_reset(number_of_objects=5, seed=20262000 + index,
                             varying_object_number=False)
              for index in range(40)]
    xs = [scene["bin"]["position_m"][0] for scene in scenes]
    ys = [scene["bin"]["position_m"][1] for scene in scenes]
    assert min(xs) < .55 and max(xs) > .65
    assert min(ys) < -.28 and max(ys) > .28
    assert all(scene["reset_validation"]["status"] == "pass" for scene in scenes)


def test_default_samples_one_to_three_and_fixed_mode_keeps_count():
    scenes = [generate_reset(seed=seed) for seed in range(42, 58)]
    counts = {len(scene["objects"]) for scene in scenes}
    assert counts == {1, 2, 3}
    assert all(scene["max_number_of_objects"] == 3 and
               scene["requested_number_of_objects"] == len(scene["objects"]) and
               scene["varying_object_number"] for scene in scenes)
    fixed = generate_reset(seed=42, number_of_objects=3, varying_object_number=False)
    assert len(fixed["objects"]) == 3


def test_invalid_type_and_count_are_rejected():
    with pytest.raises(ValueError, match="positive"):
        generate_reset(number_of_objects=0)
    with pytest.raises(ValueError, match="unknown object type"):
        generate_reset(object_type="fork")
