"""Tests for task outcomes, separate from scripted-grasp diagnostics."""

import sys
import unittest
from math import cos, radians, sin
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from verifier.outcome import functional_up_cosine, verify_report
from reset_manager.geometry import projected_bin_containment
from scripts.ik_policy_validation import projected_bounds_containment


def report():
    return {
        "video": "example.mp4",
        "strict_validation_passed": False,
        "requested_assets": ["cup"],
        "review_flags": [{"check": "rim_bracket_at_close", "severity": "failure"}],
        "objects": [{"asset": "cup", "functional_up_axis_local": [0, 0, 1],
                     "gripper_clear_after_release": True}],
        "final_checks": {"cup": {"inside_bin": True, "settled": True, "dwell_2s_stable": True}},
        "initial_object_quaternions_wxyz": {"cup": [1, 0, 0, 0]},
        "final_object_quaternions_wxyz": {"cup": [1, 0, 0, 0]},
    }


class OutcomeVerifierTests(unittest.TestCase):
    def test_valid_outcome_ignores_grasp_style_failure(self):
        result = verify_report(report(), {"cup": {"support": "yes", "evidence": "reviewed frame"}})
        self.assertEqual(result["status"], "pass")
        self.assertFalse(result["old_strict_validation_passed"])

    def test_inverted_object_fails_even_if_old_rule_passed(self):
        value = report()
        value["strict_validation_passed"] = True
        value["final_object_quaternions_wxyz"]["cup"] = [0, 1, 0, 0]
        result = verify_report(value, {"cup": {"support": "yes"}})
        self.assertEqual(result["status"], "fail")
        self.assertLess(functional_up_cosine([0, 1, 0, 0], [0, 0, 1]), -0.99)

    def test_initially_inverted_object_cannot_pass_by_remaining_inverted(self):
        value = report()
        value["initial_object_quaternions_wxyz"]["cup"] = [0, 1, 0, 0]
        value["final_object_quaternions_wxyz"]["cup"] = [0, 1, 0, 0]
        result = verify_report(value, {"cup": {"support": "yes"}})
        self.assertEqual(result["status"], "fail")

    def test_orientation_tolerance_accepts_sideways_but_rejects_over_120_degrees(self):
        value = report()
        for degrees, expected in ((90, "pass"), (119, "pass"), (121, "fail")):
            angle = radians(degrees) / 2
            value["final_object_quaternions_wxyz"]["cup"] = [cos(angle), sin(angle), 0, 0]
            result = verify_report(value, {"cup": {"support": "yes"}})
            self.assertEqual(result["status"], expected, degrees)

    def test_repeated_asset_without_instance_ids_is_unresolved(self):
        value = report()
        value["requested_assets"] = ["cup", "cup"]
        value["objects"] = value["objects"] * 2
        result = verify_report(value)
        self.assertEqual(result["status"], "unknown")

    def test_two_instances_of_one_asset_can_be_verified_separately(self):
        value = report()
        value["requested_assets"] = ["cup", "cup"]
        value["requested_instances"] = ["cup_1", "cup_2"]
        value["objects"] = [dict(value["objects"][0], instance_id=identity)
                            for identity in value["requested_instances"]]
        value["final_checks"] = {identity: value["final_checks"]["cup"]
                                 for identity in value["requested_instances"]}
        value["final_object_quaternions_wxyz"] = {identity: [1, 0, 0, 0]
                                                    for identity in value["requested_instances"]}
        visual = {identity: {"support": "yes"} for identity in value["requested_instances"]}
        result = verify_report(value, visual)
        self.assertEqual(result["status"], "pass")
        self.assertEqual([row["instance_id"] for row in result["objects"]], ["cup_1", "cup_2"])

    def test_conflicting_visual_and_quaternion_orientation_is_unknown(self):
        value = report()
        result = verify_report(value, {"cup": {"functional_orientation": "down",
                                               "support": "yes", "evidence": "reviewed video"}})
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["objects"][0]["checks"]["functional_orientation"]["evidence"],
                         "conflicting_sim_orientation_and_visual_review")

    def test_extra_distractor_telemetry_does_not_fail_requested_inventory(self):
        value = report()
        value["final_checks"]["distractor"] = {"inside_bin": False}
        result = verify_report(value, {"cup": {"support": "yes"}})
        self.assertEqual(result["status"], "pass")

    def test_missing_orientation_is_unknown(self):
        value = report()
        del value["final_object_quaternions_wxyz"]
        result = verify_report(value, {"cup": {"support": "yes"}})
        self.assertEqual(result["status"], "unknown")

    def test_missing_object_is_failure(self):
        value = report()
        value["final_checks"] = {}
        result = verify_report(value)
        self.assertEqual(result["status"], "fail")

    def test_rotated_plate_near_wall_is_not_certified_by_center(self):
        # A thin square plate turns 45 degrees. Its center fits, but the AABB
        # corners extend beyond the nominal bin opening, so mesh containment
        # remains unresolved rather than being falsely accepted or rejected.
        q = [0.9238795325, 0, 0, 0.3826834324]
        bounds = [[-0.1, -0.1, 0], [0.1, 0.1, 0.01]]
        self.assertEqual(projected_bounds_containment([0.1, 0, 0], q, bounds,
                                                       [0, 0], [0.4, 0.4]), "unknown")
        self.assertEqual(projected_bounds_containment([0, 0, 0], [1, 0, 0, 0], bounds,
                                                       [0, 0], [0.4, 0.4]), "pass")
        self.assertEqual(projected_bounds_containment([1, 0, 0], [1, 0, 0, 0], bounds,
                                                       [0, 0], [0.4, 0.4]), "fail")

    def test_bounds_touching_bin_edge_pass_without_clearance(self):
        bounds = [[-0.1, -0.1, 0], [0.1, 0.1, 0.01]]
        self.assertEqual(projected_bounds_containment([0.1, 0, 0], [1, 0, 0, 0], bounds,
                                                       [0, 0], [0.4, 0.4]), "pass")

    def test_small_projected_overhang_requires_center_inside(self):
        low, high = [0, 0], [0.4, 0.4]
        status, overhang = projected_bin_containment(
            [[0.25, 0.1], [0.412, 0.3]], [0.32, 0.2], low, high, .015)
        self.assertEqual(status, "pass")
        self.assertAlmostEqual(overhang, .012)
        self.assertEqual(projected_bin_containment(
            [[0.25, 0.1], [0.416, 0.3]], [0.32, 0.2], low, high, .015)[0], "unknown")
        self.assertEqual(projected_bin_containment(
            [[0.25, 0.1], [0.412, 0.3]], [0.405, 0.2], low, high, .015)[0], "unknown")

    def test_new_containment_evidence_overrides_old_radius_proxy(self):
        value = report()
        value["final_checks"]["cup"]["projected_bounds_containment"] = "unknown"
        result = verify_report(value, {"cup": {"support": "yes"}})
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["objects"][0]["checks"]["inside_bin"]["status"], "unknown")

    def test_reviewed_containment_can_correct_legacy_radius_false_negative(self):
        value = report()
        value["final_checks"]["cup"]["inside_bin"] = False
        result = verify_report(value, {"cup": {"support": "yes", "inside_bin": "yes",
                                               "evidence": "reviewed final top and oblique frame"}})
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["objects"][0]["checks"]["inside_bin"]["evidence"],
                         "reviewed final top and oblique frame")


if __name__ == "__main__":
    unittest.main()
