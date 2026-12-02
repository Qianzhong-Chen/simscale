import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ik_policy_validation import (bin_clearance, grasp_checks, gripper_separated,
                                  inside_bin, release_geometry, rim_bracket, success_checks)


class PolicyValidationTests(unittest.TestCase):
    def setUp(self):
        self.bin_xy = (.78, .32)
        self.dimensions = (.34, .28, .11)
        self.table_z = .7517

    def test_rejects_object_starting_in_or_touching_bin(self):
        self.assertLess(bin_clearance((.78, .32), .04, self.bin_xy, self.dimensions), 0)
        self.assertLess(bin_clearance((.57, .32), .04, self.bin_xy, self.dimensions), .03)
        self.assertGreater(bin_clearance((.52, .05), .04, self.bin_xy, self.dimensions), .03)

    def test_full_footprint_must_clear_bin_wall(self):
        self.assertTrue(inside_bin((.78, .32, .79), .04, self.bin_xy, self.dimensions, self.table_z))
        self.assertTrue(inside_bin((.78, .32, .89), .04, self.bin_xy, self.dimensions, self.table_z))
        self.assertFalse(inside_bin((.94, .32, .79), .04, self.bin_xy, self.dimensions, self.table_z))

    def test_inner_outer_rim_requires_pads_on_opposite_sides_of_rim(self):
        obj=(.52,.05,.75)
        self.assertTrue(rim_bracket(obj,((.52,.06,.80),(.52,.092,.80)),.04))
        self.assertFalse(rim_bracket(obj,((.52,.008,.80),(.52,.092,.80)),.04))

    def test_success_requires_contact_lift_release_and_settle(self):
        args = dict(initial=(.52, .05, .75), after_descend=(.52, .05, .75),
                    after_close=(.52, .05, .75), after_lift=(.52, .05, .90),
                    final=(.78, .32, .79), finger_joints_lift=(-.038, -.038),
                    final_speed=.01, radius=.04, bin_xy=self.bin_xy,
                    dimensions=self.dimensions, table_z=self.table_z)
        self.assertTrue(success_checks(**args)["success"])
        self.assertFalse(success_checks(**{**args, "after_lift": (.52, .05, .78)})["success"])
        nudged = success_checks(**{**args, "after_descend": (.52, .05, .765)})
        self.assertFalse(nudged["preclose_object_stable"])
        self.assertTrue(nudged["success"])
        self.assertFalse(success_checks(**{**args, "finger_joints_lift": (0., 0.)})["success"])
        self.assertFalse(success_checks(**{**args, "final": (.94, .32, .79)})["success"])
        self.assertFalse(success_checks(**{**args, "final_speed": .3})["success"])
        self.assertFalse(success_checks(**{**args, "held_through_alignment": False})["success"])
        self.assertFalse(success_checks(**{**args, "release_geometry_ready": False})["success"])
        self.assertFalse(success_checks(**{**args, "gripper_clear_after_release": False})["success"])

    def test_release_checks_reject_wall_risk_and_trapped_object(self):
        ready = release_geometry((.78, .32, .88), ((.78, .27, .90), (.78, .39, .90)),
                                 .04, self.bin_xy, self.dimensions, self.table_z)
        self.assertTrue(ready["release_geometry_ready"])
        lowered = release_geometry((.78, .32, .79), ((.78, .27, .82), (.78, .39, .82)),
                                   .04, self.bin_xy, self.dimensions, self.table_z)
        self.assertTrue(lowered["release_geometry_ready"])
        self.assertFalse(lowered["pre_release_above_rim"])
        wall = release_geometry((.94, .32, .88), ((.94, .27, .90), (.94, .39, .90)),
                                .04, self.bin_xy, self.dimensions, self.table_z)
        self.assertFalse(wall["release_geometry_ready"])
        self.assertFalse(gripper_separated((.78, .32, .88),
                                           ((.78, .27, .90), (.78, .39, .90)), .04))
        self.assertTrue(gripper_separated((.78, .32, .79),
                                          ((.78, .32, 1.1), (.82, .32, 1.1)), .04))

    def test_grasp_only_requires_inner_outer_bracket_and_sustained_hold(self):
        args=dict(initial=(.52,.12,.75),after_descend=(.52,.12,.75),
                  after_close=(.52,.12,.75),after_lift=(.52,.12,.91),
                  after_hold=(.52,.12,.90),finger_joints_lift=(-.02,-.02),
                  radius=.038,pad_centers_close=((.53,.12,.82),(.58,.12,.82)))
        self.assertTrue(grasp_checks(**args)["success"])
        self.assertFalse(grasp_checks(**{**args,"after_hold":(.52,.12,.77)})["success"])
        self.assertFalse(grasp_checks(**{**args,"pad_centers_close":((.57,.12,.82),(.58,.12,.82))})["success"])


if __name__ == "__main__":
    unittest.main()
