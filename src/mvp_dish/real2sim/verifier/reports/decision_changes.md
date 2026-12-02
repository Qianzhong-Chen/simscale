# Changed interaction decisions

Compared the old `strict_validation_passed` label with the first-pass outcome verifier for all 55 saved A/B/hybrid videos. **30 labels changed; 1 old failure label became unknown.** The new passes are provisional because older reports lack orientation and contact telemetry for many clips.

The table lists repository-relative video paths. The `.mp4` files are locally present but ignored by Git, so the links will not resolve in a clone without the media.

## Changed labels

| Video path | Old → new | Deciding evidence |
|---|---|---|
| [`src/mvp_dish/real2sim/ab_test/hybrid_batch_02/output/interactions/fail/pair_jasper_tan_cup_jasper_fruit_plate_seed_0.mp4`](../../ab_test/hybrid_batch_02/output/interactions/fail/pair_jasper_tan_cup_jasper_fruit_plate_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/hybrid_batch_02/output/interactions/fail/pair_stone_orange_bowl_stone_green_cup_seed_0.mp4`](../../ab_test/hybrid_batch_02/output/interactions/fail/pair_stone_orange_bowl_stone_green_cup_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/hybrid_batch_02/output/interactions/fail/single_blue_green_floral_bowl_seed_0.mp4`](../../ab_test/hybrid_batch_02/output/interactions/fail/single_blue_green_floral_bowl_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/hybrid_batch_02/output/interactions/fail/single_olive_copper_cup_seed_0.mp4`](../../ab_test/hybrid_batch_02/output/interactions/fail/single_olive_copper_cup_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/hybrid_batch_02/output/interactions/fail/single_olive_pale_rim_plate_seed_0.mp4`](../../ab_test/hybrid_batch_02/output/interactions/fail/single_olive_pale_rim_plate_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/hybrid_batch_02/output/interactions/fail/single_red_cream_plate_seed_0.mp4`](../../ab_test/hybrid_batch_02/output/interactions/fail/single_red_cream_plate_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/hybrid_batch_02/output/interactions/fail/single_stone_white_square_dish_seed_0.mp4`](../../ab_test/hybrid_batch_02/output/interactions/fail/single_stone_white_square_dish_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/team_a/output/interactions/fail/single_leaf_blue_floral_plate_seed_0.mp4`](../../ab_test/team_a/output/interactions/fail/single_leaf_blue_floral_plate_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/team_a/output/interactions/fail/single_leaf_blue_split_plate_seed_0.mp4`](../../ab_test/team_a/output/interactions/fail/single_leaf_blue_split_plate_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/team_a/output/interactions/fail/single_leaf_brown_rim_dish_seed_0.mp4`](../../ab_test/team_a/output/interactions/fail/single_leaf_brown_rim_dish_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/team_a/output/interactions/fail/single_marble_blue_plate_seed_0.mp4`](../../ab_test/team_a/output/interactions/fail/single_marble_blue_plate_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/team_a/output/interactions/fail/single_marble_smoky_tumbler_seed_0.mp4`](../../ab_test/team_a/output/interactions/fail/single_marble_smoky_tumbler_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/team_a/output/interactions/fail/single_speckled_black_radial_plate_seed_0.mp4`](../../ab_test/team_a/output/interactions/fail/single_speckled_black_radial_plate_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/team_a/output/interactions/fail/single_speckled_blue_split_plate_seed_0.mp4`](../../ab_test/team_a/output/interactions/fail/single_speckled_blue_split_plate_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/team_a/output/interactions/fail/single_speckled_teal_plate_seed_0.mp4`](../../ab_test/team_a/output/interactions/fail/single_speckled_teal_plate_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/team_a/output/interactions/fail/single_white_marble_black_bowl_seed_0.mp4`](../../ab_test/team_a/output/interactions/fail/single_white_marble_black_bowl_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/team_a/output/interactions/fail/single_white_marble_yellow_saucer_seed_0.mp4`](../../ab_test/team_a/output/interactions/fail/single_white_marble_yellow_saucer_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/team_a/output/interactions/fail/single_wood_small_floral_bowl_seed_0.mp4`](../../ab_test/team_a/output/interactions/fail/single_wood_small_floral_bowl_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/team_a/output/interactions/success/single_marble_white_deep_dish_seed_0.mp4`](../../ab_test/team_a/output/interactions/success/single_marble_white_deep_dish_seed_0.mp4) | pass → fail | marble_white_deep_dish: functional_orientation fail |
| [`src/mvp_dish/real2sim/ab_test/team_a/output/interactions/success/single_speckled_yellow_plate_seed_0.mp4`](../../ab_test/team_a/output/interactions/success/single_speckled_yellow_plate_seed_0.mp4) | pass → fail | speckled_yellow_plate: functional_orientation fail |
| [`src/mvp_dish/real2sim/ab_test/team_a/output/interactions/success/single_wood_pale_split_plate_seed_0.mp4`](../../ab_test/team_a/output/interactions/success/single_wood_pale_split_plate_seed_0.mp4) | pass → fail | wood_pale_split_plate: functional_orientation fail |
| [`src/mvp_dish/real2sim/ab_test/team_b/output/interactions/fail/single_leaf_blue_floral_plate_seed_0.mp4`](../../ab_test/team_b/output/interactions/fail/single_leaf_blue_floral_plate_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/team_b/output/interactions/fail/single_leaf_brown_rim_dish_seed_0.mp4`](../../ab_test/team_b/output/interactions/fail/single_leaf_brown_rim_dish_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/team_b/output/interactions/fail/single_marble_blue_plate_seed_0.mp4`](../../ab_test/team_b/output/interactions/fail/single_marble_blue_plate_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/team_b/output/interactions/fail/single_marble_white_deep_dish_seed_0.mp4`](../../ab_test/team_b/output/interactions/fail/single_marble_white_deep_dish_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/team_b/output/interactions/fail/single_speckled_black_radial_plate_seed_0.mp4`](../../ab_test/team_b/output/interactions/fail/single_speckled_black_radial_plate_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/team_b/output/interactions/fail/single_speckled_teal_plate_seed_0.mp4`](../../ab_test/team_b/output/interactions/fail/single_speckled_teal_plate_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/team_b/output/interactions/fail/single_white_marble_black_bowl_seed_0.mp4`](../../ab_test/team_b/output/interactions/fail/single_white_marble_black_bowl_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/team_b/output/interactions/fail/single_white_marble_blue_bowl_seed_0.mp4`](../../ab_test/team_b/output/interactions/fail/single_white_marble_blue_bowl_seed_0.mp4) | fail → pass | Outcome checks pass; old grasp-style checks failed |
| [`src/mvp_dish/real2sim/ab_test/team_b/output/interactions/success/single_marble_smoky_tumbler_seed_0.mp4`](../../ab_test/team_b/output/interactions/success/single_marble_smoky_tumbler_seed_0.mp4) | pass → fail | marble_smoky_tumbler: functional_orientation fail |

## Withdrawn old failure labels: now unknown

These videos require orientation or support evidence before a task-success decision.

| Video path | Missing evidence |
|---|---|
| [`src/mvp_dish/real2sim/ab_test/team_b/output/interactions/fail/single_speckled_blue_split_plate_seed_0.mp4`](../../ab_test/team_b/output/interactions/fail/single_speckled_blue_split_plate_seed_0.mp4) | functional_orientation, supported |

Full per-object results and the unchanged decisions are in [interaction_retest.md](interaction_retest.md).
