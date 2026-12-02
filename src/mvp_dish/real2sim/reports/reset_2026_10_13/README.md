# Five-episode real-to-sim reset: review index

This reset uses five previously unused delivery episodes. Each object texture is extracted from the specified top-camera frame in `configs/selection.json`; vessel geometry and physical priors are reconstructed from the visible object and material class. The physical values and metric dimensions are estimates, not measurements. The 20 generated objects are provisional until a human reviews appearance, geometry, and interactions.

## Source and asset review

- [Selection, source frames, crop locations, uncertainty bounds, and physical priors](../../configs/selection.json)
- [Twenty source crops](source_object_crops.jpg)
- Source episode contact sheets: [01](episode_0197f5af-39da-7ece-814a-3a12e5d875e8_contact.jpg), [02](episode_0197f7b4-abd7-7e21-aa80-64cc3e8ddd4e_contact.jpg), [03](episode_0198111d-561e-7e36-bc24-83f9b7af2e78_contact.jpg), [04](episode_0199d3de-16c4-7671-9e54-37dfb4ba5e5e_contact.jpg), [05](episode_0199d4ee-3acb-7f8e-8a29-7bb4d53f5a48_contact.jpg)
- [Object registry](../../assets/objects/real2sim/registry.json), [bin registry](../../assets/objects/real2sim/legacy_bins_registry.json), [static audit](static_asset_audit.json), and [Isaac floor physics smoke](asset_physics_smoke_00.json)
- [Per-asset gallery and accepted-demo coverage](coverage.json)
- Source-matched station previews, added cumulatively: [episode 01 wood](../../output/reset_2026_10_13/background_previews/batch_01/episode_01_background_assets.mp4), [02 taupe wood](../../output/reset_2026_10_13/background_previews/batch_01/episode_02_background_assets.mp4), [03 black marble](../../output/reset_2026_10_13/background_previews/batch_01/episode_03_background_assets.mp4), [04 white](../../output/reset_2026_10_13/background_previews/batch_01/episode_04_background_assets.mp4), [05 jasper](../../output/reset_2026_10_13/background_previews/batch_01/episode_05_background_assets.mp4). These use metadata and real pixels.
- Isaac asset videos: [group 1](../../output/reset_2026_10_13/asset_showcase/isaac_real2sim_assets_1.mp4), [group 2](../../output/reset_2026_10_13/asset_showcase/isaac_real2sim_assets_2.mp4), [group 3](../../output/reset_2026_10_13/asset_showcase/isaac_real2sim_assets_3.mp4), [group 4](../../output/reset_2026_10_13/asset_showcase/isaac_real2sim_assets_4.mp4). Each group shows five different objects.

## Interaction review

Only demonstrations whose JSON reports have `strict_validation_passed: true` and a clean video review belong in the accepted set. The report checks initial non-overlap, contact lift, finger placement, carry, release, final bin containment, and settling. The checks are geometric proxies and must still be visually reviewed. Historical diagnostic runs are kept in `output/reset_2026_10_13/failed_attempts/`; one three-object run there was subsequently identified as a [verifier false negative](../batch_02_2026_10_14/failure_triage.md).

The accepted videos below were rerendered with their source episodes' visual table and wall overlays. The one-object episode has an olive-brown wooden table; the two- and three-object recipes share a source episode labeled white tabletop and white walls. The earlier generic-background renders are preserved under `output/reset_2026_10_13/ik_demos/legacy_generic_background/`. Each current JSON records the selected background episode and USD.

| Level | Accepted video | Verification |
| --- | --- | --- |
| One object | [Yellow flower bowl](../../output/reset_2026_10_13/ik_demos/simple_01_yellow_flower_bowl_seed_20261013.mp4) | [JSON](../../output/reset_2026_10_13/ik_demos/simple_01_yellow_flower_bowl_seed_20261013.json) |
| Two objects, both arms | [Cream deep dish and blue ornate saucer](../../output/reset_2026_10_13/ik_demos/two_02_deep_saucer_seed_20261013.mp4) | [JSON](../../output/reset_2026_10_13/ik_demos/two_02_deep_saucer_seed_20261013.json) |
| Three objects, both arms | [Deep dish, saucer, black bowl](../../output/reset_2026_10_13/ik_demos/medium_03_deep_saucer_bowl_seed_20261013.mp4) | [JSON](../../output/reset_2026_10_13/ik_demos/medium_03_deep_saucer_bowl_seed_20261013.json) |

The three-object result closes the bounded H1 IK diagnostic. Five four-object episode recipes are in `configs/complex_01..05.json`; their first runs exposed grasp and placement failures and are retained as diagnostics. The [failure triage](../batch_02_2026_10_14/failure_triage.md) separates likely asset questions from policy and future-verifier questions. Do not interpret asset gallery coverage as interaction coverage.

The YAM gripper is a black visual reconstruction of the existing xdof-sim robot mesh, with its original sliding-finger joint kinematics. It is not a modeled crank linkage. No object geometry or texture was copied from ABC or other prefabricated assets.
