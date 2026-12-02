# Full-station reset check, 2026-10-18

The earlier bin-spread test used an isolated 1.5 × 1.0 m tabletop. Its four
two-object scenes passed Isaac, but that tabletop was wider in X than the YAM
workstation's table. The full-station preflight rejected seed `20262056`:
the selected bin's footprint extended beyond the YAM table collider. A first
full-station render also showed that the tan visible tabletop is narrower in Y
than the collider, allowing a physically supported but visibly overhanging bin.

The reset workspace was corrected to the intersection of the workstation's
table collider (X 0.3025–0.8975 m, Y ±0.65 m) and visible tabletop
(X 0.2975–0.9975 m, Y ±0.552 m), with an additional table-edge margin.
The bin sampler retains 20 mm clearance inside that workspace. These extents
come from the actual USD cube size and transform; the workstation's authored
`extent` values are not usable for this calculation because they are scaled
again by the transform.

Four edgeward two-object layouts and two five-object layouts were regenerated
with the corrected workspace. All six passed the isolated Isaac validator on
the first attempt. The same six then passed the full YAM workstation validator
with both crankshaft-gripper arms at home for 1.5 s: no conservative arm
overlap-query hits, no table-footprint violations, and all objects settled.
Maximum observed XY drift was below 0.1 mm, and final speed was below
0.002 m/s. First frames and per-scene reports are under
`../../output/verifier_reset/station_check_2026_10_18/`; the paired isolated
reports are under `../../output/verifier_reset/station_ready_2026_10_18/`.

The full-station validator is currently a separate runner. The main reset loop
does not yet require its result before returning an accepted scene, and the
policy episode runner does not yet consume the reset scene. Arm-overlap queries
use conservative asset AABBs at the home pose; a reported hit would need an
exact contact check or a pose retry before accepting that reset.
