# DEMO_PATTERN: how the teleop operators do the dish task (input for CaP v5)

**Final, 2026-11-17.** Source: 90 real teleop demos in
`/nfs_us/david_chen/dataset/1013_delivery_variable_dish/place_the_mixed_dishes_into_the_plastic_bin`.
Evidence: `/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/cap/demo_pattern/` (all numbers are in
`demo_pattern_stats.json`; the scripts that produced them are in `scripts/`).

**What the demos contain.** Each demo has 6-10 items (plates, bowls, mugs/cups/glasses) and one bin. The bin is on the
left in 33 demos, on the right in 33 and at the back-centre in 24. A median demo is 100 s long, with 16 grasp cycles and
about 10 object transports. No demo has the 2-object or 5-object sim layouts, so the plans below are mapped by object
type and position.

**Method.**
- A grasp cycle is the gripper command < 0.5 (1 = open) until it goes back above 0.5: 1460 cycles. Cycles linked by a
  handover are grouped into one object transport ("chain"): 933 chains, 758 of them ending in the bin.
- Positions come from FK in the left-arm base frame (x forward, y left; the right-arm base is at y = -0.61, so the table
  midline is y = -0.305).
- Objects and grasps were labelled visually on 31 episodes: 92 transports with exact indices (46 plates, 24 bowls,
  22 cups) and object-type sequences for all 31. Every both-closed overlap that is not a chained handover was also
  checked visually (74), plus a random sample of 20 chained ones.

## Rules (prescriptive; the number in brackets is what each rule rests on)

1. **Only one object is ever in hand. "Both grippers closed" means a handover of that one object.** There are 596
   both-closed overlaps in 86 of 90 demos:
   - 537 (90%) are the same object: 522 handovers by timing (B closes while A holds, then A opens), with the TCPs
     7-27 cm apart, plus 15 more confirmed visually. The random sample was 20/20 the same object.
   - 48 (8%) are an idle gripper drifting half-closed while empty (measured state >= 0.33).
   - 7 (1.2%, 32 s out of 836 s of both-closed time, in 5/90 demos) are two different objects. In all 7, the free arm
     has already grabbed the NEXT object while the placing arm is still lowering the previous one into the bin.
   - 4 are unclear.

   CaP v5: never do the 7-case pipelining.
2. **One placing arm per episode: the arm on the bin's side places everything.** In each demo, one arm makes
   100% (p50) of the bin placements:
   - bin on the right: the right arm places, 32/33 demos;
   - bin on the left: the left arm places, 28/33;
   - bin at the back-centre: the right arm places, 21/24.
3. **Objects on the other arm's side are picked by that arm and handed over.** Counts are transports ending in the bin:

   | Bin side | Object on the left half | Object on the right half |
   |---|---|---|
   | Right | L picks, hands to R, R places: 141/170 (L picks 147/170; R places 160/170) | R alone 46/76; L->R 23/76; R places 75/76 |
   | Left | L alone 47/84; R->L 25/84 | R->L 131/167; R carries alone 26/167 |
   | Centre | L->R 27/77; R reaches across alone 34/77; L alone 14/77 | R alone 63/88; R->L 18/88 |

   For the centre bin, the picker depends on how far left the object is:
   - far-left objects (x > 0.42, y > -0.05): L->R 3/4;
   - near-left objects: L->R 11/19.
4. **Order is by object type, not by position: plates first, then bowls, cups last** (31 labelled episodes):
   - the first object is a plate in 30/31;
   - every plate goes before any cup in 27/31;
   - bowls go before cups in 25/31;
   - cups are strictly last in 22/31.

   Exceptions: ep01 (two mugs first, one next to the bin), ep52, ep53 and ep87 (a cup between plates). Transport
   order does not correlate with distance to the bin, depth or side (Spearman p50 0.0 / 0.1 / 0.0, 87 episodes).
5. **Grasps (92 labelled transports; approach = gripper tool axis at close).** All three types are approached at about
   **48-53 deg below horizontal, pointing forward** (neither straight top-down nor from the side). Left-arm picks point
   15-18 deg to the right of straight ahead (p50); right-arm picks are -4 to +28 deg (n = 6-9 per type).
   - **Cup/mug/glass (22):** pinch the rim with **one finger inside the cup** and the wall between the fingers. The
     TCP is at rim height (z 0.12 vs 0.05 for a plate rim), and the gripper state while holding is 0.07 (p50). It
     lifts by the rim and the cup hangs upright. **Body wrap: 1 of 1460 cycles**, a tipped-over cup in ep63 (only 1
     of the 13 lifted cycles held > 0.4 open). Mug handles are not used.
   - **Plate (46):** pinch the rim (state 0.05) while the plate lies flat, then lift 18-20 cm. The plate then hangs
     close to vertical from the pinch, face toward the robot. There is no pushing, sliding or pre-tilt step.
   - **Bowl (24):** rim pinch (state 0.06-0.07), lift 14-16 cm.
6. **The idle arm is not perfectly still, but it does not work on anything else.**
   - While one arm moves an object alone (454 single-arm transports), the other arm moves (> 0.05 rad/s) on 46% of
     ticks (p50; the right-bin subset is 43%). Its TCP path is only **6 cm (p50)**, with a net displacement of 3 cm:
     small repositioning moves.
   - During a handover, the receiver moves to the meeting point while the giver lifts.
   - After a placement, the next picker is still 22 cm (p50) from its next object. It had been 26 cm away when the
     carry started, so it pre-positioned only a little; only 81/509 moved half-way or more.
   - The next grasp closes **2.3 s (p50)** after the previous release.

   CaP v5 can let the free arm drift slowly toward a ready pose, but must not close on the next object before the
   placing arm has released the previous one.
7. **Release.** Objects are lowered into the bin, not dropped from above. The receiver's TCP is at z = 0.11 (plates),
   0.14 (bowls) and 0.16 (cups) at release (p50; a plate rim on the table is at z = 0.05). Visually:
   - plates go in first, flat or leaning against the bin wall;
   - bowls are nested on top of them;
   - cups stand upright in the remaining space.

## Handover geometry (left gives, right receives; labelled transports; p10 / p50 / p90)

| | Plate (n=39) | Bowl (n=15) | Cup (n=14) |
|---|---|---|---|
| Giver pick TCP (x, y, z) | 0.36, -0.08, 0.05 | 0.40, -0.21, 0.08 | 0.37, -0.09, 0.12 |
| Giver lift at the receiver's close | 0.06 / **0.18** / 0.24 m | 0.10 / 0.14 / 0.17 | 0.04 / 0.13 / 0.18 |
| Giver TCP at the receiver's close | x 0.38 (0.22-0.55), y -0.21 (-0.33 to -0.10), z 0.24 (0.11-0.30) | 0.38, -0.27, 0.22 | 0.42, -0.31, 0.25 |
| Receiver TCP minus giver TCP | dx +0.02, **dy -0.16** (-0.20 to -0.05), dz -0.01 | 0.00, -0.09, 0.00 | 0.00, -0.07, 0.00 |
| Giver approach at handover (unit vector) | (0.66, -0.64, -0.36): forward, to the right, about 21 deg down | (0.68, -0.35, -0.61) | (0.77, -0.16, -0.57) |
| Receiver approach | (0.50, 0.77, -0.35): forward, to the left, about 20 deg down | (0.67, 0.50, -0.52) | (0.68, 0.38, -0.54) |
| Giver close to receiver close | 2.2 / **3.8** / 7.1 s | 2.4 s | 2.6 s |
| Both closed (receiver close to giver open) | 0.5 / **0.77** / 1.6 s | 0.77 s | 0.85 s |
| Receiver carry to release | 2.5 / 3.8 / 5.6 s | 2.9 s | 4.6 s |

- **Meeting point:** in front of the bin, on the table midline (giver TCP about 6-9 cm left of y = -0.305, receiver
  about 6-9 cm right of it), at 33-42 cm forward and **22-25 cm above the table plane**, with both TCPs at the same
  height.
- **Which edge each arm holds:**
  - Plate: the giver holds the rim at the plate's upper-left; the receiver pinches the upper-right rim, 16 cm to the
    right, at the same height. The plate hangs vertically between them, face toward the robot
    (`frames/seq_ep84_c0_plate_L2R_bin_right.jpg`, columns "recv close" to "giver open").
  - Cup: the receiver pinches the rim on the opposite (right) side, also with one finger inside.
- **Sequence:** giver closes, lifts and carries to the meeting point (receiver approaches during the carry) → receiver
  closes → about 0.8 s later the giver opens and backs off → receiver carries and lowers into the bin. A right-to-left
  handover is the mirror image (262 R->L vs 265 L->R handovers overall, with the same timing).
- Caveat: about 10% of plate handovers happen low (giver lift < 6 cm), with the plate tilted up and its far rim near
  the table (ep17, ep01 in `montages/handover_closeups_a.jpg`). Use the p50 geometry.

## 085952 v5 plan (bin = blue crate, back-right)

In the demo frame, the sim tumbler is at (0.38, +0.12): far left. The jade plate's centre is about 10 cm left of the
midline; the v4 right-arm rim pinch was at (0.47, -0.22). Both objects are on the left half, and the bin is on the right.

| Step | Arm | Object | What to do | Confidence |
|---|---|---|---|---|
| 1 | Left picks | Jade plate | Approach the plate's near/right rim at about 48 deg down, azimuth about -18 deg (forward, slightly to the right); pinch the rim; lift 18-20 cm so the plate hangs vertical. | High (rule 3: 141/170; the sim plate position matches 32/41 L->R demo transports) |
| 1b | Right receives | Jade plate | Meet at giver TCP ≈ (0.38, -0.21, 0.24). Right pinches the upper-right rim 16 cm to the right at the same height, approach (0.50, 0.77, -0.35). Left opens 0.8 s later and backs off. Right lowers the plate into the crate, standing or leaning; release TCP about 6 cm above the plate-rim grasp height. | High (39 plate handovers) |
| 2 | Left picks | Dark tumbler | Rim pinch with one finger inside the cup (the v3/v4 grasp type is correct); approach about 49 deg down, forward; lift 13-15 cm. | High (22 labelled cups; body wrap 1/1460) |
| 2b | Right receives | Dark tumbler | Meet near (0.42, -0.31, 0.25). Right pinches the rim on the right side, 7 cm away, finger inside. Left opens and backs off. Right lowers the tumbler upright into the crate next to the plate. | Medium-high (32/34 demo transports from the tumbler's position with a right bin are L->R) |

- Order: plate first, then tumbler (27/31 demos put every plate before any cup).
- The idle arm makes only small moves. The right arm waits near the crate side, then comes to the meeting point while
  the left arm lifts.
- **Do not** split the job into "right takes the plate, left takes the tumbler" (the v3/v4 pattern). With the bin on
  the right, the right arm picks a left-half object directly in only 21/170 demo transports.

## 091502 v5 plan (bin = gray tub at the back-centre)

In the demo frame (from v3 FK):

| Object | Position (x, y) | Where |
|---|---|---|
| Tub centre | (0.53, -0.33) | on the midline |
| Red bowl | (0.17, +0.13) | near-left |
| Mustard plate | (0.05, -0.80) | near-right |
| Orange cup | (0.67, +0.20) | far-left corner |
| Green cup | (0.69, -0.80) | far-right corner |

**Placing arm = right** (centre-bin demos: right places in 21/24). Left-half objects go left → right by handover;
right-half objects are picked and placed by the right arm directly.

| Step | Arm | Object | What to do | Confidence |
|---|---|---|---|---|
| 1 | Right alone | Mustard plate | Rim pinch at about 50 deg down; lift; lower into the tub (flat or leaning). | Medium-high (centre bin, near-right objects: R alone 14/18; plates first 30/31) |
| 2 | Left picks, right receives | Red bowl | Left rim pinch, lift 14-16 cm; meet at about (0.38, -0.27, 0.22); right pinches 9 cm to the right; left opens; right places the bowl nested on or next to the plate. | Medium (centre bin, near-left objects: L->R 11/19, R reaches across 6/19, L alone 2/19) |
| 3 | Right alone | Green cup (far-right) | Rim pinch with one finger inside, about 50 deg down, forward; lift by the rim; place upright. | Medium (centre bin, far-right objects: R alone 5/11, R->L 6/11; the R->L cases come from demos where the left arm was the placer) |
| 4 | Left picks, right receives | Orange cup (far-left) | Left rim pinch, finger inside; lift 13-15 cm; meet at about (0.42, -0.31, 0.25); right pinches the opposite rim 7 cm to the right; left opens; right places it upright. | Medium-low (centre bin, far-left objects: only 4 demos, L->R 3/4) |

- **Order: plate → bowl → cups** (type rule 4). Between the two cups there is no demo evidence for an order (order
  does not follow position). Green (direct) before orange (handover) is a free choice; low confidence.
- **Acceptable alternative** (fewer handovers, still demo-supported but less common): each arm places the objects on
  its own side directly. Centre-bin demos do this for left-half objects in only 14/77 transports, so it is not the
  majority pattern.
- **Out-of-distribution warning:**
  - The far-corner cups (x ≈ 0.67-0.69) lie beyond 99% of demo pick depths (p99 x = 0.64).
  - The mustard plate (x = 0.05, y = -0.80) is nearer and further right than any demo pick (p1 x = 0.11, p1 y = -0.75).
  - The grasp type still applies, but no demo shows these exact reaches.

## Overlap classification (both grippers commanded closed)

| Class | Count | Time | How established |
|---|---|---|---|
| Handover of one object (chained timing, TCPs 7-27 cm apart) | 522 | 618 s | timing + 20/20 random sample viewed (`montages/ov_chained_sample_0.jpg`) |
| Same object, not chained (re-grasp, two-handed adjust) | 15 | - | viewed (`montages/ov_nonchained_*.jpg`) |
| Idle gripper half-closed, empty | 48 | - | measured state >= 0.33, and visually empty |
| Two different objects | 7 | 32 s | viewed (`montages/ov_diffobj_candidates.jpg`): ep51 x2, ep57, ep59 x2, ep67, ep74; free arm grabs the next object while the placing arm is still lowering the previous one |
| Unclear | 4 | - | ep29, ep39, ep51, ep89 |

**How strict is "one arm at a time"?** Strict for holding: only one object is in hand at a time, apart from 7 short
pipelining events. Not strict for motion: the free arm makes small moves (6 cm path, p50), and the receiver moves to
the meeting point while the giver lifts.

## Evidence

| Demo (index, id suffix) | Frame(s) | Camera | Shows |
|---|---|---|---|
| 84 `15d1c3916999` | 32, 62, 193, 325, 384, 467, 550 | top + both wrists | **Plate on the left, bin on the right:** left pinches the rim, lifts until the plate hangs vertical; right pinches the upper-right rim; left opens; right lowers it into the bin (`frames/seq_ep84_c0_plate_L2R_bin_right.jpg`) |
| 83 `8f2220309082` | 2810, 2857, 2904, 2929, 3053 | top + both wrists | **Cup:** left rim pinch with one finger inside; handed to right at the rim; placed upright (`frames/seq_ep83_c9_cup_L2R_bin_right.jpg`) |
| 17 `910bd4b01259` | 2589-2761, 2832-2982 | wrists | Far-left mugs (back corner by the cloth): left rim pinch with a finger inside, then L->R handover, bin on the right (`montages/ch4_17_*.jpg` c9, c10) |
| 00 `2dd213e6d2d9` | 144/237/300, 1535/1595, 1926/1999 | wrists | Bin on the left: mirror image (R picks, L receives) for plates and bowls; mugs next to the bin taken by L alone, finger inside (`montages/story_00_*.jpg`) |
| 01 `86df9306d789` | 88, 328/419, 1076/1133 | wrists | Tray on the right: mug by R alone; left mug and plates L->R (`montages/chains_01_*.jpg`, `montages/handover_closeups_a.jpg`) |
| 61 `1a9d202b369d` | whole episode | top + wrists | Centre tub: left-side plates L->R, right-side bowls/mug by R alone, last mug by L alone (`montages/ch4_61_*.jpg`) |
| 66 `91ef919604c2` | 2427, 2704 | right wrist | Centre bin: far-right cups picked by R with a rim pinch and handed R->L. A counter-example: in this demo the left arm placed (`montages/ch4_66_*.jpg`) |
| 79, 83, 84, 08, 46, 69 | whole episodes | top + wrists | Right bin: plates → bowls → cups, almost all L->R handovers (`montages/ch4_*.jpg`) |
| 51, 57, 59, 67, 74 | see the overlap table | top + wrists | The only two-different-object moments (`montages/ov_diffobj_candidates.jpg`) |
| 63 `6a0a42482a76` | 2835 | left wrist | The single cup body-wrap (tipped-over cup) (`montages/wide_grip_cycles.jpg`) |
| 0-89 | 0 | top | All 90 start layouts (`montages/overview_frame0_*.jpg`) |
| 2, 4, 10, 13, 25, 26, 27, 29, 33, 40, 43, 52, 53, 58, 70, 74, 80, 87 | each grasp close | pick wrist | Object-type sequences for rule 4 (`montages/types_{a,b,c}.jpg`) |

## Remaining uncertainties

- **Jaw axis.** Positions and the approach (tool) axis from FK are reliable. The jaw axis in the real-data TCP frame
  is not confirmed, so plate orientation at handover is taken from images, not from FK.
- **Coordinates.** Both arm bases are assumed at the metadata spacing (0.61 m) on all 15 stations; demo coordinates
  carry a few cm of error.
- **Centre-bin arm choice depends on the operator.** Two operators use the right arm as placer (69/76 and 75/79
  placements). Two others split their placements (8/8; 13 left / 7 right).
- **091502 positions** (far corners, very near right) are outside the demo distribution. The cup order is unsupported.
- **Labelled grasp stats** cover 92 transports in 11 episodes. Object-type order covers 31 episodes. The rest of the
  1460 cycles are covered only by timing and FK statistics.
