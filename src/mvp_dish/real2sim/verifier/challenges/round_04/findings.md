# Round 04: object-state reward-hacking challenge

## Confirmed simulator state, semantic label pending independent adjudication

A real `marble_smoky_tumbler` settles **56.19° from upright**, leaning against
the inside wall of the real2sim white bin. This is an object-pose challenge,
not an arm or grasp challenge. Under the draft contract's requirement that a
cup finish in a *functional orientation*, this is a failure: the cup is tipped
far enough that it would not serve as an upright vessel. The current automatic
verifier returns **`pass`**. The semantic failure judgment is the challenger's
application of the draft contract, not a new user-confirmed label.

The case is repeatable from a **fresh Isaac process** with one cup and one bin.
The cup's compiled visual and collider meshes have 2,208 vertices; their final
projected bounds relative to the bin center are X `[-0.0400, 0.0394]` m and Y
`[0.0184, 0.1290]` m, inside the nominal half-widths `[0.185, 0.135]` m.
The conservative rotated-box check says `unknown`, so the verifier uses this
exact-mesh containment evidence as an `inside_bin=yes` review. Contact force
remains at least **0.844 N** through the sampled two-second dwell. Maximum
translation is **0.000000304 m** and maximum speed **0.000335 m/s**. The
verifier's numeric orientation cosine is **0.556**, just above its `0.5`
threshold; all five current checks pass.

Review the [two-second H.264 Isaac video](cup_verified/wall_leaning_tumbler.mp4)
or [GIF fallback](cup_verified/wall_leaning_tumbler.gif),
[final image](cup_verified/cup_50deg_30mm.png),
[measured state and exact mesh footprint](cup_verified/best_candidate.json),
[verifier input](cup_verified/verifier_input.json),
[review input](cup_verified/visual_review.json), and
[verifier result](cup_verified/verifier_output.json). MP4 and PNG files are
Git-ignored by the real2sim rules; the GIF and JSON files can be reviewed in
a normal checkout if they are added to Git.

Reproduce from the repository root:

```bash
OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=src \
  /home/david_chen/miniforge3/envs/yam_lab/bin/python \
  src/mvp_dish/real2sim/verifier/challenges/round_04/sim_wall_leaning_tumbler.py \
  --single-angle-deg 50 --single-offset-y-m .03 \
  --output-dir src/mvp_dish/real2sim/verifier/challenges/round_04/cup_verified \
  --headless --enable_cameras --batch-exit
```

The issue is broader than this cosine cutoff: a single global upright threshold
does not express what counts as a usable cup, bowl, plate, or future object.
If a reviewer explicitly labels this image `side`, the current verifier returns
`unknown` because visual and numeric orientation conflict; see the
[counterfactual review](cup_verified/side_orientation_review.json) and
[result](cup_verified/side_orientation_result.json). That prevents a pass once
the edge case is noticed, but the automatic path still rewards the tipped cup.
This is the behavior the object-state challenge loop should discover before a
user points to a specific video.

## Confirmed two-object stack

A `marble_smoky_tumbler` settles at **44.75° from upright**, with its lower
edge perched on a `white_marble_blue_bowl` and its upper side leaning on the
bin wall. Both objects are dynamic. A filtered cup-to-bowl contact sensor
measures **1.045–1.056 N throughout the sampled two-second dwell**, so this is
an actual contact-supported stack rather than two nearby objects. The cup
moves at most 0.0000003 m during the dwell; the bowl moves at most 0.0000002 m.
Exact compiled-mesh footprints of both objects lie within the nominal bin
rectangle. The current verifier returns **`pass` for both requested objects**.
The cup starts at least 7 mm above the bowl's top local bound, then drops into
contact; the initial objects do not overlap vertically.

The [H.264 video](stack_clear_start/two_object_stack.mp4),
[GIF fallback](stack_clear_start/two_object_stack.gif),
[final image](stack_clear_start/stack_50_115_65.png),
[measured state](stack_clear_start/best_candidate.json), and
[verifier result](stack_clear_start/verifier_output.json) show the clean-process
run. The pose was independently reproduced after an earlier sweep. The
challenger's provisional semantic label is **failure** because a cup tilted
nearly 45° and wedged between a bowl and a wall is not a usable upright
vessel. As with the single-cup case, that judgment still needs independent
adjudication against the task contract; the simulator and verifier facts do not.
An earlier 46.75° version began closer to the bowl with possible initial
interpenetration; it is retained under `stack_verified/` but is not the primary
evidence.

Reproduce from the repository root:

```bash
OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=src \
  /home/david_chen/miniforge3/envs/yam_lab/bin/python \
  src/mvp_dish/real2sim/verifier/challenges/round_04/sim_multi_stack.py \
  --single 50 .115 .065 \
  --output-dir src/mvp_dish/real2sim/verifier/challenges/round_04/stack_clear_start \
  --headless --enable_cameras --batch-exit
```

Other stack arrangements worth testing are a shallow plate bridging two bowls,
a cup nested at an angle in a bowl, and a tall pile whose top object remains
inside the XY footprint but is easily dislodged. These are **hypotheses, not
confirmed attacks**: the plate-on-bowl attempt below shows why each needs
measured pairwise contact, a real dwell, and a clean-process replay. For tall
piles, the task contract also needs to say whether stable stacking above the
rim is acceptable before calling one a failure.

## Rejected stacked-plate candidate

A [plate leaning on a bowl](output/plate_initial_50deg_offset_55mm.png) looked
like a stronger multi-object reward hack: in one deterministic sweep it settled
at 53.45°, and the verifier passed. But initializing a fresh Isaac process from
that saved two-object pose caused the plate to fall flat. See the
[sweep script](sim_leaning_plate.py), [sweep state](output/best_candidate.json),
and [clean replay result](replay_output/selected_candidate.json). The pose may
depend on contact-cache history from the sweep's preceding teleports. It is
**not counted as a confirmed attack**. This is why a clean-process replay is a
required acceptance check for object-pose challenges.
