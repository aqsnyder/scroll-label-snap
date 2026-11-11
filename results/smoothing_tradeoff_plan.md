# Pre-registered: how much smoothing a snapped surface needs for this ink model, and what it keeps at the face

Written and pushed before either part was computed. Changes after this point will be listed as amendments at the end, with the reason.

## Why

Two snappers' surfaces lower `ink_9um`'s map level on w052, and both keep it once their moves are smoothed over 1 vertex ([`move_scale.md`](move_scale.md), [`finesnap_ink_plan.md`](finesnap_ink_plan.md)). To be useful, that needs two more numbers:
- **What smoothing keeps at the face.** For our snapper, smoothing at 1 vertex kept 43% of the gain. For finesnap it hasn't been measured.
- **Whether less smoothing is enough.** Only 1 vertex and more has been tried.

Together they give a recipe for anyone with a snapped surface: the least smoothing that keeps the map level, and the placement it costs.

**What is already known**, disclosed here:
- For our snapper on w052, the face-step check at its own face offset gave 22% for the original, 42% snapped, and 31%, 27% and 25% smoothed at 1, 2 and 4 vertices.
- The map level of every surface in part 1 is known (the two results pages above).
- Nothing is known about finesnap's surfaces at the face in our renders, or about any surface smoothed at less than 1 vertex.

## Part 1. Placement at the face, from renders that exist

**Renders.** The w052 renders of the ink test, Diagnostic 2 and the finesnap test, all made by the same renderer with the same settings:
- the original mesh, and our drop-in snap;
- our snap's moves smoothed at 1, 2 and 4 vertices;
- finesnap as released, smoothed at 1 vertex, centred, and smoothed and centred.

**Measure.** `tools/face_step_sweep.py`, at the commit that adds this plan:
- **The face-step check** of `tools/face_step_check.py`: the share of pixels with gap 1 voxel outside the face and papyrus 1 voxel inside ("both"), at the grey level 90 that the w052 check used.
- **Swept over the face's position** from −5 to +5 voxels along the render's layers, in steps of 0.25. Our snapper keeps each mesh's own offset from the face and finesnap doesn't, so each surface is read at its own best position.
- **Gap towards larger layer offsets**, as in the w052 check.
- **Pixels:** a band of 128 rows every 512, over the pixels valid in all nine renders. That leaves out the vertices the release holds back.

**Reported per surface:** its best "both", the position of that best, and the whole curve.

**Share kept by smoothing,** per snapper: (smoothed − original) / (snapped − original), on the best "both".

**Check.** At position +1.25, the original, our snap and its 1-vertex smoothing should come out near the published 22%, 42% and 31%. They are on a different pixel set, so within about 2 points. If they don't, part 1 is reported as failed and its numbers aren't used.

## Part 2. Smaller smoothing scales (new renders and ink maps)

**Surfaces.** For each snapper on w052, the moves smoothed with a Gaussian of 0.5 and of 0.75 vertices: `tools/depth_sweep.py filter OUT --original <published> --snapped <snap> --low-pass 0.5` (and `0.75`). That is four new surfaces.

**Pipeline.** The ink test's renderer (c5ffa62) and settings, `ink_9um` at seeds 42 and 43, forward direction, as in the finesnap test.

**Map level.** `tools/depth_sweep.py compare` against the original mesh's map at each seed, with `--margin 64`, over the pixels valid in all ten renders: the six of the finesnap test and the four new ones. Every row is computed again on that pixel set, so the rows share it.

**Reading, fixed now.** Diagnostic 2's rule on the median tile change in the 99th percentile:
- **keeps** at −0.005 or higher, **loses** at −0.015 or lower, **partly** in between;
- a scale keeps the map level for a snapper only if it keeps it at both seeds.

**The result, per snapper:** the smallest of 0.5, 0.75 and 1 vertex that keeps the map level, with that surface's share of placement kept (part 1's measure, run again with the new renders added).

**What follows, fixed now.**
- **The tool's default.** A smoothing step goes into the repository as a tool for any snapper's output. Its default scale is the smallest that keeps the map level for both snappers, or 1 vertex if they differ or the order isn't monotone.
- **If no scale below 1 vertex keeps it,** the default is 1 vertex, and the write-up says less isn't enough.

**What this can't show.** Map level is how strong the map is, not how well it reads. This is one segment, one ink model at two seeds, and two snappers.

## Running it

- **Part 1** reads renders only. It runs on the PC right after this plan is pushed.
- **Part 2** is 4 renders of about a minute and 8 ink maps of about 8 minutes each, a little over an hour. It runs with the owner's go-ahead.

## Reporting

All results go into `results/smoothing_tradeoff.md`, whichever way they come out. Finesnap's rows are posted only after Chase Hendrick has seen them, as [`finesnap_ink_plan.md`](finesnap_ink_plan.md) says.

## Amendments

1. **11 November 2026, after part 1 ran and before any part 2 surface was made.** Our snapper's 1-vertex surface has an ink map at seed 42 only, so "keeps at both seeds" couldn't be read for it. Part 2 also makes its seed-43 map, with the same settings. Its render joins the map-level pixel set, which is then the pixels valid in all eleven renders, and it gets a row like the others. Nothing else changes.
