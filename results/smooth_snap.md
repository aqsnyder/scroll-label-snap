# Smooth-snap test: no detectable difference from the traced mesh on PHerc. 0841's ink labels

This was planned in [`smooth_snap_plan.md`](smooth_snap_plan.md), pushed at 1988a46 before any of its surfaces was made, rendered or run through the ink model. It ran on 4 November 2026 on one Windows PC (CPU), with the tools pinned at 1988a46 and villa's inference at deb1b69. The score files, readings and logs are in [`smooth_snap/`](smooth_snap/).

The smooth snap is the snapper's drop-in output with its moves smoothed over 1 vertex (20 voxels). Nothing was snapped again.

## Summary

- **The decision: no detectable difference at both seeds.** Pooled over the three traced targets, the smooth snap's AUC against the ink labels is +0.008 above the traced mesh's at seed 42, and +0.006 at seed 43. Both widened intervals include 0.
- **A loss larger than 0.05 is excluded.** The largest pooled loss the widened intervals allow is 0.021.
- **What follows, as the plan fixed:** the smooth snap goes on to a blind review of its maps. Until that review has been done, it isn't offered for ink work.
- **It keeps the map level** on all three targets at both seeds. The plain drop-in snap doesn't always.
- **It keeps 35–39% of the drop-in's gain at the face.**
- **On KLAVIS's windings (secondary), nothing is detectable either.** The smoothed winding is −0.018 and −0.011 against the winding as received, with a pooled loss of up to 0.062 not excluded. Five pairs on three targets can't show it is safe there.

## A. The traced targets

Each target has one pixel set for its three maps: supervised, valid in every render and non-zero in every map. Intervals are the paired block bootstrap's 95% interval, then that interval widened 1.8 times, which the readings use.

| Pooled over the three targets | Seed 42 | Seed 43 | Reading | Largest loss not excluded |
|---|---|---|---|---|
| **Smooth − traced (the decision)** | **+0.008** (−0.007 to +0.021; widened −0.020 to +0.032) | **+0.006** (−0.009 to +0.022; widened −0.021 to +0.035) | no detectable difference at both seeds | 0.021 |
| Drop-in − traced | +0.005 (−0.017 to +0.025; widened −0.034 to +0.042) | +0.004 (−0.019 to +0.028; widened −0.037 to +0.047) | no detectable difference at both seeds | 0.037 |
| Smooth − drop-in | +0.003 (−0.014 to +0.019; widened −0.027 to +0.031) | +0.002 (−0.017 to +0.020; widened −0.032 to +0.035) | no detectable difference at both seeds | 0.032 |

Per target, AUC at seed 42 / seed 43:

| Target | Scored pixels | Traced | Drop-in | Smooth | Smooth − traced | Drop-in − traced |
|---|---|---|---|---|---|---|
| `…213127-w00` | 1,600,295 | 0.752 / 0.746 | 0.774 / 0.782 | 0.753 / 0.749 | +0.001 / +0.003 | +0.022 / +0.035 |
| `…144552896` | 983,768 | 0.707 / 0.708 | 0.686 / 0.675 | 0.709 / 0.709 | +0.002 / +0.001 | −0.021 / −0.033 |
| `…174252405` | 1,279,388 | 0.717 / 0.751 | 0.720 / 0.745 | 0.737 / 0.766 | +0.021 / +0.015 | +0.004 / −0.006 |

- **Every target reads "no detectable difference at both seeds"** for both smooth − traced and drop-in − traced.
- **The drop-in snap swings by target:** up on one, down on another, by 0.02–0.035. The smooth snap doesn't swing that way.

## B. KLAVIS's windings (secondary)

Each winding is scored on a traced target's labels, as received, with our drop-in snap, and with that snap's moves smoothed over 1 vertex (about 23.5 voxels).

| Pooled over the five pairs | Seed 42 | Seed 43 | Reading | Largest loss not excluded |
|---|---|---|---|---|
| Drop-in − as received | −0.023 (−0.056 to +0.009; widened −0.082 to +0.035) | −0.026 (−0.059 to +0.010; widened −0.085 to +0.038) | no detectable difference at both seeds | 0.085 |
| Smooth − as received | −0.018 (−0.042 to +0.009; widened −0.062 to +0.030) | −0.011 (−0.039 to +0.017; widened −0.062 to +0.040) | no detectable difference at both seeds | 0.062 |

| Pair (winding on target) | Drop-in − as received, seed 42 / 43 | Smooth − as received, seed 42 / 43 |
|---|---|---|
| w056 on `…213127-w00` | +0.013 / −0.009 | +0.031 / +0.003 |
| w055 on `…144552896` | −0.072 / −0.010 | −0.122 / +0.014 |
| w056 on `…144552896` | −0.095 / −0.060 | −0.029 / −0.023 |
| w058 on `…174252405` | +0.006 / −0.035 | +0.030 / −0.006 |
| w063 on `…174252405` | −0.007 / −0.034 | −0.009 / −0.029 |

- **Every pair reads "no detectable difference at both seeds".** No smoothed winding loses at both seeds.
- **The pooled interval is only indicative.** Pairs on the same target share its labels.
- **One pair moves a lot between seeds:** the smoothed w055 is −0.122 at seed 42 and +0.014 at seed 43.

## Reported alongside

### Map level

This is `tools/depth_sweep.py compare` against the traced map, over pixels valid in all three renders. The measure is the median change in the tiles' 99th percentile, read by Diagnostic 2's rule: keeps at −0.005 or higher, loses at −0.015 or lower, partly in between. It is map level, not legibility.

| Target | Drop-in, seed 42 / 43 | Smooth, seed 42 / 43 | Whole-map mean change: drop-in | Whole-map mean change: smooth |
|---|---|---|---|---|
| `…213127-w00` | −0.012 (partly) / −0.004 (keeps) | +0.004 (keeps) / 0.000 (keeps) | −0.020 / −0.019 | +0.001 / +0.001 |
| `…144552896` | −0.018 (loses) / −0.008 (partly) | 0.000 (keeps) / +0.008 (keeps) | −0.019 / −0.014 | 0.000 / +0.005 |
| `…174252405` | 0.000 (keeps) / −0.008 (partly) | 0.000 (keeps) / +0.004 (keeps) | −0.013 / −0.010 | −0.002 / +0.001 |

- **The smooth snap keeps the map level** on every target at both seeds.
- **The drop-in snap lowers every target's mean** by 0.010–0.020 at both seeds. Its tile measure is mixed, and no category repeats at both seeds on any target.

### Placement at the face

This is `tools/face_step_check.py` at 1 voxel, with each target's face offset and normal sign from its snap. "Both" is the share of pixels with gap outside and papyrus inside.

| Target | Traced | Drop-in | Smooth | Smooth's share of the drop-in's gain |
|---|---|---|---|---|
| `…213127-w00` | 17.2% | 35.0% | 24.2% | 39% |
| `…144552896` | 17.1% | 32.9% | 22.7% | 35% |
| `…174252405` | 16.3% | 32.7% | 22.5% | 38% |

On w052 the same smoothing kept 43% ([`move_scale.md`](move_scale.md)).

### The moves

From `tools/surface_moves.py`, in voxels along the original's vertex normals (outputs in [`smooth_snap/moves/`](smooth_snap/moves/)). These were measured after the run, from the same meshes.

| Surface | Drop-in: sd, neighbour r | Smooth: sd, neighbour r |
|---|---|---|
| The three targets | 2.66–2.68, 0.43–0.44 | 1.43–1.44, 0.87 |
| The four windings | 2.59–2.76, 0.32–0.37 | 1.27–1.45, 0.86–0.89 |

### The fresh maps against the rerun's

The plan compares the fresh traced, as-received and drop-in maps with those the rerun after the 0841 test made with the same transfer and settings.
- **5 of 26 maps are identical.**
- **The other 21 differ by at most 1 grey level in 255.** The cause wasn't looked for.

The fresh maps are the ones used throughout.

## What this doesn't show

- **That the smooth snap reads better, or as well.** "No detectable difference" at this precision allows a small loss or a small gain. The blind review is what would say.
- **Anything about other scrolls or ink models.** This is three segments of one scroll, one model at two seeds.
- **That the readings would survive a different transfer.** They use the corrected depth transfer, as the plan fixed.
- **That windings are safe to snap.** See B.

## Amendments to the plan

None.
