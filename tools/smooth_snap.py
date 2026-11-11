"""Smooth a snapped surface's moves, for any snapper whose output sits on the original's vertex grid.

  python tools/smooth_snap.py OUT_TIFXYZ --original TIFXYZ --snapped TIFXYZ
                              [--sigma 1.0] [--minus-mean] [--report JSON]

The snap's moves are taken along the original's vertex normals, smoothed over the vertex grid with
a Gaussian of SIGMA vertices (normalised over the vertices that have a move), and applied to the
original again. The result is a drop-in mesh on the original's grid: the snap's large-scale
correction without its vertex-to-vertex bumps.

Why: on the w052 segment, the ink model ink_9um gave a weaker map on two snappers' outputs, and
kept the original mesh's map level once their moves were smoothed over 1 vertex. That smoothing
kept 37-45% of what the snaps gained at the face (results/move_scale.md, results/smooth_snap.md,
results/smoothing_tradeoff_plan.md). Keeping the map level is not the same as reading as well: a
blind review of smoothed surfaces hasn't been done, so this isn't offered for ink work yet.

  --sigma S      the Gaussian's sigma in vertices (default 1; a tifxyz vertex is usually 20 voxels)
  --minus-mean   also take out the smoothed moves' mean, which leaves the surface at the original's
                 average depth (for an ink model trained at that depth; on w052 it made no difference)
  --report JSON  write the moves' statistics before and after

Vertices with no position in the snapped mesh get none in the output. Only the part of each move
along the original's normal is kept.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from depth_sweep import lag1, low_pass, move_field  # noqa: E402
from scroll_label_snap.tifxyz import read_tifxyz, write_tifxyz  # noqa: E402

DEFAULT_SIGMA = 1.0     # vertices; see results/smoothing_tradeoff_plan.md for how this default is set


def stats(e, valid):
    a = np.abs(e[valid])
    return dict(mean=float(e[valid].mean()), sd=float(e[valid].std()), mean_abs=float(a.mean()),
                p90_abs=float(np.percentile(a, 90)), neighbour_r=lag1(e, valid))


def smooth_snap(P, v_orig, S, v_snap, sigma=DEFAULT_SIGMA, minus_mean=False):
    """The smoothed surface, its validity, and the moves before and after (voxels along the normal)."""
    d, N, valid = move_field(P, v_orig, S, v_snap)
    if not valid.any():
        raise ValueError("no vertex has a position in both meshes")
    e = low_pass(d, valid, sigma) if sigma > 0 else d.copy()
    if minus_mean:
        e = np.where(valid, e - e[valid].mean(), 0.0)
    out = np.where(valid[..., None], P.astype(np.float64) + e[..., None] * N, -1.0).astype(np.float32)
    return out, valid, d, e


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_tifxyz")
    ap.add_argument("--original", required=True)
    ap.add_argument("--snapped", required=True)
    ap.add_argument("--sigma", type=float, default=DEFAULT_SIGMA)
    ap.add_argument("--minus-mean", action="store_true")
    ap.add_argument("--report")
    a = ap.parse_args()
    if a.sigma < 0:
        sys.exit("--sigma must be 0 or more")
    P, vo, meta = read_tifxyz(a.original)
    S, vs, _ = read_tifxyz(a.snapped)
    if P.shape != S.shape:
        sys.exit(f"the grids differ: {P.shape[:2]} and {S.shape[:2]} (the snapped mesh must be on the original's grid)")
    try:
        out, valid, d, e = smooth_snap(P, vo, S, vs, a.sigma, a.minus_mean)
    except ValueError as err:
        sys.exit(str(err))
    meta = dict(meta, smoothed_from=os.path.basename(os.path.normpath(a.snapped)), smooth_sigma_vertices=a.sigma,
                smooth_minus_mean=bool(a.minus_mean))
    write_tifxyz(a.out_tifxyz, out, valid, meta)
    rep = dict(original=a.original, snapped=a.snapped, out=a.out_tifxyz, sigma_vertices=a.sigma, minus_mean=bool(a.minus_mean),
               vertices=int(valid.sum()), original_vertices=int(vo.sum()), dropped_without_snap=int((vo & ~valid).sum()),
               moves_before=stats(d, valid), moves_after=stats(e, valid))
    if a.report:
        with open(a.report, "w") as f:
            json.dump(rep, f, indent=1)
    b, c = rep["moves_before"], rep["moves_after"]
    print(f"{rep['vertices']:,} vertices ({rep['dropped_without_snap']:,} of the original's have no snapped position).")
    print(f"moves before: sd {b['sd']:.2f} voxels, neighbour r {b['neighbour_r']:.2f}, mean {b['mean']:+.2f}")
    print(f"moves after:  sd {c['sd']:.2f} voxels, neighbour r {c['neighbour_r']:.2f}, mean {c['mean']:+.2f} -> {a.out_tifxyz}")


if __name__ == "__main__":
    main()
