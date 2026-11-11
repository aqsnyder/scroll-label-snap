"""Where does each surface put the recto face, and how well? The face-step check of
tools/face_step_check.py, swept over the face's position, so that surfaces with different
conventions (a mesh a few voxels inside the face, a mesh on it) are each judged at their own best.

  python tools/face_step_sweep.py OUT_JSON --render NAME=ZARR [--render NAME=ZARR ...]
         [--lo -5] [--hi 5] [--inc 0.25] [--step 1] [--threshold 90] [--gap-sign 1]
         [--rows 128] [--every 512] [--cache DIR]

For a face position c (voxels along the render's layers, 0 = the surface itself) and every sampled
pixel valid in all renders: the scan at c + step (towards the gap) and at c - step (towards the
papyrus), by linear interpolation between layers. "Both" is the share of pixels with gap outside
(below the threshold) and papyrus inside (at or above it). Per render: the curve over c, its best
c and value, and the value at c = 0.

  --gap-sign S   +1 if the gap lies towards larger layer offsets, -1 if towards smaller ones
  --threshold T  the gap / papyrus grey level, the same for every render
  --rows/--every sample a band of ROWS rows every EVERY rows (all rows if ROWS >= EVERY)
  --cache DIR    keep finished renders there, so a stopped run can be continued

Needs only numpy and zarr.
"""
import argparse
import json
import os
import sys

import numpy as np


def interp(blk, offsets, t):
    """The layers of blk (layer, ...) read at offset t, by linear interpolation."""
    o = np.asarray(offsets, np.float64)
    if not (o[0] <= t <= o[-1]):
        raise ValueError(f"offset {t} is outside the layers read ({o[0]} .. {o[-1]})")
    i = min(int(np.searchsorted(o, t, side="right") - 1), len(o) - 2)
    w = (t - o[i]) / (o[i + 1] - o[i])
    if w == 0:
        return blk[i].astype(np.float32)
    return (1.0 - w) * blk[i] + w * blk[i + 1]


def sweep_values(blk, offsets, valid, centres, step, gap_sign, thr):
    """Counts per face position: (pixels, gap outside, papyrus inside, both)."""
    out = np.zeros((len(centres), 4), np.int64)
    v = blk[:, valid].astype(np.float32)
    for n, c in enumerate(centres):
        o = interp(v, offsets, c + gap_sign * step)
        i = interp(v, offsets, c - gap_sign * step)
        g, p = o < thr, i >= thr
        out[n] = (o.size, int(g.sum()), int(p.sum()), int((g & p).sum()))
    return out


def summarise(centres, counts):
    n = np.maximum(counts[:, 0], 1)
    both = counts[:, 3] / n
    k = int(np.argmax(both))
    tied = [c for c, b in zip(centres, both) if b >= both[k] - 1e-12]      # a flat top: its middle
    zero = int(np.argmin(np.abs(np.asarray(centres))))
    return dict(pixels=int(counts[0, 0]), best_c=float(np.mean(tied)), best_both=float(both[k]),
                both_at_0=float(both[zero]) if abs(centres[zero]) < 1e-9 else None,
                curve=[dict(c=float(c), gap_outside=float(a[1] / m), papyrus_inside=float(a[2] / m), both=float(a[3] / m))
                       for c, a, m in zip(centres, counts, n)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_json")
    ap.add_argument("--render", action="append", required=True, metavar="NAME=ZARR")
    ap.add_argument("--lo", type=float, default=-5.0)
    ap.add_argument("--hi", type=float, default=5.0)
    ap.add_argument("--inc", type=float, default=0.25)
    ap.add_argument("--step", type=float, default=1.0)
    ap.add_argument("--threshold", type=float, default=90.0)
    ap.add_argument("--gap-sign", type=int, default=1, choices=(-1, 1))
    ap.add_argument("--rows", type=int, default=128)
    ap.add_argument("--every", type=int, default=512)
    ap.add_argument("--cache")
    a = ap.parse_args()
    import zarr
    renders = dict(r.split("=", 1) for r in a.render)
    Z = {k: zarr.open_array(v, mode="r") for k, v in renders.items()}
    shapes = {z.shape for z in Z.values()}
    if len(shapes) != 1:
        sys.exit(f"the renders differ in shape: {shapes}")
    L, H, W = shapes.pop()
    centres = [round(a.lo + k * a.inc, 6) for k in range(int(round((a.hi - a.lo) / a.inc)) + 1)]
    need_lo, need_hi = a.lo - a.step, a.hi + a.step
    sl = {}
    for k, z in Z.items():
        off = np.asarray(dict(z.attrs)["layer_offsets"], np.float64)
        i0 = int(np.searchsorted(off, need_lo, side="right") - 1)
        i1 = int(np.searchsorted(off, need_hi, side="left"))
        if i0 < 0 or i1 >= len(off):
            sys.exit(f"{k}: the sweep needs layers from {need_lo} to {need_hi}, the render has {off[0]} to {off[-1]}")
        sl[k] = (i0, i1 + 1, off[i0:i1 + 1])
    bands = [(r0, min(H, r0 + a.rows)) for r0 in range(0, H, a.every)] if a.rows < a.every else [(0, H)]
    if a.cache:
        os.makedirs(a.cache, exist_ok=True)

    def cached(name):
        return os.path.join(a.cache, name) if a.cache else None

    # pass 1: the pixels valid in every render, per band
    valid = {}
    for r0, r1 in bands:
        p = cached(f"valid_{r0}.npy")
        if p and os.path.exists(p):
            valid[r0] = np.load(p)
            continue
        v = np.ones((r1 - r0, W), bool)
        for k, z in Z.items():
            i0, i1, _ = sl[k]
            v &= (np.asarray(z[i0:i1, r0:r1]) > 0).any(0)
        valid[r0] = v
        if p:
            np.save(p, v)
        print(f"valid rows {r0}-{r1}: {int(v.sum()):,}", flush=True)
    # pass 2: each render's counts
    res = dict(step=a.step, threshold=a.threshold, gap_sign=a.gap_sign, shape=[L, H, W], rows=a.rows, every=a.every,
               centres=centres, renders={})
    for k, z in Z.items():
        p = cached(f"counts_{k}.npy")
        if p and os.path.exists(p):
            counts = np.load(p)
        else:
            i0, i1, off = sl[k]
            counts = np.zeros((len(centres), 4), np.int64)
            for r0, r1 in bands:
                if valid[r0].any():
                    counts += sweep_values(np.asarray(z[i0:i1, r0:r1]), off, valid[r0], centres, a.step, a.gap_sign, a.threshold)
            if p:
                np.save(p, counts)
        s = summarise(centres, counts)
        s["path"] = renders[k]
        res["renders"][k] = s
        print(f"{k}: best both {s['best_both']:.1%} at c = {s['best_c']:+.2f}; at 0: "
              + ("-" if s["both_at_0"] is None else f"{s['both_at_0']:.1%}") + f" ({s['pixels']:,} pixels)", flush=True)
    with open(a.out_json, "w") as f:
        json.dump(res, f, indent=1)
    print("->", a.out_json)


if __name__ == "__main__":
    main()
