"""tools/smooth_snap.py: the same surface as depth_sweep.py filter --low-pass, with a report."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("tifffile")
pytest.importorskip("scipy")

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, "..", "tools")
sys.path.insert(0, os.path.join(HERE, ".."))
from scroll_label_snap.tifxyz import read_tifxyz, write_tifxyz  # noqa: E402


def run(tool, *args):
    return subprocess.run([sys.executable, os.path.join(TOOLS, tool)] + [str(a) for a in args], check=True,
                          capture_output=True, text=True)


@pytest.fixture
def meshes(tmp_path):
    rng = np.random.default_rng(7)
    r, c = np.mgrid[0:40, 0:50].astype(np.float32)
    P = np.stack([np.full_like(r, 100.0), 40 + 20 * r, 40 + 20 * c], -1)
    valid = np.ones(P.shape[:2], bool)
    valid[:3, :4] = False
    move = -2.5 + rng.normal(0, 2.0, P.shape[:2])
    S = P.copy()
    S[..., 0] += move
    vs = valid.copy()
    vs[20:24, 30:36] = False                     # the snapper left these out
    write_tifxyz(str(tmp_path / "orig.tifxyz"), P, valid, {"scale": [0.05, 0.05]})
    write_tifxyz(str(tmp_path / "snap.tifxyz"), np.where(vs[..., None], S, -1), vs, {"scale": [0.05, 0.05]})
    return tmp_path, P, valid, vs


def test_same_surface_as_filter_low_pass(meshes):
    tmp, P, valid, vs = meshes
    run("smooth_snap.py", tmp / "a.tifxyz", "--original", tmp / "orig.tifxyz", "--snapped", tmp / "snap.tifxyz",
        "--report", tmp / "rep.json")
    run("depth_sweep.py", "filter", tmp / "b.tifxyz", "--original", tmp / "orig.tifxyz", "--snapped", tmp / "snap.tifxyz",
        "--low-pass", 1)
    A, va, meta = read_tifxyz(str(tmp / "a.tifxyz"))
    B, vb, _ = read_tifxyz(str(tmp / "b.tifxyz"))
    assert np.array_equal(va, vb) and np.array_equal(A[va], B[vb])
    assert meta["smooth_sigma_vertices"] == 1.0 and meta["smoothed_from"] == "snap.tifxyz"
    rep = json.load(open(tmp / "rep.json"))
    assert rep["vertices"] == int(va.sum()) and rep["dropped_without_snap"] == 24
    b, c = rep["moves_before"], rep["moves_after"]
    assert c["sd"] < 0.5 * b["sd"] and c["neighbour_r"] > 0.7 > abs(b["neighbour_r"])
    assert abs(c["mean"]) == pytest.approx(abs(b["mean"]), abs=0.1)      # smoothing keeps the net shift


def test_minus_mean_sigma_and_refusals(meshes):
    tmp, P, valid, vs = meshes
    run("smooth_snap.py", tmp / "m.tifxyz", "--original", tmp / "orig.tifxyz", "--snapped", tmp / "snap.tifxyz",
        "--minus-mean", "--sigma", 2, "--report", tmp / "m.json")
    rep = json.load(open(tmp / "m.json"))
    assert rep["moves_after"]["mean"] == pytest.approx(0.0, abs=1e-6) and rep["sigma_vertices"] == 2
    # sigma 0: the snap's own moves along the normal
    run("smooth_snap.py", tmp / "z.tifxyz", "--original", tmp / "orig.tifxyz", "--snapped", tmp / "snap.tifxyz", "--sigma", 0)
    Z, vz, _ = read_tifxyz(str(tmp / "z.tifxyz"))
    S, vsn, _ = read_tifxyz(str(tmp / "snap.tifxyz"))
    assert np.abs(Z[vz] - S[vz]).max() < 1e-3
    write_tifxyz(str(tmp / "other.tifxyz"), P[:-1], valid[:-1], {"scale": [0.05, 0.05]})
    for bad in (["--snapped", tmp / "other.tifxyz"], ["--snapped", tmp / "snap.tifxyz", "--sigma", -1]):
        with pytest.raises(subprocess.CalledProcessError):
            run("smooth_snap.py", tmp / "x.tifxyz", "--original", tmp / "orig.tifxyz", *bad)
