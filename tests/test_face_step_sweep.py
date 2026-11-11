"""tools/face_step_sweep.py on synthetic renders, and its agreement with tools/face_step_check.py."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

zarr = pytest.importorskip("zarr")

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, "..", "tools")
OFFSETS = [float(k) for k in range(-9, 12)]


def render(path, face, noise, seed, hole=None, H=96, W=120):
    """Papyrus (150) below the face, gap (40) above it, with the face `face` voxels up the layers and
    a per-pixel wobble of sd `noise`."""
    rng = np.random.default_rng(seed)
    f = face + noise * rng.normal(size=(H, W))
    off = np.asarray(OFFSETS)[:, None, None]
    vol = np.where(off < f[None], 150, 40).astype(np.uint8)
    if hole:
        vol[:, hole[0]:hole[1], hole[2]:hole[3]] = 0
    z = zarr.open_array(str(path), mode="w", shape=vol.shape, chunks=(21, 64, 64), dtype="u1")
    z[:] = vol
    z.attrs.update(layer_offsets=OFFSETS, normals="flipped")
    return str(path)


def run(tool, *args):
    return subprocess.run([sys.executable, os.path.join(TOOLS, tool)] + [str(a) for a in args], check=True,
                          capture_output=True, text=True)


def test_sweep_finds_each_surface_at_its_own_face(tmp_path):
    a = render(tmp_path / "inside.zarr", 1.25, 0.0, 0)                       # a mesh 1.25 voxels inside the face
    b = render(tmp_path / "on.zarr", 0.0, 0.0, 1, hole=(10, 20, 30, 50))    # a mesh on the face, with a hole
    c = render(tmp_path / "rough.zarr", 0.0, 2.0, 2)                         # on the face on average, but rough
    run("face_step_sweep.py", tmp_path / "s.json", "--render", f"inside={a}", "--render", f"on={b}", "--render", f"rough={c}",
        "--rows", 96, "--every", 96, "--cache", tmp_path / "cache")
    r = json.load(open(tmp_path / "s.json"))
    R = r["renders"]
    assert R["inside"]["pixels"] == 96 * 120 - 10 * 20 == R["on"]["pixels"]
    assert R["inside"]["best_both"] == 1.0 and 0.25 < R["inside"]["best_c"] < 2.25 and R["inside"]["both_at_0"] == 0.0
    assert R["on"]["best_both"] == 1.0 and -1.0 < R["on"]["best_c"] < 1.0
    assert 0.2 < R["rough"]["best_both"] < 0.6 and abs(R["rough"]["best_c"]) <= 0.75
    # a second run reads the cache and gives the same answer
    run("face_step_sweep.py", tmp_path / "s2.json", "--render", f"inside={a}", "--render", f"on={b}", "--render", f"rough={c}",
        "--rows", 96, "--every", 96, "--cache", tmp_path / "cache")
    assert json.load(open(tmp_path / "s2.json"))["renders"] == R


def test_sweep_matches_face_step_check_at_its_face(tmp_path):
    a = render(tmp_path / "a.zarr", 1.25, 1.0, 3)
    b = render(tmp_path / "b.zarr", 0.6, 1.5, 4)
    run("face_step_check.py", tmp_path / "check.json", "--render", f"a={a}", "--render", f"b={b}", "--face", 1.25,
        "--normal-sign", -1)
    chk = json.load(open(tmp_path / "check.json"))
    run("face_step_sweep.py", tmp_path / "s.json", "--render", f"a={a}", "--render", f"b={b}", "--rows", 96, "--every", 96,
        "--threshold", chk["threshold"])
    r = json.load(open(tmp_path / "s.json"))
    for k in ("a", "b"):
        at = [p for p in r["renders"][k]["curve"] if p["c"] == 1.25][0]
        for key in ("gap_outside", "papyrus_inside", "both"):
            assert at[key] == pytest.approx(chk["renders"][k][key], abs=1e-12)


def test_sweep_refuses_layers_it_does_not_have(tmp_path):
    a = render(tmp_path / "a.zarr", 0.0, 0.0, 0)
    with pytest.raises(subprocess.CalledProcessError):
        run("face_step_sweep.py", tmp_path / "s.json", "--render", f"a={a}", "--hi", 11)
