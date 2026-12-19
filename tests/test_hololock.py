"""Unit and integration tests for HoloLock C++20 core, tifxyz I/O, and adaptive slab clamping."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from hololock import hololock_core
from hololock.stage4_render import render_sheets
from hololock.tifxyz_io import read_tifxyz, validate_tifxyz, write_tifxyz


def test_holonomy_lock_cuts_exact_y_junction_bridge() -> None:
    eu = np.array([0, 1, 2, 0, 0], dtype=np.int32)
    ev = np.array([1, 2, 3, 3, 2], dtype=np.int32)
    ek = np.array([0, 1, 0, 1, 0], dtype=np.int32)
    ew = np.array([0.9, 0.9, 0.9, 0.9, 0.2], dtype=np.float32)
    hres = np.array([0.05, 0.05, 0.05, 0.05, 0.9], dtype=np.float32)
    res = hololock_core.holonomy_lock(4, eu, ev, ek, ew, hres, 20, 4.0)
    assert res["alive"].tolist() == [1, 1, 1, 1, 0]
    assert res["final_tri_bad"] == 0 and res["final_quad_bad"] == 0
    alive = res["alive"].astype(bool)
    w = hololock_core.solve_l1_winding(4, eu[alive], ev[alive], ek[alive], ew[alive], 30)
    assert int(w[1] - w[0]) == 0
    assert int(w[2] - w[0]) == 1
    assert int(w[3] - w[0]) == 1


def test_min_st_cut_severs_weak_neck() -> None:
    # Two parallel 3-node layers joined by a single weak Y-junction neck (1-4)
    eu = np.array([0, 1, 3, 4, 1], dtype=np.int32)
    ev = np.array([1, 2, 4, 5, 4], dtype=np.int32)
    cap = np.array([5.0, 5.0, 5.0, 5.0, 0.2], dtype=np.float32)
    side = hololock_core.min_st_cut(
        6, eu, ev, cap, np.array([0], dtype=np.int32), np.array([5], dtype=np.int32)
    )
    assert side[0] == side[1] == side[2] == 1
    assert side[3] == side[4] == side[5] == 0


def test_tifxyz_roundtrip_and_audit() -> None:
    u, v = np.meshgrid(np.arange(10, dtype=np.float32), np.arange(8, dtype=np.float32))
    xyz = np.stack([100.0 + u * 3.0, 200.0 + v * 3.0, np.full_like(u, 500.0)], axis=-1)
    valid = np.ones((8, 10), dtype=bool)
    valid[0, 0] = False
    with tempfile.TemporaryDirectory() as td:
        p = write_tifxyz(Path(td) / "sheet_0", xyz, valid, step_vx=3.0)
        xyz2, val2, meta = read_tifxyz(p)
        assert meta["format"] == "tifxyz"
        assert np.allclose(meta["scale"], [1.0 / 3.0, 1.0 / 3.0])
        assert not val2[0, 0] and int(val2.sum()) == 79
        assert np.allclose(xyz2[val2], xyz[val2])
        audit = validate_tifxyz(p)
        assert audit["ok"] is True
        assert abs(audit["edge_stretch_med"]) < 1e-4
        assert audit["edge_within_10pct"] == 1.0


def test_adaptive_voronoi_slab_zero_bleed() -> None:
    ct = np.full((32, 32, 32), 100, dtype=np.uint8)
    u, v = np.meshgrid(np.arange(6, dtype=np.float32) * 3.0 + 4.0, np.arange(6, dtype=np.float32) * 3.0 + 4.0)
    # Two tightly parallel sheets separated by only 6.0 voxels (less than 2 * half_slab=5.0!)
    g0 = {
        "xyz": np.stack([u, v, np.full_like(u, 10.0)], axis=-1),
        "nrm": np.broadcast_to(np.array([0.0, 0.0, 1.0], np.float32), (6, 6, 3)).copy(),
        "valid": np.ones((6, 6), dtype=bool),
    }
    g1 = {
        "xyz": np.stack([u, v, np.full_like(u, 16.0)], axis=-1),
        "nrm": np.broadcast_to(np.array([0.0, 0.0, 1.0], np.float32), (6, 6, 3)).copy(),
        "valid": np.ones((6, 6), dtype=bool),
    }
    render_sheets(ct, [g0, g1], adaptive_clamp=False, half_slab_vx=5.0)
    assert g0["bleed_frac"] > 0.15
    render_sheets(ct, [g0, g1], adaptive_clamp=True, half_slab_vx=5.0)
    assert g0["bleed_frac"] == 0.0 and g1["bleed_frac"] == 0.0


if __name__ == "__main__":
    test_holonomy_lock_cuts_exact_y_junction_bridge()
    test_min_st_cut_severs_weak_neck()
    test_tifxyz_roundtrip_and_audit()
    test_adaptive_voronoi_slab_zero_bleed()
    print("ALL TESTS PASSED!")
