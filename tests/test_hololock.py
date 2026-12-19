"""Unit and integration tests for HoloLock C++20 core, tifxyz I/O, and adaptive slab clamping."""

from __future__ import annotations

import json
import tempfile
from itertools import product
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import correlate1d

from hololock.pipeline import run_hololock
from hololock.stage1_crest import _gauss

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


def test_empty_and_singleton_graphs():
    for n in [0, 1, 3]:
        assert hololock_core.solve_l1_winding(n, [], [], [], []).tolist() == [0] * n
        result = hololock_core.holonomy_lock(n, [], [], [], [], [])
        assert result["alive"].size == 0 and result["edges_cut"] == 0
        assert hololock_core.min_st_cut(n, [], [], [], [], []).size == n
        assert hololock_core.components(n, [], [], []).tolist() == list(range(n))
    assert hololock_core.holonomy_lock(1, [0], [0], [1], [1], [0])["alive"].tolist() == [0]


def test_zero_curl_and_disconnected_windings():
    u = np.array([0, 1, 2, 0, 0, 4, 5])
    v = np.array([1, 2, 3, 3, 2, 5, 6])
    k = np.array([0, 1, 0, 1, 1, -1, 1])
    weights = np.ones(len(u))
    result = hololock_core.holonomy_lock(8, u, v, k, weights, np.zeros(len(u)))
    assert result["init_tri_total"] == 2 and result["init_quad_total"] == 1
    assert result["edges_cut"] == 0 and result["alive"].all()
    winding = hololock_core.solve_l1_winding(8, u, v, k, weights)
    np.testing.assert_array_equal(winding[v] - winding[u], k)
    assert winding[7] == 0


def test_multiple_curls_and_round_limit():
    u = [0, 1, 2, 0, 4, 5, 4]
    v = [1, 2, 3, 3, 5, 6, 6]
    k = [0, 1, 0, 0, 1, 1, 0]
    weights = [1, .1, 1, 1, 1, 1, .1]
    for limit in (0, 1, 10):
        result = hololock_core.holonomy_lock(7, u, v, k, weights, np.zeros(7), limit)
        assert result["init_tri_bad"] == result["init_quad_bad"] == 1
        assert result["final_tri_bad"] + result["final_quad_bad"] == max(0, 2 - limit)
    assert result["alive"].tolist() == [1, 0, 1, 1, 1, 1, 0]


def test_l1_matches_exhaustive_optimum():
    u, v = np.triu_indices(4, 1)
    candidates = np.array([(0, *tail) for tail in product(range(-3, 4), repeat=3)])
    rng = np.random.default_rng(31)
    for _ in range(25):
        k = rng.integers(-1, 2, size=len(u))
        w = rng.integers(1, 10, size=len(u))
        solution = hololock_core.solve_l1_winding(4, u, v, k, w)
        costs = np.abs(candidates[:, v] - candidates[:, u] - k) @ w
        assert np.abs(solution[v] - solution[u] - k) @ w == costs.min()


def test_invalid_graph_inputs():
    for u, v, w in [([1], [2], [1]), ([0], [1], []), ([1], [0], [np.nan]), ([0], [-1], [1])]:
        with np.testing.assert_raises(ValueError):
            hololock_core.solve_l1_winding(2, u, v, [1], w)
    with np.testing.assert_raises(ValueError):
        hololock_core.min_st_cut(2, [0], [1], [1], [0], [0])


def test_charts_block_indirect_reconnection():
    pos = [[0, 0, 0], [5, 0, 0], [5, 0, 6], [0, 0, 6]]
    sid = hololock_core.partition_charts(
        pos, [[0, 0, 1]] * 4, [0] * 4, [0, 1, 2], [1, 2, 3], [1, .1, 1], 2, .94
    )
    assert sid[0] == sid[1] != sid[2] == sid[3]
    assert min(sid) >= 0


def test_tiny_crop_and_blank_volume():
    for shape in [(1, 2, 3), (12, 12, 12)]:
        ct = np.zeros(shape, np.uint8)
        result = run_hololock("blank", ct, ct, np.zeros((shape[0], 2)), np.zeros(3))
        assert not result.grids and len(result.sheet_id) == 0


def test_gaussian_derivatives_and_plate_normal():
    vol = np.arange(3 * 5 * 9, dtype=np.float32).reshape(3, 5, 9)[:, ::-1]
    for axis in range(3):
        for order in range(3):
            kernel = _gauss(1, order)
            expected = correlate1d(vol, kernel, axis=axis, mode="nearest")
            actual = hololock_core.crest_convolve(vol, kernel, axis)
            np.testing.assert_allclose(actual, expected, atol=2e-5)
    z = np.zeros_like(vol)
    eye = np.ones_like(vol)
    normals, plan = hololock_core.crest_coarse_frames((eye, eye, 4 * eye, z, z, z))
    np.testing.assert_allclose(np.abs(normals[..., 2]), 1, atol=1e-5)
    np.testing.assert_allclose(plan, .75, atol=1e-5)
    plate = hololock_core.crest_sheetness((z, z, -eye, z, z, z), 1.)
    np.testing.assert_allclose(plate, 1 - np.exp(-.5), atol=1e-6)


def test_extreme_compression_barrier_and_interpolation():
    pts = np.array([[10, 10, 10], [10, 10, 11]], np.float32)
    normals = [[0, 0, 1]] * 2
    xyz, violations = hololock_core.optimize_mesh(
        pts, normals, [0, 0], [.5, .5], [], [], [], [0], [1], [0, 1, 2], [0, 0, 0],
        (40, 40, 40), 3, 4.5, 55,
    )
    assert violations == 0 and xyz[1, 2] - xyz[0, 2] >= 4.5
    ramp = np.broadcast_to(np.arange(16, dtype=np.float32)[:, None, None], (16, 16, 16))
    sampled = hololock_core.sample_rays(ramp, pts, normals, [[-.5, 0, .5]])
    np.testing.assert_allclose(sampled, [[9.5, 10, 10.5], [10.5, 11, 11.5]])


def test_voronoi_subvoxel_and_coincident_layers():
    ct = np.zeros((20, 20, 20), np.uint8)
    for gap in (0, .25, 1, 2, 8, 12):
        sheets = [dict(xyz=np.array([[[5, 5, z]]], np.float32),
                       nrm=np.array([[[0, 0, 1]]], np.float32), valid=np.ones((1, 1), bool))
                  for z in (5, 5 + gap)]
        render_sheets(ct, sheets, half_slab_vx=5)
        for grid, key in zip(sheets, ("slab_hi", "slab_lo")):
            assert grid["bleed_frac"] == 0
            np.testing.assert_allclose(grid[key], min(5, gap * .45), atol=1e-6)
    with np.testing.assert_raises(ValueError):
        render_sheets(ct, sheets, voronoi_alpha=.51)


def test_tifxyz_invalid_z_winding_and_corrupt_files():
    xyz = np.ones((2, 3, 3), np.float32)
    xyz[0, :, 2] = [0, -1, np.nan]
    valid = np.ones((2, 3), bool)
    with tempfile.TemporaryDirectory() as td:
        with np.testing.assert_raises(ValueError):
            write_tifxyz(td, xyz, valid, 0)
        w = np.full(valid.shape, -4, np.int16)
        p = write_tifxyz(td, xyz, valid, 2, {"winding": w}, metadata={"winding": -4})
        coords, mask, meta = read_tifxyz(p)
        assert not mask[0].any() and (coords[0] == -1).all()
        assert mask[1].all() and validate_tifxyz(p)["ok"]
        tifffile.imwrite(p / "winding.tif", -w)
        assert not validate_tifxyz(p)["ok"]
        tifffile.imwrite(p / "winding.tif", w)
        meta["scale"] = [0, .5]
        (p / "meta.json").write_text(json.dumps(meta))
        assert not validate_tifxyz(p)["ok"]
        meta["scale"] = [.5, .5]
        (p / "meta.json").write_text(json.dumps(meta))
        tifffile.imwrite(p / "x.tif", np.full(valid.shape, np.nan, np.float32))
        assert not validate_tifxyz(p)["ok"]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("ALL TESTS PASSED!")
