"""Unit and integration tests for `hololock.unwrap` and `hololock unwrap` CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from hololock.tifxyz_io import validate_tifxyz
from hololock.unwrap import (
    _canonical_svd_axes,
    parameterize_sheet_isometric,
    plan_axis_blocks,
    plan_blocks,
    unwrap_volume,
    verify_spiral_dir,
)


def _make_synthetic_cylindrical_scroll(
    shape_zyx: tuple[int, int, int] = (192, 160, 192),
    radii: tuple[float, ...] = (60.0, 78.0, 96.0),
    umb_xy: tuple[float, float] = (96.0, -32.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build an anisotropic synthetic 3-wrap papyrus arc with bright CT shells & m7 ridges."""
    Z, Y, X = shape_zyx
    zz, yy, xx = np.meshgrid(
        np.arange(Z, dtype=np.float32),
        np.arange(Y, dtype=np.float32),
        np.arange(X, dtype=np.float32),
        indexing="ij",
    )
    ux, uy = umb_xy
    r = np.hypot(xx - ux, yy - uy)
    # Slight Z-tilt and subtle fiber modulation along theta/z
    r_eff = r + 0.03 * (zz - Z * 0.5)
    th = np.arctan2(yy - uy, xx - ux)
    prob = np.zeros(shape_zyx, dtype=np.float32)
    ct = np.full(shape_zyx, 28.0, dtype=np.float32)
    fiber = 12.0 * (np.sin(zz * 0.55) + 0.6 * np.sin(th * 90.0))
    for rad in radii:
        d = np.abs(r_eff - rad)
        sheet = np.exp(-0.5 * (d / 1.4) ** 2)
        prob = np.maximum(prob, sheet)
        ct += sheet * (155.0 + fiber)
    m7_u8 = np.clip(prob * 255.0, 0, 255).astype(np.uint8)
    ct_u8 = np.clip(ct, 0, 255).astype(np.uint8)
    umb = np.tile(np.array([[ux, uy]], dtype=np.float64), (Z, 1))
    return ct_u8, m7_u8, umb


def test_plan_axis_and_3d_blocks_partition() -> None:
    slabs = plan_axis_blocks(1536, 384, 96)
    assert slabs[0][0] == 0 and slabs[-1][1] == 1536
    assert len(slabs) == 5
    for (a0, a1), (b0, b1) in zip(slabs[:-1], slabs[1:]):
        assert a1 - b0 >= 96

    plan = plan_blocks((192, 180, 240), slab_z=128, overlap_z=48, tile_xy=140, overlap_xy=48)
    assert plan["grid_shape"] == (2, 2, 2)
    assert len(plan["blocks"]) == 8
    # Expect seams across Z, Y, and X
    axes_seen = {s[2] for s in plan["seams"]}
    assert axes_seen == {0, 1, 2}

    # Verify disjoint midpoint ownership boxes partition the volume completely
    shape = (192, 180, 240)
    covered = np.zeros(shape, dtype=np.int16)
    for blk in plan["blocks"]:
        kz0, kz1, ky0, ky1, kx0, kx1 = blk["keep_zyx"]
        covered[kz0:kz1, ky0:ky1, kx0:kx1] += 1
    assert np.all(covered == 1)


def test_canonical_svd_axes_and_non_square_parameterization() -> None:
    rng = np.random.default_rng(7)
    # Non-square curved rectangle avoids any isotropic-square eigenvalue tie
    u = np.linspace(-40.0, 40.0, 24, dtype=np.float32)
    v = np.linspace(-18.0, 18.0, 14, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    pts = np.stack([uu.ravel(), 0.01 * (uu.ravel() ** 2) + 80.0, vv.ravel() + 50.0], axis=1)
    pts += rng.normal(0.0, 0.05, size=pts.shape).astype(np.float32)
    centered = (pts - pts.mean(axis=0)).astype(np.float64)
    v0, v1 = _canonical_svd_axes(centered)
    assert v0[int(np.argmax(np.abs(v0)))] > 0
    assert v1[int(np.argmax(np.abs(v1)))] > 0
    assert abs(float(np.dot(v0, v1))) < 1e-6

    nrm = np.broadcast_to(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), pts.shape).copy()
    umb = np.tile(np.array([[0.0, 0.0]], dtype=np.float64), (120, 1))
    g = parameterize_sheet_isometric(pts, nrm, umb, np.zeros(3, np.float32), step_vx=3.0)
    assert g is not None
    assert g["valid"].shape[1] > g["valid"].shape[0]
    assert int(g["valid"].sum()) > 100


def test_unwrap_reserved_z_guard() -> None:
    ct, m7, umb = _make_synthetic_cylindrical_scroll((64, 96, 128), radii=(70.0,), umb_xy=(64.0, -40.0))
    with tempfile.TemporaryDirectory() as td:
        with pytest.raises(ValueError, match="reserved_z_min"):
            unwrap_volume(
                scroll="guard_test",
                shape_zyx=ct.shape,
                ct=ct,
                m7=m7,
                umb_xy_at_z=umb,
                lo_xyz=np.array([0.0, 0.0, 1000.0], dtype=np.float32),
                voxel_um=9.0,
                out_dir=td,
                reserved_z_min=1050,
                use_mps=False,
                verbose=False,
            )


def test_unwrap_multislab_and_xy_tiled_exports() -> None:
    ct, m7, umb = _make_synthetic_cylindrical_scroll((160, 168, 192), radii=(72.0, 92.0, 112.0), umb_xy=(96.0, -28.0))
    lo = np.array([10.0, 20.0, 30.0], dtype=np.float32)

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "unwrap_out"
        res = unwrap_volume(
            scroll="synth_tiled",
            shape_zyx=ct.shape,
            ct=ct,
            m7=m7,
            umb_xy_at_z=umb,
            lo_xyz=lo,
            voxel_um=9.0,
            out_dir=out_dir,
            slab_z=112,
            overlap_z=48,
            tile_xy=112,
            overlap_xy=32,
            cell_stride=6,
            mesh_step_vx=3.5,
            min_sheet_surfels=16,
            relax_iters=16,
            use_mps=False,
            do_export_spiral=True,
            do_render_fibers=True,
            verbose=False,
        )
        rep = res["report"]
        assert rep["grid_shape_zyx"] == [2, 2, 2]
        assert rep["num_blocks"] == 8
        assert rep["seam_links"] > 0
        assert rep["seam_winding_consistency"] == 1.0
        assert rep["retained_inconsistent_edges"] == 0
        assert rep["retained_cycle_holonomy"]["cycle_defect_rate"] == 0.0
        assert rep["slab_bleed_through_rate"] == 0.0
        assert rep["total_area_cm2"] > 0.0
        assert rep["largest_sheet_cm2"] > 0.0
        assert rep["tifxyz_audit"]["valid_count"] == rep["tifxyz_audit"]["total_exported"] >= 3
        for tf_p in res["tifxyz_paths"]:
            assert validate_tifxyz(tf_p)["ok"] is True

        sp_aud = verify_spiral_dir(out_dir / "winding_inference")
        assert sp_aud["ok"] is True
        assert sp_aud["arrays_verified"] == 6
        assert sp_aud["num_rays"] > 0
        assert len(rep["fiber_previews"]) >= 1
        assert all(Path(p).exists() for p in rep["fiber_previews"])
        assert (out_dir / "unwrap_report.json").exists()


def test_cli_unwrap_local_npz() -> None:
    ct, m7, umb = _make_synthetic_cylindrical_scroll((128, 112, 160), radii=(70.0, 90.0), umb_xy=(80.0, -30.0))
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        npz_p = td_p / "mini.npz"
        meta_p = td_p / "mini_meta.json"
        out_p = td_p / "cli_out"
        np.savez(npz_p, ct=ct, m7=m7)
        meta_p.write_text(
            json.dumps(
                {
                    "scroll": "mini_scroll",
                    "voxel_um": 9.0,
                    "lo_xyz": [0, 0, 0],
                    "umbilicus_data": {"local_xy_at_z": umb.tolist()},
                }
            )
        )
        env = dict(os.environ)
        src_root = str(Path(__file__).resolve().parents[1] / "src")
        env["PYTHONPATH"] = src_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["OMP_NUM_THREADS"] = "2"
        proc = subprocess.run(
            [
                sys.executable, "-m", "hololock.cli", "unwrap",
                "--input-npz", str(npz_p),
                "--meta-json", str(meta_p),
                "--slab-z", "96",
                "--overlap-z", "32",
                "--tile-xy", "100",
                "--overlap-xy", "32",
                "--relax-iters", "8",
                "--export-spiral",
                "--render-fibers",
                "--no-mps",
                "--out-dir", str(out_p),
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        assert proc.returncode == 0, f"CLI failed:\n{proc.stderr}\n{proc.stdout}"
        rep = json.loads((out_p / "unwrap_report.json").read_text())
        assert rep["retained_cycle_holonomy"]["cycle_defect_rate"] == 0.0
        assert rep["slab_bleed_through_rate"] == 0.0
        assert rep["spiral_fitting"]["ok"] is True
        assert rep["tifxyz_audit"]["valid_count"] == rep["tifxyz_audit"]["total_exported"] >= 2
