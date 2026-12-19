"""Unit and integration tests for intrinsic Conformal (LSCM) + SLIM UV flattening."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from hololock.flatten import (
    compute_grid_distortion,
    flatten_grid_intrinsic,
    flatten_tifxyz_directory,
)
from hololock.pipeline import run_hololock
from hololock.tifxyz_io import read_tifxyz, validate_tifxyz, write_tifxyz
from hololock.unwrap import unwrap_volume


def _make_sheared_swave_sheet(h: int = 32, w: int = 40, step_vx: float = 3.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Developable S-wave curved sheet sampled with strong shear in (u, v) grid coordinates."""
    r = np.arange(h, dtype=np.float64)
    c = np.arange(w, dtype=np.float64)
    cc, rr = np.meshgrid(c, r)
    # Apply strong shear & nonlinear spacing in parameter space before evaluating 3D cylinder/wave
    s = (cc + 0.72 * rr) * step_vx
    t = (rr * 1.18 + 0.18 * np.sin(cc * 0.25)) * step_vx
    # Developable bent sheet (zero Gaussian curvature -> near-zero isometric distortion achievable!)
    theta = s / 55.0
    x = 55.0 * np.sin(theta) + 40.0
    y = 55.0 * (1.0 - np.cos(theta)) + 40.0
    z = t + 20.0
    xyz = np.stack([x, y, z], axis=-1).astype(np.float32)
    valid = np.ones((h, w), dtype=bool)
    nrm = np.stack([-np.sin(theta), np.cos(theta), np.zeros_like(theta)], axis=-1).astype(np.float32)
    return xyz, valid, nrm


def test_flatten_sheared_developable_sheet() -> None:
    step = 3.0
    xyz, valid, nrm = _make_sheared_swave_sheet(h=32, w=40, step_vx=step)
    xyz_new, nrm_new, val_new, info = flatten_grid_intrinsic(
        xyz, valid, nrm, step_vx=step, slim_iters=25, max_solve_verts=28000
    )
    assert info["applied"] is True
    assert info["before"]["shear_deg_med"] > 25.0
    assert info["before"]["iso10"] < 0.55
    assert info["after"]["flipped_triangles"] == 0
    assert info["mesh_flipped_triangles"] == 0
    assert info["after"]["shear_deg_med"] < 3.0
    assert info["after"]["iso10"] > 0.90
    assert info["after"]["sym_dirichlet"] < 4.05
    assert int(val_new.sum()) > 100
    assert np.all(np.isfinite(xyz_new[val_new]))
    assert np.all(np.isfinite(nrm_new[val_new]))


def test_flatten_interior_hole_and_bowtie_pinch() -> None:
    step = 3.0
    xyz, valid, nrm = _make_sheared_swave_sheet(h=24, w=28, step_vx=step)
    # Cut interior hole
    valid[8:14, 10:16] = False
    # Create checkerboard bowtie pinch at two adjacent quads
    valid[2, 2] = False
    valid[3, 3] = False
    xyz_new, _, val_new, info = flatten_grid_intrinsic(xyz, valid, nrm, step_vx=step, slim_iters=20)
    assert info["applied"] is True
    assert info["after"]["flipped_triangles"] == 0
    assert info["mesh_flipped_triangles"] == 0
    assert info["after"]["shear_deg_med"] < 5.0
    assert int(val_new.sum()) > 100
    assert np.all(xyz_new[val_new, 2] > 0.0)


def test_flatten_coarse_to_fine_prolongation() -> None:
    step = 3.0
    xyz, valid, nrm = _make_sheared_swave_sheet(h=40, w=40, step_vx=step)
    # Force coarse-to-fine path with max_solve_verts=60
    _, _, val_new, info = flatten_grid_intrinsic(
        xyz, valid, nrm, step_vx=step, slim_iters=20, max_solve_verts=60
    )
    assert info["applied"] is True
    assert info["solve_stride"] >= 2
    assert info["after"]["flipped_triangles"] == 0
    assert info["mesh_flipped_triangles"] == 0
    assert info["after"]["shear_deg_med"] < info["before"]["shear_deg_med"] * 0.25
    assert info["after"]["iso10"] > 0.85
    assert int(val_new.sum()) > 200


def test_flatten_cli_and_tifxyz_roundtrip() -> None:
    step = 3.0
    xyz, valid, _ = _make_sheared_swave_sheet(h=20, w=24, step_vx=step)
    with tempfile.TemporaryDirectory() as td:
        in_dir = Path(td) / "in_tf"
        out_dir = Path(td) / "out_flat"
        w_ch = np.where(valid, np.int16(7), np.int16(-32768))
        write_tifxyz(
            in_dir / "sheet_000_w+07",
            xyz,
            valid,
            step_vx=step,
            extra_channels={"winding": w_ch},
            name="sheet_000",
            metadata={"winding": 7, "sheet_id": 0},
        )
        res = subprocess.run(
            [
                sys.executable,
                "-m",
                "hololock.cli",
                "flatten",
                "--tifxyz-dir",
                str(in_dir),
                "--out-dir",
                str(out_dir),
                "--slim-iters",
                "20",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        rep = json.loads(res.stdout)
        assert rep["valid_exported"] == 1
        out_sheet = out_dir / "tifxyz" / "sheet_000_w+07"
        audit = validate_tifxyz(out_sheet)
        assert audit["ok"] is True
        xyz_o, val_o, meta_o = read_tifxyz(out_sheet)
        assert meta_o["winding"] == 7
        dm = compute_grid_distortion(xyz_o, val_o, step)
        assert dm["flipped_triangles"] == 0
        assert dm["shear_deg_med"] < 4.0


def test_pipeline_and_unwrap_with_intrinsic_flatten() -> None:
    Z, Y, X = 128, 128, 160
    zz, yy, xx = np.meshgrid(
        np.arange(Z, dtype=np.float32),
        np.arange(Y, dtype=np.float32),
        np.arange(X, dtype=np.float32),
        indexing="ij",
    )
    ux, uy = 80.0, -40.0
    r = np.hypot(xx - ux, yy - uy)
    r_eff = r + 0.04 * (zz - Z * 0.5)
    prob = np.maximum(
        np.exp(-0.5 * ((r_eff - 82.0) / 1.4) ** 2),
        np.exp(-0.5 * ((r_eff - 102.0) / 1.4) ** 2),
    )
    ct = np.clip(28.0 + prob * 165.0, 0, 255).astype(np.uint8)
    m7 = np.clip(prob * 255.0, 0, 255).astype(np.uint8)
    umb = np.tile(np.array([[ux, uy]], dtype=np.float64), (Z, 1))
    lo = np.array([100.0, 100.0, 500.0], dtype=np.float32)

    res = run_hololock(
        "syn_flat",
        ct,
        m7,
        umb,
        lo,
        cell_stride=6,
        mesh_step_vx=3.0,
        use_mps=False,
        use_intrinsic_flatten=True,
        slim_iters=15,
    )
    assert len(res.grids) >= 1
    dm_syn = compute_grid_distortion(res.grids[0]["xyz"], res.grids[0]["valid"], res.grids[0]["step_vx"])
    assert dm_syn["iso10"] > 0.90
    assert dm_syn["flipped_triangles"] == 0

    with tempfile.TemporaryDirectory() as td:
        out_u = unwrap_volume(
            scroll="syn_unwrap_flat",
            shape_zyx=ct.shape,
            ct=ct,
            m7=m7,
            umb_xy_at_z=umb,
            lo_xyz=lo,
            voxel_um=9.0,
            out_dir=td,
            slab_z=96,
            overlap_z=40,
            flatten_method="lscm_slim",
            slim_iters=15,
            use_mps=False,
            verbose=False,
        )
        rep = out_u["report"]
        assert rep["flatten_method"] == "lscm_slim"
        assert rep["flipped_triangles_total"] == 0
        assert rep["tifxyz_audit"]["valid_count"] == rep["tifxyz_audit"]["total_exported"]
