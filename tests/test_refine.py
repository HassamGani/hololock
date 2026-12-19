"""Unit tests for hololock.refine and the `hololock refine` CLI."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

from hololock.refine import (
    fair_cloud_same_sheet,
    project_dominant_sheet_mls,
    refine_tifxyz_directory,
    sample_17_layer_isotropic_voronoi,
    snap_to_ct_recto_face,
)
from hololock.tifxyz_io import validate_tifxyz, write_tifxyz


def _make_two_sheet_phantom(z_dim=48, h=32, w=32, z0=18.0, z1=28.0):
    """Build two parallel flat sheets separated by `z1 - z0` vx with realistic CT Gaussian profile."""
    ct = np.zeros((z_dim, h, w), dtype=np.float32)
    zz = np.arange(z_dim, dtype=np.float32)[:, None, None]
    ct += 140.0 * np.exp(-0.5 * ((zz - z0) / 1.8) ** 2)
    ct += 140.0 * np.exp(-0.5 * ((zz - z1) / 1.8) ** 2)
    ct_u8 = np.clip(ct + 40.0, 0, 255).astype(np.uint8)

    yy, xx = np.meshgrid(np.linspace(4, h - 5, 24), np.linspace(4, w - 5, 24), indexing="ij")
    xyz0 = np.stack([xx, yy, np.full_like(xx, z0)], axis=-1).astype(np.float32)
    xyz1 = np.stack([xx, yy, np.full_like(xx, z1)], axis=-1).astype(np.float32)
    valid = np.ones((24, 24), dtype=bool)
    return ct_u8, xyz0, xyz1, valid


def test_fair_cloud_same_sheet_reduces_normal_jitter_without_cross_wrap_mix():
    rng = np.random.default_rng(7)
    yy, xx = np.meshgrid(np.arange(0, 30, 3.0), np.arange(0, 30, 3.0), indexing="ij")
    p0 = np.stack([xx, yy, np.full_like(xx, 10.0)], axis=-1).reshape(-1, 3).astype(np.float32)
    p1 = p0.copy()
    p1[:, 2] += 12.0
    p0[:, 2] += rng.normal(0.0, 0.8, size=len(p0)).astype(np.float32)
    pos = np.concatenate([p0, p1], axis=0)
    nrm = np.tile([0.0, 0.0, 1.0], (len(pos), 1)).astype(np.float32)
    sid = np.concatenate([np.zeros(len(p0), np.int32), np.ones(len(p1), np.int32)])

    fair_p, _ = fair_cloud_same_sheet(pos, nrm, sid, radius=18.0, sigma=9.0, iters=6)
    assert fair_p[: len(p0), 2].std() < 0.5 * pos[: len(p0), 2].std()
    np.testing.assert_allclose(fair_p[len(p0) :, 2], 22.0, atol=1e-4)
    assert abs(fair_p[: len(p0), 2].mean() - 10.0) < 0.3


def test_recto_snap_moves_onto_rising_inward_edge():
    ct_u8, xyz0, _, valid = _make_two_sheet_phantom(z0=20.0, z1=36.0)
    # Place mesh slightly outward (+1.5 vx) from true peak so recto-snap steps inward toward rising face
    pts = xyz0.copy()
    pts[..., 2] += 1.5
    nrm = np.zeros_like(pts)
    nrm[..., 2] = 1.0
    snapped, shift = snap_to_ct_recto_face(ct_u8, pts, nrm, valid, smooth_sigma=6.0)
    med_shift = float(np.median(shift[valid]))
    assert med_shift < -1.0
    assert float(np.median(snapped[valid, 2])) < 20.5


def test_voronoi_clamp_eliminates_inter_sheet_bleed():
    ct_u8, xyz0, xyz1, valid = _make_two_sheet_phantom(z0=18.0, z1=28.0)
    src_pts = np.concatenate([xyz0.reshape(-1, 3), xyz1.reshape(-1, 3)], axis=0)
    src_nrm = np.tile([0.0, 0.0, 1.0], (len(src_pts), 1)).astype(np.float32)
    src_sid = np.concatenate([np.zeros(valid.size, np.int32), np.ones(valid.size, np.int32)])

    _, _, st_unclamped = sample_17_layer_isotropic_voronoi(
        ct_u8, xyz0, src_pts, src_nrm, src_sid, adaptive_clamp=False, recto_snap=False
    )
    sv_clamped, val_c, st_clamped = sample_17_layer_isotropic_voronoi(
        ct_u8, xyz0, src_pts, src_nrm, src_sid, adaptive_clamp=True, recto_snap=True
    )
    assert st_unclamped["bleed_frac"] > 0.10
    assert st_clamped["bleed_frac"] == 0.0
    assert sv_clamped.shape == (17, 24, 24)
    assert val_c.all()


def test_dominant_sheet_mls_prevents_small_wrap_jump():
    from scipy.spatial import cKDTree

    yy, xx = np.meshgrid(np.arange(0, 40, 4.0), np.arange(0, 40, 4.0), indexing="ij")
    p_main = np.stack([xx, yy, np.full_like(xx, 10.0)], axis=-1).reshape(-1, 3).astype(np.float32)
    # Small conflicting patch on a neighboring wrap slightly closer to one corner query point
    p_other = np.array([[0.0, 0.0, 14.0], [4.0, 0.0, 14.0], [0.0, 4.0, 14.0]], dtype=np.float32)
    src_pts = np.concatenate([p_main, p_other], axis=0)
    src_nrm = np.tile([0.0, 0.0, 1.0], (len(src_pts), 1)).astype(np.float32)
    src_sid = np.concatenate([np.zeros(len(p_main), np.int32), np.ones(len(p_other), np.int32)])
    q = p_main.reshape(10, 10, 3).copy()
    q[0, 0, 2] = 12.5  # closer to p_other (1.5 vx) than p_main (2.5 vx)
    _, _, hit_sid, val = project_dominant_sheet_mls(q, src_pts, src_nrm, src_sid, cKDTree(src_pts))
    assert val.all()
    assert int(hit_sid[0, 0]) == 0


def test_refine_directory_and_cli_roundtrip(tmp_path: Path):
    ct_u8, xyz0, xyz1, valid = _make_two_sheet_phantom(z_dim=56, h=40, w=40, z0=20.0, z1=30.0)
    lo = np.array([100.0, 200.0, 300.0], dtype=np.float32)
    in_tif = tmp_path / "in_tifxyz"
    write_tifxyz(in_tif / "sheet_a", xyz0 + lo, valid, step_vx=1.3)
    write_tifxyz(in_tif / "sheet_b", xyz1 + lo, valid, step_vx=1.3)

    ct_npz = tmp_path / "vol.npz"
    np.savez(ct_npz, ct=ct_u8)
    out_dir = tmp_path / "out_api"
    report = refine_tifxyz_directory(
        in_tif, ct_u8, lo_xyz=lo, out_dir=out_dir, recto_snap=True, half_layers=8, mls_k=12, mls_sigma=4.5
    )
    assert report["valid_sheet_count"] == 2
    assert report["bleed_before"] > 0.10
    assert report["bleed_after"] == 0.0
    assert report["num_layers"] == 17
    assert (out_dir / "refine_report.json").exists()
    for name in ("sheet_a", "sheet_b"):
        assert validate_tifxyz(out_dir / "tifxyz" / name)["ok"]
        stk = np.load(out_dir / "stacks" / f"{name}_stack.npy")
        assert stk.shape == (17, 24, 24)
        assert (out_dir / "previews" / f"{name}_preview.tif").exists()
        assert tifffile.imread(out_dir / "previews" / f"{name}_preview.tif").shape == (24, 24)

    # End-to-end CLI smoke test with --no-recto-snap
    out_cli = tmp_path / "out_cli"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "hololock.cli",
            "refine",
            "--tifxyz-dir",
            str(in_tif),
            "--ct-npz",
            str(ct_npz),
            "--lo-xyz",
            "100",
            "200",
            "300",
            "--out-dir",
            str(out_cli),
            "--no-recto-snap",
            "--half-layers",
            "6",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_rep = json.loads(proc.stdout)
    assert cli_rep["recto_snap"] is False
    assert cli_rep["num_layers"] == 13
    assert cli_rep["bleed_after"] == 0.0
    assert cli_rep["valid_sheet_count"] == 2
