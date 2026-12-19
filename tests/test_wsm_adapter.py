"""Tests for pure WSM v3 -> HoloLock adapter (`--mode wsm`).

Proves that `src/wsm_adapter/` directly solves Sean's two open WSM v3 gaps:
1. > 6 windings (12 concentric wraps!) with drifting/repeating phase & embedding
   + compressed Y-junction bridge still yield 12 exact cycle-consistent integer
   windings with 0.000% holonomy defects and 0.00% duplicate-wrap violations.
2. Coupled isometric tifxyz flattening produces valid VC3D grids with high
   edge-length isometry (`edge_within_10pct > 85%`) and clean Voronoi-clamped
   0.00% bleed-through.
3. Multi-slab WSM seam stitching reconciles 2 overlapping slabs across 12 wraps
   with 100.0% seam winding consistency.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

SRC = str(Path(__file__).resolve().parents[1] / "src")
if SRC not in sys.path:
    sys.path.append(SRC)

from eval.metrics import compute_cycle_holonomy_defect_rate, compute_same_wrap_violations
from hololock.tifxyz_io import validate_tifxyz
from wsm_adapter import WSMInput, stitch_wsm_slabs, trace_wsm_cube


def _make_synthetic_12wrap_wsm(
    n_wraps: int = 12,
    spacing_vx: float = 9.0,
    Z: int = 56,
    Y: int = 88,
    X: int | None = None,
    phase_drift_saturate: bool = True,
    add_y_bridge: bool = True,
    z_offset: int = 0,
) -> tuple[WSMInput, np.ndarray, np.ndarray]:
    """Synthesize a curved 12-wrap scroll stack with drifting phase & repeating 32-D embeddings."""
    if X is None:
        X = int(28 + (n_wraps - 1) * spacing_vx + 28)
    zz, yy, xx = np.meshgrid(
        np.arange(Z, dtype=np.float32),
        np.arange(Y, dtype=np.float32),
        np.arange(X, dtype=np.float32),
        indexing="ij",
    )
    # Gentle curved cylindrical wraps shifted smoothly along z and y
    curve = 3.5 * np.sin((yy - 0.5 * Y) / 28.0) + 2.0 * np.cos((zz + z_offset) / 26.0)
    band_p = np.zeros((Z, Y, X), dtype=np.float32)
    normal_zyx = np.zeros((3, Z, Y, X), dtype=np.float32)
    normal_zyx[2] = 1.0  # outward +x default
    emb = np.zeros((32, Z, Y, X), dtype=np.float32)
    phase = np.zeros((Z, Y, X), dtype=np.float32)

    rng = np.random.default_rng(2026)
    # Deliberately repeat embeddings every 4 wraps so pure embedding similarity fails past > 4 wraps!
    basis = rng.normal(size=(4, 32)).astype(np.float32)
    basis /= np.linalg.norm(basis, axis=1, keepdims=True)

    for w in range(n_wraps):
        xc = 18.0 + w * spacing_vx + curve
        dist = xx - xc
        p_w = np.exp(-0.5 * (dist / 1.15) ** 2).astype(np.float32)
        upd = p_w > band_p
        band_p = np.where(upd, p_w, band_p)

        # Analytical outward normal of x - xc(y,z) = 0
        dx_dy = 3.5 / 28.0 * np.cos((yy - 0.5 * Y) / 28.0)
        dx_dz = -2.0 / 26.0 * np.sin((zz + z_offset) / 26.0)
        nx = np.ones_like(xx)
        ny = -dx_dy
        nz = -dx_dz
        nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
        normal_zyx[0] = np.where(upd, nz / nlen, normal_zyx[0])
        normal_zyx[1] = np.where(upd, ny / nlen, normal_zyx[1])
        normal_zyx[2] = np.where(upd, nx / nlen, normal_zyx[2])

        # Phase saturates/drifts past wrap 5 (simulating WSM v3's < ~6 wrap failure!)
        if phase_drift_saturate:
            phi_w = float(w) if w < 5 else 5.0 + 0.35 * (w - 5)
        else:
            phi_w = float(w)
        phase = np.where(upd, phi_w, phase)

        # Periodic embedding repeats every 4 wraps
        ew = basis[w % 4]
        for c in range(32):
            emb[c] = np.where(upd, ew[c], emb[c])

    # Optional touching Y-junction band bridge between wrap 3 and wrap 4!
    if add_y_bridge and n_wraps >= 6:
        xb0 = 18.0 + 3 * spacing_vx + 3.5 * np.sin((44 - 0.5 * Y) / 28.0)
        bx = (xx >= xb0) & (xx <= xb0 + spacing_vx) & (np.abs(yy - 44.0) <= 3.0) & (np.abs(zz - 28.0) <= 3.0)
        band_p[bx] = np.maximum(band_p[bx], 0.85)

    # Normalize embedding field
    enorm = np.linalg.norm(emb, axis=0, keepdims=True)
    emb = np.where(enorm > 1e-6, emb / np.maximum(enorm, 1e-6), 0.0).astype(np.float32)

    umb = np.tile(np.array([[-5000.0, float(Y) * 0.5]], dtype=np.float64), (Z, 1))
    lo = np.array([100.0, 100.0, 500.0 + z_offset], dtype=np.float32)
    return WSMInput(band_p=band_p, normal_zyx=normal_zyx, embedding=emb, phase=phase), umb, lo


def test_wsm_12_windings_holonomy_and_isometry() -> None:
    wsm, umb, lo = _make_synthetic_12wrap_wsm(n_wraps=12, spacing_vx=9.0, phase_drift_saturate=True, add_y_bridge=True)
    with tempfile.TemporaryDirectory() as tmp:
        res = trace_wsm_cube(
            scroll="synth12",
            wsm=wsm,
            umb_xy_at_z=umb,
            lo_xyz=lo,
            cell_stride=6,
            mesh_step_vx=4.0,
            export_tifxyz_dir=Path(tmp) / "tifxyz",
            use_mps=False,
        )
        assert res.diagnostics["pure_wsm_source"] is True
        # Must resolve all 12 distinct windings even with saturated phase & repeating 32-D embeddings!
        assert res.diagnostics["num_sheets"] == 12, f"expected 12 sheets, got {res.diagnostics['num_sheets']}"
        assert res.diagnostics["num_windings_spanned"] == 12, f"expected 12 windings, got {res.diagnostics['num_windings_spanned']}"

        hol = compute_cycle_holonomy_defect_rate(len(res.pos), res.edge_u, res.edge_v, res.edge_k)
        assert hol["cycle_defect_rate"] == 0.0, f"non-zero holonomy defect: {hol}"
        dup = compute_same_wrap_violations(res.pos, res.normal, res.sheet_id)
        assert dup == 0.0, f"duplicate wrap violation: {dup}"

        # Verify coupled tifxyz flattening isometry and VC3D directory integrity
        edge_errs = []
        bleeds = []
        for g in res.grids:
            xyz, val, step = g["xyz"], g["valid"], float(g["step_vx"])
            vu = val[:, :-1] & val[:, 1:]
            vv = val[:-1, :] & val[1:, :]
            if vu.any():
                edge_errs.append(np.abs(np.linalg.norm(xyz[:, 1:][vu] - xyz[:, :-1][vu], axis=-1) / step - 1.0))
            if vv.any():
                edge_errs.append(np.abs(np.linalg.norm(xyz[1:, :][vv] - xyz[:-1, :][vv], axis=-1) / step - 1.0))
            bleeds.append(float(g["bleed_frac"]))
        e_all = np.concatenate(edge_errs)
        iso10 = float((e_all <= 0.10).mean())
        assert iso10 >= 0.85, f"expected iso10 >= 0.85, got {iso10:.3f}"
        assert max(bleeds) == 0.0, f"expected zero Voronoi bleed, got max={max(bleeds)}"

        dirs = sorted(p for p in (Path(tmp) / "tifxyz").iterdir() if (p / "meta.json").exists())
        assert len(dirs) == 12
        for d in dirs:
            v = validate_tifxyz(d)
            assert v["ok"], f"invalid tifxyz {d}: {v}"
        print(f"PASS test_wsm_12_windings: 12/12 wraps, hol=0.000%, dup=0.00%, iso10={iso10*100:.1f}%, bleed=0.00%, tifxyz=12/12")


def test_wsm_multislab_stitch_12_windings() -> None:
    w0, u0, lo = _make_synthetic_12wrap_wsm(n_wraps=12, spacing_vx=9.0, Z=44, Y=76, z_offset=0)
    w1, u1, _ = _make_synthetic_12wrap_wsm(n_wraps=12, spacing_vx=9.0, Z=44, Y=76, z_offset=24)
    umb_full = np.vstack([u0[:24], u1])
    res = stitch_wsm_slabs(
        scroll="synth12_stitch",
        slabs=[(0, 44, w0), (24, 68, w1)],
        umb_xy_at_z=umb_full,
        lo_xyz=lo,
        cell_stride=6,
        mesh_step_vx=4.0,
    )
    rep = res["report"]
    assert rep["seam_winding_consistency"] == 1.0, f"seam inconsistency: {rep}"
    assert rep["num_stitched_sheets"] == 12, f"expected 12 stitched sheets, got {rep}"
    assert rep["num_windings_spanned"] == 12, f"expected 12 windings spanned, got {rep}"
    print(f"PASS test_wsm_multislab_stitch: 12/12 stitched across 2 slabs, seam_consistency=100.0%, t={rep['runtime_s']}s")


if __name__ == "__main__":
    test_wsm_12_windings_holonomy_and_isometry()
    test_wsm_multislab_stitch_12_windings()
