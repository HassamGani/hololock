"""HoloLock v0.5.1 Intrinsic Conformal (LSCM) + Symmetric Dirichlet (SLIM) Benchmark.

Evaluates:
1. Before (v0.5.0 extrinsic) vs After (v0.5.1 LSCM+SLIM) distortion and Voronoi-clamped
   papyrus-fiber surfaces on:
   - `PHerc1447` top 1.23 cm^2 stitched sheet (`PHerc1447_w058_1024x1536_000_w+28`)
   - `PHerc0841 w00` fiber sheet (`PHerc0841_w00_roi.npz`, `z=[160, 544]`)
2. Native end-to-end `Reader-V3` directly on HoloLock's OWN flattened UV grid (ZERO
   reference-mesh UV projection!), comparing Extrinsic UV vs Conformal+SLIM UV with
   Voronoi anti-bleed clamping and depth-reversal controls on:
   - `PHerc1447 w058` (`PHerc1447_w058_1024x1536_009_w+32`) vs official w058 ref
   - `PHerc0841 w00` (`PHerc0841_w00_roi.npz`) vs independent 2.403 um ground-truth answer key

Writes:
- `benchmarks/flatten_v051.json`
- `docs/figures_v2/flatten_v051_before_after.png`
- `docs/figures_v2/native_reader_v3_v051.png`
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch
from scipy.ndimage import gaussian_filter, label as nd_label, map_coordinates
from scipy.spatial import cKDTree

torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hololock import hololock_core
from hololock.flatten import compute_grid_distortion, flatten_grid_intrinsic
from hololock.pipeline import run_hololock
from hololock.tifxyz_io import read_tifxyz
from hololock.unwrap import _render_top_grids_against_scene
from ink_eval.reader_v3 import infer_reader_v3, load_reader_v3

DRIVE_OLD = Path("/Users/hassamgani/Library/CloudStorage/GoogleDrive-hassamgani880@gmail.com/My Drive/Comp0/vesuvius-dec-2026")
DRIVE_DATA_OLD = DRIVE_OLD / "data"
RV3_CKPT = DRIVE_OLD / "models" / "reader-v3.pth"

DRIVE_V050 = Path("/Users/hassamgani/Library/CloudStorage/GoogleDrive-hassamgani880@gmail.com/My Drive/Comp0_data/vesuvius/v050")
BIG_NPZ = DRIVE_V050 / "PHerc1447_w058_1024x1536.npz"
BIG_META = DRIVE_V050 / "PHerc1447_w058_1024x1536_meta.json"
BIG_OUT = DRIVE_V050 / "pherc1447_w058_1024x1536_out"

S2_NPZ = DRIVE_DATA_OLD / "PHerc0841_w00_roi.npz"
S2_META = DRIVE_DATA_OLD / "PHerc0841_w00_roi_meta.json"


def _compute_normals(xyz_loc: np.ndarray, val: np.ndarray, umb_xy_at_z: np.ndarray, lo_xyz: np.ndarray) -> np.ndarray:
    """Compute smooth outward-oriented unit normals on a local tifxyz grid."""
    Z = len(umb_xy_at_z)
    du = np.zeros_like(xyz_loc)
    dv = np.zeros_like(xyz_loc)
    du[:, 1:-1] = xyz_loc[:, 2:] - xyz_loc[:, :-2]
    du[:, 0] = xyz_loc[:, 1] - xyz_loc[:, 0]
    du[:, -1] = xyz_loc[:, -1] - xyz_loc[:, -2]
    dv[1:-1, :] = xyz_loc[2:, :] - xyz_loc[:-2, :]
    dv[0, :] = xyz_loc[1, :] - xyz_loc[0, :]
    dv[-1, :] = xyz_loc[-1, :] - xyz_loc[-2, :]
    cr = np.cross(du, dv)
    cl = np.linalg.norm(cr, axis=-1, keepdims=True) + 1e-9
    n_g = np.where(val[..., None], cr / cl, 0.0).astype(np.float32)
    # Orient outward away from scroll umbilicus
    iz = np.clip(np.rint(xyz_loc[..., 2]).astype(np.int32), 0, Z - 1)
    ux = umb_xy_at_z[iz, 0] - lo_xyz[0]
    uy = umb_xy_at_z[iz, 1] - lo_xyz[1]
    dot = n_g[..., 0] * (xyz_loc[..., 0] - ux) + n_g[..., 1] * (xyz_loc[..., 1] - uy)
    n_g[dot < 0] = -n_g[dot < 0]
    # Replace degenerate boundary normals with nearest neighbor or radial vector
    bad = val & (np.linalg.norm(n_g, axis=-1) < 0.5)
    if bad.any():
        rx = xyz_loc[..., 0] - ux
        ry = xyz_loc[..., 1] - uy
        rl = np.hypot(rx, ry) + 1e-9
        n_g[bad, 0] = rx[bad] / rl[bad]
        n_g[bad, 1] = ry[bad] / rl[bad]
        n_g[bad, 2] = 0.0
    return n_g


def _quad_shear_map(xyz: np.ndarray, val: np.ndarray) -> np.ndarray:
    """Return `(H, W)` per-pixel shear angle error |angle(du,dv)-90| in degrees (NaN where invalid)."""
    H, W = val.shape
    out = np.full((H, W), np.nan, dtype=np.float32)
    vq = val[:-1, :-1] & val[:-1, 1:] & val[1:, :-1] & val[1:, 1:]
    if not vq.any():
        return out
    p00 = xyz[:-1, :-1][vq].astype(np.float64)
    eu = xyz[:-1, 1:][vq].astype(np.float64) - p00
    ev = xyz[1:, :-1][vq].astype(np.float64) - p00
    lu = np.linalg.norm(eu, axis=-1) + 1e-12
    lv = np.linalg.norm(ev, axis=-1) + 1e-12
    ang = np.abs(np.degrees(np.arccos(np.clip(np.sum(eu * ev, axis=-1) / (lu * lv), -1.0, 1.0))) - 90.0)
    out[:-1, :-1][vq] = ang.astype(np.float32)
    return out


def _enhance_fiber(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if not valid.any():
        return np.zeros_like(img, dtype=np.float32)
    fill = float(np.median(img[valid]))
    base = np.where(valid, img, fill).astype(np.float32)
    lo, hi = np.percentile(base[valid], [2, 98])
    norm = np.clip((base - lo) / max(1e-5, hi - lo), 0.0, 1.0)
    blur = gaussian_filter(norm, sigma=3.5)
    sharp = np.clip(norm + 0.55 * (norm - blur), 0.0, 1.0)
    return np.where(valid, sharp, 0.0).astype(np.float32)


def _load_scene_from_tifxyz(
    tf_dir: Path, lo_xyz: np.ndarray, umb_xy_at_z: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    dirs = sorted(d for d in tf_dir.iterdir() if d.is_dir() and (d / "meta.json").exists())
    pts_l, nrm_l, sid_l, loaded = [], [], [], []
    for si, d in enumerate(dirs):
        xyz, val, meta = read_tifxyz(d)
        if not val.any():
            continue
        xyz_loc = (xyz - lo_xyz[None, None, :]).astype(np.float32)
        n_g = _compute_normals(xyz_loc, val, umb_xy_at_z, lo_xyz)
        pts_l.append(xyz_loc[val])
        nrm_l.append(n_g[val])
        sid_l.append(np.full(int(val.sum()), si, dtype=np.int32))
        loaded.append(
            {
                "name": d.name,
                "xyz": xyz_loc,
                "nrm": n_g,
                "valid": val,
                "step_vx": 1.0 / float(meta["scale"][0]),
                "sheet_id": si,
                "winding": int(meta.get("winding", 0)),
            }
        )
    return np.concatenate(pts_l, axis=0), np.concatenate(nrm_l, axis=0), np.concatenate(sid_l, axis=0), loaded


def _upsample_grid_to_1vx(
    xyz_loc: np.ndarray,
    nrm: np.ndarray,
    val: np.ndarray,
    step_vx: float,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
    target_step: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact bilinear UV upsampling strictly inside HoloLock's OWN `(u, v)` grid."""
    sub_xyz = xyz_loc[r0:r1, c0:c1]
    sub_nrm = nrm[r0:r1, c0:c1]
    sub_val = val[r0:r1, c0:c1]
    hs, ws = sub_val.shape
    scale = float(step_vx) / float(target_step)
    h_out = max(2, int(round((hs - 1) * scale)) + 1)
    w_out = max(2, int(round((ws - 1) * scale)) + 1)

    rr = np.linspace(0.0, hs - 1.0, h_out, dtype=np.float64)
    cc = np.linspace(0.0, ws - 1.0, w_out, dtype=np.float64)
    rg, cg = np.meshgrid(rr, cc, indexing="ij")

    # Pixel valid iff all 4 enclosing grid corners are valid (zero interpolation across holes!)
    ir = np.clip(np.floor(rg).astype(np.int32), 0, hs - 2)
    ic = np.clip(np.floor(cg).astype(np.int32), 0, ws - 2)
    v_out = sub_val[ir, ic] & sub_val[ir, ic + 1] & sub_val[ir + 1, ic] & sub_val[ir + 1, ic + 1]

    xyz_o = np.full((h_out, w_out, 3), -1.0, dtype=np.float32)
    nrm_o = np.zeros((h_out, w_out, 3), dtype=np.float32)
    if v_out.any():
        fr = (rg - ir).astype(np.float32)
        fc = (cg - ic).astype(np.float32)
        w00 = (1.0 - fr) * (1.0 - fc)
        w01 = (1.0 - fr) * fc
        w10 = fr * (1.0 - fc)
        w11 = fr * fc
        for ch in range(3):
            xc = (
                w00 * sub_xyz[ir, ic, ch]
                + w01 * sub_xyz[ir, ic + 1, ch]
                + w10 * sub_xyz[ir + 1, ic, ch]
                + w11 * sub_xyz[ir + 1, ic + 1, ch]
            )
            xyz_o[..., ch] = np.where(v_out, xc, -1.0)
            nc = (
                w00 * sub_nrm[ir, ic, ch]
                + w01 * sub_nrm[ir, ic + 1, ch]
                + w10 * sub_nrm[ir + 1, ic, ch]
                + w11 * sub_nrm[ir + 1, ic + 1, ch]
            )
            nrm_o[..., ch] = np.where(v_out, nc, 0.0)
        nlen = np.linalg.norm(nrm_o, axis=-1, keepdims=True) + 1e-9
        nrm_o = np.where(v_out[..., None], nrm_o / nlen, 0.0).astype(np.float32)
    return xyz_o, nrm_o, v_out


def _sample_native_17_layer_voronoi(
    ct: np.ndarray,
    xyz_1vx: np.ndarray,
    nrm_1vx: np.ndarray,
    val_1vx: np.ndarray,
    sheet_id: int,
    scene_pos: np.ndarray,
    scene_nrm: np.ndarray,
    scene_sid: np.ndarray,
    half_layers: int = 8,
    voronoi_alpha: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Sample 17-layer Voronoi-clamped surface volume natively at HoloLock's own UV pixels."""
    Z, Y, X = ct.shape
    H, W = val_1vx.shape
    n_layers = 2 * half_layers + 1
    offsets = np.arange(-half_layers, half_layers + 1, dtype=np.float32)
    sv = np.zeros((n_layers, H, W), dtype=np.float32)

    in_b = (
        val_1vx
        & (xyz_1vx[..., 0] >= 2)
        & (xyz_1vx[..., 0] <= X - 3)
        & (xyz_1vx[..., 1] >= 2)
        & (xyz_1vx[..., 1] <= Y - 3)
        & (xyz_1vx[..., 2] >= 2)
        & (xyz_1vx[..., 2] <= Z - 3)
    )
    if not in_b.any():
        return sv, in_b, 0.0

    pts_v = xyz_1vx[in_b].astype(np.float32)
    nrm_v = nrm_1vx[in_b].astype(np.float32)
    n_v = len(pts_v)
    sid_v = np.full(n_v, int(sheet_id), dtype=np.int32)

    # Inter-sheet Voronoi clearances against ALL other scene surfels
    tree_sc = cKDTree(scene_pos)
    k_q = min(20, len(scene_pos))
    idxs_sc = tree_sc.query(pts_v, k=k_q, distance_upper_bound=26.0, workers=4)[1]
    if k_q == 1:
        idxs_sc = idxs_sc[:, None]
    n_sc = len(scene_pos)
    v_sc = idxs_sc < n_sc
    uniq_sc, inv_sc = np.unique(idxs_sc[v_sc], return_inverse=True)
    comb_pos = np.concatenate([pts_v, scene_pos[uniq_sc]], axis=0).astype(np.float32)
    comb_nrm = np.concatenate([nrm_v, scene_nrm[uniq_sc]], axis=0).astype(np.float32)
    comb_sid = np.concatenate([sid_v, scene_sid[uniq_sc]], axis=0).astype(np.int32)
    remapped = np.full((n_v, k_q), len(comb_pos), dtype=np.int64)
    remapped[v_sc] = n_v + inv_sc
    full_idx = np.full((len(comb_pos), k_q), len(comb_pos), dtype=np.int64)
    full_idx[:n_v] = remapped
    bounds = hololock_core.mesh_clearances(comb_pos, comb_nrm, comb_sid, full_idx, float(half_layers), True)[:n_v]

    d_in, d_out, safe_in, safe_out = bounds.T
    lo_t = np.minimum(float(half_layers), voronoi_alpha * safe_in)
    hi_t = np.minimum(float(half_layers), voronoi_alpha * safe_out)
    t_mat = np.clip(offsets[None, :], -lo_t[:, None], hi_t[:, None])
    bleed = (t_mat < -0.5 * d_in[:, None]) | (t_mat > 0.5 * d_out[:, None])
    bleed_frac = float(bleed.mean())

    ct_f = ct.astype(np.float32, copy=False)
    stack = hololock_core.sample_rays(ct_f, pts_v, nrm_v, t_mat)  # (n_v, 17)
    rr, cc = np.nonzero(in_b)
    sv[:, rr, cc] = stack.T
    return sv, in_b, bleed_frac


def _compute_ink_metrics(pred: np.ndarray, ref: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    m = valid & np.isfinite(pred) & np.isfinite(ref)
    if int(m.sum()) < 100:
        return {"corr": 0.0, "cnr": 0.0, "roc_auc": 0.5, "dice_top15": 0.0, "false_ink_bg": 0.0}
    p = pred[m].astype(np.float64)
    r = ref[m].astype(np.float64)
    p0, r0 = p - p.mean(), r - r.mean()
    corr = float(np.sum(p0 * r0) / (np.sqrt(np.sum(p0 * p0) * np.sum(r0 * r0)) + 1e-9))
    fg = r >= float(np.percentile(r, 88))
    bg = r <= float(np.percentile(r, 40))
    cnr = float((p[fg].mean() - p[bg].mean()) / (p[bg].std() + 1e-6)) if (fg.any() and bg.any()) else 0.0
    false_ink = float((p[bg] >= 0.5).mean()) if bg.any() else 0.0
    p_bin = p >= float(np.percentile(p, 85))
    r_bin = r >= float(np.percentile(r, 85))
    dice = float(2.0 * (p_bin & r_bin).sum() / max(1, p_bin.sum() + r_bin.sum()))
    scores = np.concatenate([p[fg], p[bg]])
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    n1, n0 = float(fg.sum()), float(bg.sum())
    auc = float((ranks[: fg.sum()].sum() - n1 * (n1 + 1.0) / 2.0) / (n1 * n0))
    return {
        "corr": round(corr, 4),
        "cnr": round(cnr, 3),
        "roc_auc": round(auc, 4),
        "dice_top15": round(dice, 4),
        "false_ink_bg": round(false_ink, 4),
    }


def _eval_native_reader_v3(
    rv3,
    dev_rv3,
    ct: np.ndarray,
    xyz_1vx: np.ndarray,
    nrm_1vx: np.ndarray,
    val_1vx: np.ndarray,
    sheet_id: int,
    scene_pos: np.ndarray,
    scene_nrm: np.ndarray,
    scene_sid: np.ndarray,
    ref_pts_loc: np.ndarray,
    ref_ink_vals: np.ndarray,
    dist_thresh: float = 5.0,
) -> dict:
    sv, in_b, bleed_frac = _sample_native_17_layer_voronoi(
        ct, xyz_1vx, nrm_1vx, val_1vx, sheet_id, scene_pos, scene_nrm, scene_sid
    )
    ink_both = infer_reader_v3(rv3, dev_rv3, sv, valid_mask=in_b, both_directions=True)
    ink_a = infer_reader_v3(rv3, dev_rv3, sv, valid_mask=in_b, both_directions=False)
    ink_b = infer_reader_v3(rv3, dev_rv3, sv[::-1].copy(), valid_mask=in_b, both_directions=False)

    # Strictly post-inference 3D nearest-point lookup against reference map
    H, W = in_b.shape
    ref_map = np.full((H, W), np.nan, dtype=np.float32)
    matched = np.zeros((H, W), dtype=bool)
    pts_q = xyz_1vx[in_b]
    dd, nn = cKDTree(ref_pts_loc).query(pts_q, k=1, distance_upper_bound=dist_thresh)
    ok = np.isfinite(dd)
    rr, cc = np.nonzero(in_b)
    ref_map[rr[ok], cc[ok]] = ref_ink_vals[nn[ok]]
    matched[rr[ok], cc[ok]] = True

    metrics = _compute_ink_metrics(ink_both, ref_map, matched)
    # Identify forward polarity as whichever direction yields higher FG-BG contrast
    r_m = ref_map[matched]
    fg_t = float(np.percentile(r_m, 88))
    bg_t = float(np.percentile(r_m, 40))
    fg_m = matched & (ref_map >= fg_t)
    bg_m = matched & (ref_map <= bg_t)
    ca = float(ink_a[fg_m].mean() - ink_a[bg_m].mean())
    cb = float(ink_b[fg_m].mean() - ink_b[bg_m].mean())
    if cb >= ca:
        ink_fwd, ink_rev, c_fwd, c_rev, fwd_dir = ink_b, ink_a, cb, ca, "reversed_z"
    else:
        ink_fwd, ink_rev, c_fwd, c_rev, fwd_dir = ink_a, ink_b, ca, cb, "normal_z"
    drop_pct = round(100.0 * (1.0 - c_rev / max(1e-6, c_fwd)), 1)
    return {
        "metrics": {
            **metrics,
            "bleed_frac": round(bleed_frac, 5),
            "matched_px": int(matched.sum()),
            "total_valid_px": int(in_b.sum()),
            "surf_dist_med_vx": round(float(np.median(dd[ok])), 3) if ok.any() else float("nan"),
            "fwd_dir": fwd_dir,
            "fwd_fg_minus_bg": round(c_fwd, 4),
            "rev_fg_minus_bg": round(c_rev, 4),
            "contrast_drop_pct": drop_pct,
            "fwd_auc": _compute_ink_metrics(ink_fwd, ref_map, matched)["roc_auc"],
            "rev_auc": _compute_ink_metrics(ink_rev, ref_map, matched)["roc_auc"],
        },
        "ink_both": ink_both,
        "ink_fwd": ink_fwd,
        "ink_rev": ink_rev,
        "ref_map": ref_map,
        "valid": in_b,
        "matched": matched,
    }


def _find_uv_bbox_for_ref(xyz_loc: np.ndarray, val: np.ndarray, ref_pts_loc: np.ndarray, pad: int = 8) -> tuple[int, int, int, int]:
    """Crop a sheet's OWN `(r, c)` grid to the bounding box overlapping reference 3D points."""
    H, W = val.shape
    pts = xyz_loc[val]
    dd, _ = cKDTree(ref_pts_loc[::2]).query(pts, k=1, distance_upper_bound=8.0)
    hit = np.isfinite(dd)
    rr, cc = np.nonzero(val)
    rr_h, cc_h = rr[hit], cc[hit]
    if len(rr_h) < 16:
        raise RuntimeError(f"Insufficient 3D overlap with reference points: {len(rr_h)}")
    return (
        max(0, int(rr_h.min()) - pad),
        min(H, int(rr_h.max()) + pad + 1),
        max(0, int(cc_h.min()) - pad),
        min(W, int(cc_h.max()) + pad + 1),
    )


def main() -> None:
    t_all = time.perf_counter()
    results: dict = {}

    # ------------------------------------------------------------------
    # PART 1: PHerc1447 top 1.23 cm^2 sheet (PHerc1447_w058_1024x1536_000_w+28)
    # ------------------------------------------------------------------
    print("\n=== [1/4] PHerc1447 1.23 cm^2 top stitched sheet ===")
    meta_big = json.loads(BIG_META.read_text())
    lo_big = np.array(meta_big["lo_xyz"], dtype=np.float32)
    umb_big = np.array(meta_big["umbilicus_data"]["local_xy_at_z"], dtype=np.float64)
    vox_big = float(meta_big["voxel_um"])
    with np.load(BIG_NPZ) as d:
        ct_big = d["ct"]
    scene_pos_big, scene_nrm_big, scene_sid_big, sheets_big = _load_scene_from_tifxyz(
        BIG_OUT / "tifxyz", lo_big, umb_big
    )
    sh0 = [s for s in sheets_big if s["name"] == "PHerc1447_w058_1024x1536_000_w+28"][0]
    xyz0_f, nrm0_f, val0_f, info0 = flatten_grid_intrinsic(
        sh0["xyz"], sh0["valid"], sh0["nrm"], step_vx=sh0["step_vx"], slim_iters=8, max_solve_verts=16000
    )
    # Recompute outward normals on flattened grid and measure normal deviation vs original fine sheet
    nrm0_f = _compute_normals(xyz0_f, val0_f, umb_big, lo_big)
    pts0_o = sh0["xyz"][sh0["valid"]]
    pts0_n = xyz0_f[val0_f][::10]
    nrm0_n = nrm0_f[val0_f][::10]
    _, nn0 = cKDTree(pts0_o).query(pts0_n, k=1)
    perp0 = np.abs(np.sum((pts0_o[nn0] - pts0_n) * nrm0_n, axis=-1))
    norm_dev0 = {
        "med_vx": round(float(np.median(perp0)), 3),
        "p90_vx": round(float(np.percentile(perp0, 90)), 3),
        "med_um": round(float(np.median(perp0)) * vox_big, 2),
    }
    g0_bef = {**sh0}
    g0_aft = {**sh0, "xyz": xyz0_f, "nrm": nrm0_f, "valid": val0_f}
    _render_top_grids_against_scene(ct_big, ct_big.shape, [g0_bef, g0_aft], scene_pos_big, scene_nrm_big, scene_sid_big, half_slab_vx=5.0)
    area0_cm2 = float(info0["after"]["area_vx2"]) * (vox_big * 1e-4) ** 2
    print(f"  000 Before: {info0['before']}")
    print(f"  000 After : {info0['after']} | stride={info0['solve_stride']} iters={info0['arap_iters_run']}+{info0['slim_iters_run']} t={info0['runtime_s']}s area={area0_cm2:.3f} cm^2 norm_dev={norm_dev0}")
    results["pherc1447_top_sheet"] = {
        "name": sh0["name"],
        "area_cm2": round(area0_cm2, 3),
        "normal_dev_vs_orig": norm_dev0,
        "bleed_before": round(float(g0_bef["bleed_frac"]), 5),
        "bleed_after": round(float(g0_aft["bleed_frac"]), 5),
        **info0,
    }

    # ------------------------------------------------------------------
    # PART 2: PHerc0841 w00 fiber sheet (exact same ROI as fiber_and_xsec_vs_herculex.png)
    # ------------------------------------------------------------------
    print("\n=== [2/4] PHerc0841 w00 fiber sheet (z=[160, 544]) ===")
    with np.load(S2_NPZ) as d2:
        ct2_full, m72_full = d2["ct"], d2["m7"]
    meta2 = json.loads(S2_META.read_text())
    vox2 = float(meta2["voxel_um"])
    z0_2, z1_2 = 160, 544
    ct2_sub = ct2_full[z0_2:z1_2].copy()
    m72_sub = m72_full[z0_2:z1_2].copy()
    umb2_sub = np.array(meta2["umbilicus_data"]["local_xy_at_z"][z0_2:z1_2], dtype=np.float64)
    lo2_sub = np.array([meta2["lo_xyz"][0], meta2["lo_xyz"][1], meta2["lo_xyz"][2] + z0_2], dtype=np.float32)

    res0841_bef = run_hololock("PHerc0841_w00", ct2_sub, m72_sub, umb2_sub, lo2_sub, cell_stride=6, mesh_step_vx=2.5, use_intrinsic_flatten=False, method_name="HoloLock_v050")
    res0841_aft = run_hololock("PHerc0841_w00", ct2_sub, m72_sub, umb2_sub, lo2_sub, cell_stride=6, mesh_step_vx=2.5, use_intrinsic_flatten=True, slim_iters=8, method_name="HoloLock_v051")
    # Pick the largest continuous sheet (matching make_judge_fiber_comparison.py) and its same sheet_id after flattening
    g2_bef = sorted(res0841_bef.grids, key=lambda g: -int(g["valid"].sum()))[0]
    g2_aft = [g for g in res0841_aft.grids if g["sheet_id"] == g2_bef["sheet_id"]][0]
    dm2_bef = compute_grid_distortion(g2_bef["xyz"], g2_bef["valid"], g2_bef["step_vx"])
    dm2_aft = compute_grid_distortion(g2_aft["xyz"], g2_aft["valid"], g2_aft["step_vx"])
    fm2 = g2_aft.get("flatten_metrics", {})
    print(f"  0841_sub sheet_id={g2_bef['sheet_id']} Before: {dm2_bef}")
    print(f"  0841_sub sheet_id={g2_aft['sheet_id']} After : {dm2_aft} | stride={fm2.get('solve_stride')} iters={fm2.get('slim_iters_run')} t={fm2.get('runtime_s')}s")
    results["pherc0841_fiber_sheet"] = {
        "sheet_id": int(g2_bef["sheet_id"]),
        "area_mm2": round(float(dm2_aft["area_vx2"]) * (vox2 * 1e-3) ** 2, 2),
        "bleed_before": round(float(g2_bef["bleed_frac"]), 5),
        "bleed_after": round(float(g2_aft["bleed_frac"]), 5),
        "init_method": fm2.get("init_method"),
        "solve_stride": fm2.get("solve_stride"),
        "slim_iters_run": fm2.get("slim_iters_run"),
        "runtime_s": fm2.get("runtime_s"),
        "before": dm2_bef,
        "after": dm2_aft,
    }

    # ------------------------------------------------------------------
    # PART 3: Native End-to-End Reader-V3 on HoloLock's OWN Flattened UV Grids
    # ------------------------------------------------------------------
    rv3, dev_rv3 = load_reader_v3(RV3_CKPT)

    print("\n=== [3/4] Native Reader-V3: PHerc1447 w058 (sheet 009, OWN UV grid!) ===")
    r_npz = np.load(DRIVE_DATA_OLD / "pherc1447_w058_ref_sv.npz")
    r0_r, r1_r, c0_r, c1_r = int(r_npz["r0"]), int(r_npz["r1"]), int(r_npz["c0"]), int(r_npz["c1"])
    wx, wy, wz = [tifffile.imread(DRIVE_DATA_OLD / "pherc1447_w058_tifxyz" / f"{c}.tif") for c in "xyz"]
    rr_r, cc_r = np.meshgrid(
        np.linspace(r0_r, r1_r - 1, 512) * (wx.shape[0] - 1) / 4579.0,
        np.linspace(c0_r, c1_r - 1, 512) * (wx.shape[1] - 1) / 8079.0,
        indexing="ij",
    )
    qx = map_coordinates(wx, [rr_r, cc_r], order=1, mode="nearest") - lo_big[0]
    qy = map_coordinates(wy, [rr_r, cc_r], order=1, mode="nearest") - lo_big[1]
    qz = map_coordinates(wz, [rr_r, cc_r], order=1, mode="nearest") - lo_big[2]
    in_roi_1447 = (qx >= 4) & (qx < ct_big.shape[2] - 4) & (qy >= 4) & (qy < ct_big.shape[1] - 4) & (qz >= 4) & (qz < ct_big.shape[0] - 4)
    ref_17_1447 = r_npz["sv"][15 - 8 : 15 + 9]
    ink_ref_1447 = infer_reader_v3(rv3, dev_rv3, ref_17_1447, valid_mask=in_roi_1447, both_directions=True)
    ref_pts_1447 = np.stack([qx[in_roi_1447], qy[in_roi_1447], qz[in_roi_1447]], axis=-1).astype(np.float32)
    ref_vals_1447 = ink_ref_1447[in_roi_1447].astype(np.float32)

    sh9 = [s for s in sheets_big if s["name"] == "PHerc1447_w058_1024x1536_009_w+32"][0]
    xyz9_f, nrm9_f, val9_f, info9 = flatten_grid_intrinsic(
        sh9["xyz"], sh9["valid"], sh9["nrm"], step_vx=sh9["step_vx"], slim_iters=8, max_solve_verts=16000
    )
    nrm9_f = _compute_normals(xyz9_f, val9_f, umb_big, lo_big)

    # Extrinsic (Before) native 1.0 vx crop + Reader-V3
    bb9_b = _find_uv_bbox_for_ref(sh9["xyz"], sh9["valid"], ref_pts_1447, pad=6)
    x9b_1, n9b_1, v9b_1 = _upsample_grid_to_1vx(sh9["xyz"], sh9["nrm"], sh9["valid"], sh9["step_vx"], *bb9_b, target_step=1.0)
    ev9_bef = _eval_native_reader_v3(
        rv3, dev_rv3, ct_big, x9b_1, n9b_1, v9b_1, sh9["sheet_id"], scene_pos_big, scene_nrm_big, scene_sid_big, ref_pts_1447, ref_vals_1447
    )
    # Conformal+SLIM (After) native 1.0 vx crop + Reader-V3
    bb9_a = _find_uv_bbox_for_ref(xyz9_f, val9_f, ref_pts_1447, pad=6)
    x9a_1, n9a_1, v9a_1 = _upsample_grid_to_1vx(xyz9_f, nrm9_f, val9_f, sh9["step_vx"], *bb9_a, target_step=1.0)
    ev9_aft = _eval_native_reader_v3(
        rv3, dev_rv3, ct_big, x9a_1, n9a_1, v9a_1, sh9["sheet_id"], scene_pos_big, scene_nrm_big, scene_sid_big, ref_pts_1447, ref_vals_1447
    )
    print(f"  009 Before dist: {info9['before']} | native RV3: {ev9_bef['metrics']}")
    print(f"  009 After  dist: {info9['after']} | native RV3: {ev9_aft['metrics']}")
    results["native_reader_v3_pherc1447_w058"] = {
        "sheet_name": sh9["name"],
        "flatten": info9,
        "before_extrinsic_uv": ev9_bef["metrics"],
        "after_slim_uv": ev9_aft["metrics"],
    }

    # Scroll B: PHerc0841 w00 full ROI vs independent 2.403 um ground truth answer key
    print("\n=== [4/4] Native Reader-V3: PHerc0841 w00 (full ROI, OWN UV grid vs 2.403 um GT!) ===")
    lo2_full = np.array(meta2["lo_xyz"], dtype=np.float32)
    umb2_full = np.array(meta2["umbilicus_data"]["local_xy_at_z"], dtype=np.float64)
    gt2_img = np.load(DRIVE_DATA_OLD / "pherc0841_w00_2p4um_crop512.npy").astype(np.float32)
    ref2_npz = np.load(DRIVE_DATA_OLD / "pherc0841_w00_ref_sv.npz")
    r0_2, r1_2, c0_2, c1_2 = int(ref2_npz["r0"]), int(ref2_npz["r1"]), int(ref2_npz["c0"]), int(ref2_npz["c1"])
    w2x, w2y, w2z = [tifffile.imread(DRIVE_DATA_OLD / "pherc0841_w00_tifxyz" / f"{c}.tif") for c in "xyz"]
    rr_2, cc_2 = np.meshgrid(
        np.linspace(r0_2, r1_2 - 1, 512) * (w2x.shape[0] - 1) / float(w2x.shape[0] - 1),
        np.linspace(c0_2, c1_2 - 1, 512) * (w2x.shape[1] - 1) / float(w2x.shape[1] - 1),
        indexing="ij",
    )
    # Match exact scale from ref_sv if shape differs
    if r1_2 > w2x.shape[0] or c1_2 > w2x.shape[1]:
        ref_h = float(ref2_npz.get("full_h", w2x.shape[0] * 20))
        ref_w = float(ref2_npz.get("full_w", w2x.shape[1] * 20))
        rr_2, cc_2 = np.meshgrid(
            np.linspace(r0_2, r1_2 - 1, 512) * (w2x.shape[0] - 1) / (ref_h - 1.0),
            np.linspace(c0_2, c1_2 - 1, 512) * (w2x.shape[1] - 1) / (ref_w - 1.0),
            indexing="ij",
        )
    q2x = map_coordinates(w2x, [rr_2, cc_2], order=1, mode="nearest") - lo2_full[0]
    q2y = map_coordinates(w2y, [rr_2, cc_2], order=1, mode="nearest") - lo2_full[1]
    q2z = map_coordinates(w2z, [rr_2, cc_2], order=1, mode="nearest") - lo2_full[2]
    in_roi_0841 = (q2x >= 4) & (q2x < ct2_full.shape[2] - 4) & (q2y >= 4) & (q2y < ct2_full.shape[1] - 4) & (q2z >= 4) & (q2z < ct2_full.shape[0] - 4)
    gt2_pts = np.stack([q2x[in_roi_0841], q2y[in_roi_0841], q2z[in_roi_0841]], axis=-1).astype(np.float32)
    gt2_vals = gt2_img[in_roi_0841].astype(np.float32)

    # Trace full PHerc0841 w00 ROI once without flatten, find best overlapping sheet to w00 GT, then compare before vs after
    res0841_full_b = run_hololock("PHerc0841_w00_full", ct2_full, m72_full, umb2_full, lo2_full, cell_stride=6, mesh_step_vx=2.5, use_intrinsic_flatten=False)
    tree_gt2 = cKDTree(gt2_pts[::2])
    best_g, best_hits = None, 0
    for g in res0841_full_b.grids:
        pts_g = g["xyz"][g["valid"]]
        dd_g, _ = tree_gt2.query(pts_g, k=1, distance_upper_bound=6.0)
        h_g = int(np.isfinite(dd_g).sum())
        if h_g > best_hits:
            best_hits = h_g
            best_g = g
    assert best_g is not None and best_hits >= 50, f"Low w00 overlap: {best_hits}"
    print(f"  Best w00 sheet_id={best_g['sheet_id']} w={best_g['winding']} hits={best_hits} verts={int(best_g['valid'].sum())}")

    # Build full scene surfels from res0841_full_b
    sc2_p = np.concatenate([g["xyz"][g["valid"]] for g in res0841_full_b.grids], axis=0).astype(np.float32)
    sc2_n = np.concatenate([g["nrm"][g["valid"]] for g in res0841_full_b.grids], axis=0).astype(np.float32)
    sc2_s = np.concatenate([np.full(int(g["valid"].sum()), int(g["sheet_id"]), dtype=np.int32) for g in res0841_full_b.grids], axis=0)

    x2_f, n2_f, v2_f, info2_full = flatten_grid_intrinsic(
        best_g["xyz"], best_g["valid"], best_g["nrm"], step_vx=best_g["step_vx"], slim_iters=8, max_solve_verts=16000
    )
    n2_f = _compute_normals(x2_f, v2_f, umb2_full, lo2_full)

    # Upsample full sheet's OWN UV grid cropped to w00 GT 3D bbox
    bb2_b = _find_uv_bbox_for_ref(best_g["xyz"], best_g["valid"], gt2_pts, pad=8)
    x2b_1, n2b_1, v2b_1 = _upsample_grid_to_1vx(best_g["xyz"], best_g["nrm"], best_g["valid"], best_g["step_vx"], *bb2_b, target_step=1.0)
    ev2_bef = _eval_native_reader_v3(
        rv3, dev_rv3, ct2_full, x2b_1, n2b_1, v2b_1, int(best_g["sheet_id"]), sc2_p, sc2_n, sc2_s, gt2_pts, gt2_vals, dist_thresh=6.0
    )
    bb2_a = _find_uv_bbox_for_ref(x2_f, v2_f, gt2_pts, pad=8)
    x2a_1, n2a_1, v2a_1 = _upsample_grid_to_1vx(x2_f, n2_f, v2_f, best_g["step_vx"], *bb2_a, target_step=1.0)
    ev2_aft = _eval_native_reader_v3(
        rv3, dev_rv3, ct2_full, x2a_1, n2a_1, v2a_1, int(best_g["sheet_id"]), sc2_p, sc2_n, sc2_s, gt2_pts, gt2_vals, dist_thresh=6.0
    )
    print(f"  0841_full Before dist: {info2_full['before']} | native RV3 vs 2.4um: {ev2_bef['metrics']}")
    print(f"  0841_full After  dist: {info2_full['after']} | native RV3 vs 2.4um: {ev2_aft['metrics']}")
    results["native_reader_v3_pherc0841_w00"] = {
        "sheet_id": int(best_g["sheet_id"]),
        "winding": int(best_g["winding"]),
        "flatten": info2_full,
        "before_extrinsic_uv": ev2_bef["metrics"],
        "after_slim_uv": ev2_aft["metrics"],
    }

    out_json = ROOT / "benchmarks" / "flatten_v051.json"
    if out_json.exists():
        prev_j = json.loads(out_json.read_text())
        if "four_scroll_non_regression" in prev_j:
            results["four_scroll_non_regression"] = prev_j["four_scroll_non_regression"]
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved metrics: {out_json} ({time.perf_counter() - t_all:.1f}s)")

    # ------------------------------------------------------------------
    # FIGURE 1: Before vs After Papyrus Fibers + Shear Heatmaps + Weave Zooms
    # ------------------------------------------------------------------
    fig_dir = ROOT / "docs" / "figures_v2"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(20.6, 10.6), dpi=150)

    def _plot_ba_row(row: int, title_prefix: str, g_b: dict, g_a: dict, dm_b: dict, dm_a: dict, zoom_box_hw: int = 96):
        img_b = _enhance_fiber(g_b["strip"], g_b["valid"])
        img_a = _enhance_fiber(g_a["strip"], g_a["valid"])
        sh_b = _quad_shear_map(g_b["xyz"], g_b["valid"])
        sh_a = _quad_shear_map(g_a["xyz"], g_a["valid"])

        # Col 0: Before fiber surface
        ax = axes[row, 0]
        ax.imshow(img_b, cmap="gray", vmin=0, vmax=1)
        ax.text(8, 12,
                f"Iso10={dm_b['iso10']*100:.1f}% | Shear med={dm_b['shear_deg_med']:.1f}° (p90={dm_b['shear_deg_p90']:.1f}°)\n"
                f"SymDir={dm_b['sym_dirichlet']:.3f} | Flips={dm_b['flipped_triangles']}",
                color="white", fontsize=7.6, fontweight="bold", va="top",
                bbox=dict(boxstyle="round,pad=0.26", facecolor="#7a2020", alpha=0.90, lw=0))
        ax.set_ylabel(title_prefix, fontsize=10.2, fontweight="bold", labelpad=8)
        if row == 0:
            ax.set_title("1. v0.5.0 Extrinsic UV (Before)\nFlattened Recto Papyrus Fibers", fontsize=10.4, fontweight="bold", pad=8)

        # Col 1: After LSCM+SLIM fiber surface
        ax = axes[row, 1]
        ax.imshow(img_a, cmap="gray", vmin=0, vmax=1)
        ax.text(8, 12,
                f"Iso10={dm_a['iso10']*100:.1f}% | Shear med={dm_a['shear_deg_med']:.2f}° (p90={dm_a['shear_deg_p90']:.1f}°)\n"
                f"SymDir={dm_a['sym_dirichlet']:.4f} | Flips={dm_a['flipped_triangles']}",
                color="white", fontsize=7.6, fontweight="bold", va="top",
                bbox=dict(boxstyle="round,pad=0.26", facecolor="#124e2b", alpha=0.90, lw=0))
        if row == 0:
            ax.set_title("2. v0.5.1 LSCM + SLIM UV (After)\nIntrinsic Flip-Free Flattened Fibers", fontsize=10.4, fontweight="bold", pad=8)

        # Col 2: Shear heatmap Before -> After (side by side split? Better: After weave zoom!)
        # Actually put dense center zoom of Before vs After in Cols 2 & 3 OR split shear map!
        # Let's show Shear Heatmap (Before top half / After bottom? No, put Before|After inset box in Col 2 and After zoomed fibers in Col 3!)
        ax = axes[row, 2]
        # Side-by-side normalized shear maps at identical [0..60°] color scale!
        h_max = max(sh_b.shape[0], sh_a.shape[0])
        pad_b = np.full((h_max, sh_b.shape[1]), np.nan, dtype=np.float32)
        pad_a = np.full((h_max, sh_a.shape[1]), np.nan, dtype=np.float32)
        pad_b[: sh_b.shape[0], :] = sh_b
        pad_a[: sh_a.shape[0], :] = sh_a
        sep = np.full((h_max, 8), np.nan, dtype=np.float32)
        comb = np.concatenate([pad_b, sep, pad_a], axis=1)
        im = ax.imshow(comb, cmap="magma", vmin=0.0, vmax=60.0)
        ax.axvline(sh_b.shape[1] + 4, color="#ffd166", lw=1.4, ls="--")
        ax.text(8, 12, f"Before: {dm_b['shear_deg_med']:.1f}°  |  After: {dm_a['shear_deg_med']:.2f}°",
                color="white", fontsize=7.6, fontweight="bold", va="top",
                bbox=dict(boxstyle="round,pad=0.24", facecolor="#1f2937", alpha=0.88, lw=0))
        cb = fig.colorbar(im, ax=ax, fraction=0.038, pad=0.02)
        cb.set_label("|θ - 90°| (deg)", fontsize=8.0)
        if row == 0:
            ax.set_title("3. Shear Angle Error Map [0–60°]\nLeft: v0.5.0 Extrinsic  |  Right: v0.5.1 LSCM+SLIM", fontsize=10.4, fontweight="bold", pad=8)

        # Col 3: Zoomed fiber weave crop of After (finding densest valid square patch!)
        vm_a = g_a["valid"]
        ha, wa = vm_a.shape
        zw = min(zoom_box_hw, ha - 1, wa - 1)
        best_s, br, bc = -1, 0, 0
        for r_i in range(0, max(1, ha - zw), max(8, zw // 6)):
            for c_i in range(0, max(1, wa - zw), max(8, zw // 6)):
                s_v = int(vm_a[r_i : r_i + zw, c_i : c_i + zw].sum())
                if s_v > best_s:
                    best_s = s_v
                    br, bc = r_i, c_i
        axes[row, 1].add_patch(mpatches.Rectangle((bc, br), zw, zw, fill=False, edgecolor="#ffd166", lw=1.8, ls="--"))
        ax = axes[row, 3]
        ax.imshow(img_a[br : br + zw, bc : bc + zw], cmap="gray", vmin=0, vmax=1)
        ax.text(6, 8, f"Zoom ({zw}×{zw} px, {zw * g_a['step_vx']:.0f} vx²)\nStraight orthogonal weave | bleed={g_a['bleed_frac']*100:.2f}%",
                color="white", fontsize=7.6, fontweight="bold", va="top",
                bbox=dict(boxstyle="round,pad=0.24", facecolor="#124e2b", alpha=0.90, lw=0))
        if row == 0:
            ax.set_title("4. Zoomed v0.5.1 Fiber Weave\n(Dashed Box from Panel 2)", fontsize=10.4, fontweight="bold", pad=8)

    _plot_ba_row(0, f"PHerc1447 Top Sheet\n{area0_cm2:.2f} cm² (w+28, 3.0 vx)", g0_bef, g0_aft, info0["before"], info0["after"], zoom_box_hw=140)
    _plot_ba_row(1, f"PHerc0841 w00\n{results['pherc0841_fiber_sheet']['area_mm2']:.1f} mm² (2.5 vx)", g2_bef, g2_aft, dm2_bef, dm2_aft, zoom_box_hw=90)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "HoloLock v0.5.1 Intrinsic Conformal (LSCM) + Symmetric Dirichlet (SLIM) UV Flattening — Before vs After",
        fontsize=13.2, fontweight="bold", y=0.975,
    )
    fig.subplots_adjust(left=0.045, right=0.982, top=0.885, bottom=0.025, wspace=0.10, hspace=0.15)
    png_ba = fig_dir / "flatten_v051_before_after.png"
    fig.savefig(png_ba, dpi=150)
    plt.close(fig)
    print(f"Saved {png_ba}")

    # ------------------------------------------------------------------
    # FIGURE 2: Native End-to-End Reader-V3 on HoloLock's OWN UV Grids
    # ------------------------------------------------------------------
    fig2, ax2 = plt.subplots(2, 4, figsize=(20.2, 10.0), dpi=150)

    def _largest_cc_bbox(mask: np.ndarray, pad: int = 12) -> tuple[slice, slice]:
        lbl, n_c = nd_label(mask)
        if n_c <= 0:
            return slice(0, mask.shape[0]), slice(0, mask.shape[1])
        sizes = np.bincount(lbl.ravel())[1:]
        best_c = int(np.argmax(sizes)) + 1
        ys, xs = np.nonzero(lbl == best_c)
        r0 = max(0, int(ys.min()) - pad)
        r1 = min(mask.shape[0], int(ys.max()) + pad + 1)
        c0 = max(0, int(xs.min()) - pad)
        c1 = min(mask.shape[1], int(xs.max()) + pad + 1)
        return slice(r0, r1), slice(c0, c1)

    def _plot_rv3_row(row: int, label: str, ev_b: dict, ev_a: dict, ref_label: str, crop_largest: bool = False):
        vmax = max(0.55, float(np.percentile(ev_a["ink_both"][ev_a["valid"]], 99.5)))
        if crop_largest:
            rs, cs = _largest_cc_bbox(ev_a["matched"] if ev_a["matched"].any() else ev_a["valid"], pad=16)
        else:
            rs, cs = slice(None), slice(None)
        # Col 0: Extrinsic UV native Reader-V3
        ax = ax2[row, 0]
        ax.imshow(np.where(ev_b["valid"], np.clip(ev_b["ink_both"], 0, vmax), 0), cmap="magma", vmin=0, vmax=vmax)
        mb = ev_b["metrics"]
        ax.text(8, 12, f"r={mb['corr']:.3f} | AUC={mb['roc_auc']:.3f} | CNR={mb['cnr']:.2f}\nDice={mb['dice_top15']:.3f} | rev drop={mb['contrast_drop_pct']:.1f}% | bleed={mb['bleed_frac']*100:.2f}%",
                color="white", fontsize=7.3, fontweight="bold", va="top",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#7a2020", alpha=0.90, lw=0))
        ax.set_ylabel(label, fontsize=10.0, fontweight="bold", labelpad=8)
        if row == 0:
            ax.set_title("1. v0.5.0 Extrinsic UV → Native Reader-V3\n(Own Grid, Zero Ref Projection)", fontsize=10.2, fontweight="bold", pad=8)

        # Col 1: LSCM+SLIM UV native Reader-V3
        ax = ax2[row, 1]
        img_a = np.where(ev_a["valid"], np.clip(ev_a["ink_both"], 0, vmax), 0)[rs, cs]
        ax.imshow(img_a, cmap="magma", vmin=0, vmax=vmax)
        ma = ev_a["metrics"]
        ax.text(8, 12, f"r={ma['corr']:.3f} | AUC={ma['roc_auc']:.3f} | CNR={ma['cnr']:.2f}\nDice={ma['dice_top15']:.3f} | rev drop={ma['contrast_drop_pct']:.1f}% | bleed={ma['bleed_frac']*100:.2f}%",
                color="white", fontsize=7.3, fontweight="bold", va="top",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#124e2b", alpha=0.90, lw=0))
        if row == 0:
            ax.set_title("2. v0.5.1 LSCM+SLIM UV → Native Reader-V3\n(Own Grid, Zero Ref Projection)", fontsize=10.2, fontweight="bold", pad=8)

        # Col 2: Depth-reversed control (After LSCM+SLIM)
        ax = ax2[row, 2]
        img_rev = np.where(ev_a["valid"], np.clip(ev_a["ink_rev"], 0, vmax), 0)[rs, cs]
        ax.imshow(img_rev, cmap="magma", vmin=0, vmax=vmax)
        ax.text(8, 12, f"REV AUC={ma['rev_auc']:.3f} vs FWD AUC={ma['fwd_auc']:.3f}\nContrast drop={ma['contrast_drop_pct']:.1f}%",
                color="white", fontsize=7.5, fontweight="bold", va="top",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#1f2937", alpha=0.88, lw=0))
        if row == 0:
            ax.set_title("3. Depth-Reversal Control (v0.5.1 UV)\n17-Layer Stack Inverted Along ±n", fontsize=10.2, fontweight="bold", pad=8)

        # Col 3: Post-inference 3D-matched reference in After UV frame
        ax = ax2[row, 3]
        ref_v = np.where(ev_a["matched"], ev_a["ref_map"], 0.0)[rs, cs]
        vmax_r = max(0.55, float(np.percentile(ev_a["ref_map"][ev_a["matched"]], 99.5))) if ev_a["matched"].any() else 1.0
        ax.imshow(np.clip(ref_v, 0, vmax_r), cmap="magma", vmin=0, vmax=vmax_r)
        ax.text(8, 12, f"{ref_label}\nPost-inference 3D match (med d={ma['surf_dist_med_vx']:.2f} vx)",
                color="white", fontsize=7.3, fontweight="bold", va="top",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#1f4e79", alpha=0.90, lw=0))
        if row == 0:
            ax.set_title("4. Independent Reference (Aligned Post-Hoc)\n3D Nearest-Point Eval Only", fontsize=10.2, fontweight="bold", pad=8)

    _plot_rv3_row(0, "PHerc1447 w058\n(sheet 009, 1.0 vx)", ev9_bef, ev9_aft, "Official w058 Reader-V3 Ref", crop_largest=True)
    _plot_rv3_row(1, "PHerc0841 w00\n(full ROI, 1.0 vx)", ev2_bef, ev2_aft, "Independent 2.403 µm Answer Key", crop_largest=False)

    for ax in ax2.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig2.suptitle(
        "Native End-to-End Reader-V3 Directly on HoloLock v0.5.1's Own UV Grids (No Reference-Mesh UV Projection)",
        fontsize=13.0, fontweight="bold", y=0.975,
    )
    fig2.subplots_adjust(left=0.042, right=0.988, top=0.880, bottom=0.025, wspace=0.08, hspace=0.14)
    png_rv3 = fig_dir / "native_reader_v3_v051.png"
    fig2.savefig(png_rv3, dpi=150)
    plt.close(fig2)
    print(f"Saved {png_rv3}")


if __name__ == "__main__":
    main()
