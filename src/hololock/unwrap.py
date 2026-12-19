"""Multi-slab and XY-tiled zero-holonomy scroll unwrapping for HoloLock.

Splits large scroll volumes into overlapping 3D blocks `(Z, Y, X)`, runs HoloLock per block,
reconciles integer winding shifts globally across every adjacent block seam via C++20
`hololock_core` holonomy locking and L1 winding optimization, merges mutually matched
non-colliding sheets across seams, parameterizes continuous sheets at 1:1 isometric spacing,
and exports VC3D `tifxyz`, `ScrollPrize/villa` `spiral-fitting` rays, flattened papyrus-fiber
previews, and `unwrap_report.json`.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from eval.metrics import compute_cycle_holonomy_defect_rate, compute_same_wrap_violations

from . import hololock_core
from .pipeline import run_hololock
from .spiral import export_spiral
from .stage2_holonomy import compute_hodge_curl_residual
from .stage3_mesh import export_grids_to_tifxyz
from .tifxyz_io import validate_tifxyz


def plan_axis_blocks(total: int, block_size: int | None, overlap: int = 96) -> list[tuple[int, int]]:
    """Partition `[0, total)` into overlapping intervals covering the full extent."""
    if total <= 0:
        raise ValueError(f"Axis extent must be positive, got {total}")
    if block_size is None or block_size <= 0 or block_size >= total:
        return [(0, int(total))]
    if overlap < 0 or overlap >= block_size:
        raise ValueError(f"Expected 0 <= overlap < block_size, got overlap={overlap}, block_size={block_size}")
    step = block_size - overlap
    intervals: list[tuple[int, int]] = []
    start = 0
    while start < total:
        end = min(total, start + block_size)
        intervals.append((int(start), int(end)))
        if end >= total:
            break
        start += step
    if len(intervals) >= 2 and (intervals[-1][1] - intervals[-1][0]) < overlap + 32:
        intervals[-2] = (intervals[-2][0], int(total))
        intervals.pop()
    return intervals


def plan_blocks(
    shape_zyx: tuple[int, int, int],
    slab_z: int = 384,
    overlap_z: int = 96,
    tile_xy: int | None = None,
    overlap_xy: int = 96,
) -> dict[str, Any]:
    """Return 3D overlapping blocks and disjoint midpoint ownership boxes."""
    Z, Y, X = (int(v) for v in shape_zyx)
    z_ints = plan_axis_blocks(Z, slab_z, overlap_z)
    y_ints = plan_axis_blocks(Y, tile_xy, overlap_xy)
    x_ints = plan_axis_blocks(X, tile_xy, overlap_xy)

    blocks: list[dict[str, Any]] = []
    coord_to_idx: dict[tuple[int, int, int], int] = {}
    for iz, (z0, z1) in enumerate(z_ints):
        kz0 = z0 if iz == 0 else (z_ints[iz - 1][1] + z0) // 2
        kz1 = z1 if iz == len(z_ints) - 1 else (z1 + z_ints[iz + 1][0]) // 2
        for iy, (y0, y1) in enumerate(y_ints):
            ky0 = y0 if iy == 0 else (y_ints[iy - 1][1] + y0) // 2
            ky1 = y1 if iy == len(y_ints) - 1 else (y1 + y_ints[iy + 1][0]) // 2
            for ix, (x0, x1) in enumerate(x_ints):
                kx0 = x0 if ix == 0 else (x_ints[ix - 1][1] + x0) // 2
                kx1 = x1 if ix == len(x_ints) - 1 else (x1 + x_ints[ix + 1][0]) // 2
                idx = len(blocks)
                coord_to_idx[(iz, iy, ix)] = idx
                blocks.append(
                    {
                        "index": idx,
                        "coord": (iz, iy, ix),
                        "bounds_zyx": (z0, z1, y0, y1, x0, x1),
                        "keep_zyx": (kz0, kz1, ky0, ky1, kx0, kx1),
                    }
                )

    seams: list[tuple[int, int, int, int, int]] = []
    for blk in blocks:
        iz, iy, ix = blk["coord"]
        bi = blk["index"]
        for axis, nxt in ((0, (iz + 1, iy, ix)), (1, (iz, iy + 1, ix)), (2, (iz, iy, ix + 1))):
            bj = coord_to_idx.get(nxt)
            if bj is None:
                continue
            ba = blk["bounds_zyx"]
            bb = blocks[bj]["bounds_zyx"]
            ov_lo = max(ba[2 * axis], bb[2 * axis])
            ov_hi = min(ba[2 * axis + 1], bb[2 * axis + 1])
            if ov_hi > ov_lo:
                seams.append((bi, bj, axis, ov_lo, ov_hi))

    return {
        "grid_shape": (len(z_ints), len(y_ints), len(x_ints)),
        "z_slabs": z_ints,
        "y_tiles": y_ints,
        "x_tiles": x_ints,
        "blocks": blocks,
        "seams": seams,
    }


def verify_spiral_dir(sp_dir: str | Path) -> dict[str, Any]:
    """Verify a `winding_inference_crossings` v1 bundle against canonical SHA-256 checksums."""
    root = Path(sp_dir)
    man = json.loads((root / "manifest.json").read_text())
    expected_fp = man.pop("fingerprint")
    calc_fp = hashlib.sha256(json.dumps(man, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if calc_fp != expected_fp:
        raise ValueError(f"Spiral manifest fingerprint mismatch: {calc_fp} != {expected_fp}")
    n_arrays = 0
    for sh in man["shards"]:
        for name, rec in sh["arrays"].items():
            fp = root / sh["name"] / rec["file"]
            digest = hashlib.sha256(fp.read_bytes()).hexdigest()
            if digest != rec["sha256"]:
                raise ValueError(f"Spiral shard hash mismatch for {name}")
            arr = np.load(fp, allow_pickle=False)
            if list(arr.shape) != rec["shape"] or arr.dtype.str != rec["dtype"]:
                raise ValueError(f"Spiral shard metadata mismatch for {name}")
            n_arrays += 1
    return {
        "ok": True,
        "format_version": int(man["format_version"]),
        "coordinate_order": man["coordinate_order"],
        "num_rays": int(man["num_rays"]),
        "num_crossings": int(man["num_crossings"]),
        "arrays_verified": n_arrays,
        "fingerprint": expected_fp,
    }


def check_no_radial_collision(
    p_a: np.ndarray,
    n_a: np.ndarray,
    p_b: np.ndarray,
    min_d: float = 4.5,
    max_d: float = 24.0,
    max_hits: int = 3,
) -> bool:
    """Return True iff merging component A and B introduces no radially stacked duplicate wrap."""
    if len(p_a) == 0 or len(p_b) == 0:
        return True
    sa = p_a[:: max(1, len(p_a) // 1200)]
    na = n_a[:: max(1, len(p_a) // 1200)]
    sb = p_b[:: max(1, len(p_b) // 2400)]
    dists, nn = cKDTree(sb).query(sa, k=min(8, len(sb)), distance_upper_bound=max_d)
    if dists.ndim == 1:
        dists, nn = dists[:, None], nn[:, None]
    hits = 0
    for i in range(len(sa)):
        fin = np.isfinite(dists[i])
        if not fin.any():
            continue
        diff = sb[nn[i][fin]] - sa[i]
        proj = np.abs(diff @ na[i])
        perp = np.sqrt(np.maximum(0.0, np.sum(diff * diff, axis=1) - proj * proj))
        if np.any((proj >= min_d) & (proj <= max_d) & (perp <= 3.6)):
            hits += 1
            if hits >= max_hits:
                return False
    return True


def _slice_wsm_block(
    wsm: dict[str, Any],
    z0: int,
    z1: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
) -> dict[str, Any]:
    """Slice a dense WSM v3 bundle to `[z0:z1, y0:y1, x0:x1]` without copying unnecessarily."""
    sl = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
    return {
        "prob": wsm["prob"][sl],
        "normal": wsm["normal"][:, z0:z1, y0:y1, x0:x1],
        "phase": wsm["phase"][sl],
        "embedding": wsm["embedding"][:, z0:z1, y0:y1, x0:x1] if wsm.get("embedding") is not None else None,
        "ct": wsm["ct"][sl] if wsm.get("ct") is not None else None,
    }


def audit_stitched_sheets(
    grids: list[dict[str, Any]],
    umb_xy_at_z: np.ndarray,
    lo_xyz: np.ndarray,
    vol_shape_zyx: tuple[int, int, int],
    dz_band: int = 64,
    min_proj_vx: float = 4.0,
    max_proj_vx: float = 28.0,
    perp_tol_vx: float = 3.5,
    normal_cos_min: float = 0.75,
    swap_tol_vx: float = 3.5,
    min_swap_dz_vx: float = 48.0,
    sample_cap_per_sheet: int = 500,
) -> dict[str, Any]:
    """Audit stitched sheets via 3D outward normal-ray projection for duplicate windings and Z-order swaps."""
    Z = int(vol_shape_zyx[0])
    lo_f = np.asarray(lo_xyz, dtype=np.float64)
    umb = np.asarray(umb_xy_at_z, dtype=np.float64)
    if not grids or Z <= 0 or umb.shape != (Z, 2):
        return {
            "ok": True,
            "sheets_audited": len(grids),
            "adjacent_wrap_pairs_checked": 0,
            "duplicate_winding_adjacent_pairs": 0,
            "duplicate_winding_adjacent_rate": 0.0,
            "monotone_outward_pairs": 0,
            "monotone_winding_rate": 1.0,
            "radial_order_pairs_checked": 0,
            "radial_order_swaps": 0,
            "duplicate_winding_examples": [],
            "swapped_sheet_pairs": [],
        }

    sheets: list[tuple[str, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, cKDTree, np.ndarray, np.ndarray]] = []

    for idx, g in enumerate(grids):
        vm = g["valid"]
        if not np.any(vm):
            continue
        loc = np.asarray(g["xyz"], dtype=np.float32)
        if "nrm" in g and g["nrm"].shape == loc.shape:
            n_g = np.asarray(g["nrm"], dtype=np.float32).copy()
        else:
            H, W, _ = loc.shape
            du = np.zeros_like(loc)
            dv = np.zeros_like(loc)
            if W >= 3:
                du[:, 1:-1] = loc[:, 2:] - loc[:, :-2]
            if W >= 2:
                du[:, 0] = loc[:, 1] - loc[:, 0]
                du[:, -1] = loc[:, -1] - loc[:, -2]
            if H >= 3:
                dv[1:-1, :] = loc[2:, :] - loc[:-2, :]
            if H >= 2:
                dv[0, :] = loc[1, :] - loc[0, :]
                dv[-1, :] = loc[-1, :] - loc[-2, :]
            cr = np.cross(du, dv)
            n_g = cr / (np.linalg.norm(cr, axis=-1, keepdims=True) + 1e-9)

        pts = loc[vm].astype(np.float32)
        nrm = n_g[vm].astype(np.float32)
        nlen = np.linalg.norm(nrm, axis=1, keepdims=True)
        good_n = nlen[:, 0] > 1e-6
        if not np.any(good_n):
            continue
        pts = pts[good_n]
        nrm = nrm[good_n] / nlen[good_n]
        # Orient normals radially outward from umbilicus at each vertex's Z slice
        iz = np.clip(np.rint(pts[:, 2]).astype(np.int32), 0, Z - 1)
        dot = (
            nrm[:, 0] * (pts[:, 0] + float(lo_f[0]) - umb[iz, 0])
            + nrm[:, 1] * (pts[:, 1] + float(lo_f[1]) - umb[iz, 1])
        )
        nrm[dot < 0] *= -1.0

        label = str(g.get("name", f"sheet_{int(g.get('sheet_id', idx)):03d}_w{int(g['winding']):+03d}"))
        w_val = int(g["winding"])
        t_step = 4 if len(pts) > 2000 else 1
        t_pts = pts[::t_step]
        t_nrm = nrm[::t_step]
        tr = cKDTree(t_pts)
        bb_lo = t_pts.min(axis=0)
        bb_hi = t_pts.max(axis=0)
        sheets.append((label, w_val, pts, nrm, t_pts, t_nrm, tr, bb_lo, bb_hi))

    if len(sheets) < 2:
        return {
            "ok": True,
            "sheets_audited": len(sheets),
            "adjacent_wrap_pairs_checked": 0,
            "duplicate_winding_adjacent_pairs": 0,
            "duplicate_winding_adjacent_rate": 0.0,
            "monotone_outward_pairs": 0,
            "monotone_winding_rate": 1.0,
            "radial_order_pairs_checked": 0,
            "radial_order_swaps": 0,
            "duplicate_winding_examples": [],
            "swapped_sheet_pairs": [],
        }

    search_r = float(max_proj_vx + 2.0)
    adj_checked = 0
    dup_adj = 0
    mono_out = 0
    dup_pair_counts: dict[tuple[int, int], tuple[int, float, float]] = {}
    pair_zbands: dict[tuple[int, int], dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    perp2_max = perp_tol_vx * perp_tol_vx

    for i, (_, wi, pts, nrm, _, _, _, lo_i, hi_i) in enumerate(sheets):
        step = max(1, len(pts) // max(1, sample_cap_per_sheet))
        ps = pts[::step]
        ns = nrm[::step]
        n_q = len(ps)
        best_out_d = np.full(n_q, 1e9, dtype=np.float64)
        best_out_s = np.full(n_q, -1, dtype=np.int32)
        best_in_d = np.full(n_q, 1e9, dtype=np.float64)
        best_in_s = np.full(n_q, -1, dtype=np.int32)

        for j, (_, _, _, _, t_pts_j, t_nrm_j, tr_j, lo_j, hi_j) in enumerate(sheets):
            if j == i:
                continue
            if np.any(hi_j + search_r < lo_i) or np.any(hi_i + search_r < lo_j):
                continue
            dists, nn = tr_j.query(ps, k=1, distance_upper_bound=search_r)
            fin = np.isfinite(dists)
            if not np.any(fin):
                continue
            iq = np.nonzero(fin)[0]
            ij = nn[iq]
            ncos = np.sum(ns[iq] * t_nrm_j[ij], axis=1)
            ok_n = ncos >= normal_cos_min
            if not np.any(ok_n):
                continue
            iq = iq[ok_n]
            ij = ij[ok_n]
            diff = t_pts_j[ij] - ps[iq]
            proj = np.sum(diff * ns[iq], axis=1)
            perp2 = np.sum(diff * diff, axis=1) - proj * proj
            ok_p = perp2 <= perp2_max
            if not np.any(ok_p):
                continue
            iq = iq[ok_p]
            proj = proj[ok_p]

            out_m = (proj >= min_proj_vx) & (proj <= max_proj_vx)
            if np.any(out_m):
                qi = iq[out_m]
                pi = proj[out_m]
                upd = pi < best_out_d[qi]
                if np.any(upd):
                    qu = qi[upd]
                    best_out_d[qu] = pi[upd]
                    best_out_s[qu] = j
            in_m = (proj <= -min_proj_vx) & (proj >= -max_proj_vx)
            if np.any(in_m):
                qi = iq[in_m]
                pi = -proj[in_m]
                upd = pi < best_in_d[qi]
                if np.any(upd):
                    qu = qi[upd]
                    best_in_d[qu] = pi[upd]
                    best_in_s[qu] = j

        z_bands = np.floor(ps[:, 2] / float(dz_band)).astype(np.int32)
        for q in range(n_q):
            zb = int(z_bands[q])
            sb = int(best_out_s[q])
            if sb >= 0:
                adj_checked += 1
                wb = sheets[sb][1]
                d_out = float(best_out_d[q])
                if wb == wi:
                    dup_adj += 1
                    pkey = (i, sb)
                    prev = dup_pair_counts.get(pkey)
                    if prev is None:
                        dup_pair_counts[pkey] = (1, float(ps[q, 2]), d_out)
                    else:
                        dup_pair_counts[pkey] = (prev[0] + 1, prev[1], prev[2])
                elif wb > wi:
                    mono_out += 1
                key = (i, sb) if i < sb else (sb, i)
                sproj = d_out if i < sb else -d_out
                pair_zbands[key][zb].append(sproj)
            sb_in = int(best_in_s[q])
            if sb_in >= 0:
                d_in = float(best_in_d[q])
                key = (i, sb_in) if i < sb_in else (sb_in, i)
                sproj = -d_in if i < sb_in else d_in
                pair_zbands[key][zb].append(sproj)

    dup_examples: list[dict[str, Any]] = []
    for (sa, sb), (cnt, z_ex, dr_ex) in sorted(dup_pair_counts.items(), key=lambda t: -t[1][0])[:20]:
        dup_examples.append(
            {
                "sheet_a": sheets[sa][0],
                "sheet_b": sheets[sb][0],
                "winding": sheets[sa][1],
                "ray_count": int(cnt),
                "z_example": round(z_ex, 1),
                "dr_vx": round(dr_ex, 2),
            }
        )

    order_checked = 0
    swaps = 0
    swap_examples: list[dict[str, Any]] = []
    for (sa, sb), zb_map in pair_zbands.items():
        strong_bands: list[tuple[int, int, float, int]] = []
        for zb, projs in zb_map.items():
            if len(projs) < 5:
                continue
            arr = np.asarray(projs, dtype=np.float64)
            med_p = float(np.median(arr))
            if abs(med_p) < swap_tol_vx:
                continue
            sgn = 1 if med_p > 0.0 else -1
            agree = float(np.mean((arr > 0.0) if sgn > 0 else (arr < 0.0)))
            if agree >= 0.80:
                strong_bands.append((zb, sgn, med_p, len(projs)))
        if len(strong_bands) < 2:
            continue
        strong_bands.sort(key=lambda t: t[0])
        order_checked += 1
        pos_b = [b for b in strong_bands if b[1] > 0]
        neg_b = [b for b in strong_bands if b[1] < 0]
        if not pos_b or not neg_b:
            continue
        best_sep = None
        for bp in pos_b:
            for bn in neg_b:
                dz_sep = abs(bp[0] - bn[0]) * float(dz_band)
                if dz_sep >= min_swap_dz_vx:
                    if best_sep is None or dz_sep > best_sep[0]:
                        best_sep = (dz_sep, bp, bn)
        if best_sep is not None:
            swaps += 1
            _, bp, bn = best_sep
            if len(swap_examples) < 20:
                swap_examples.append(
                    {
                        "sheet_a": sheets[sa][0],
                        "sheet_b": sheets[sb][0],
                        "w_a": sheets[sa][1],
                        "w_b": sheets[sb][1],
                        "z_pos_band": round((bp[0] + 0.5) * float(dz_band), 1),
                        "proj_pos_med_vx": round(bp[2], 2),
                        "rays_pos": int(bp[3]),
                        "z_neg_band": round((bn[0] + 0.5) * float(dz_band), 1),
                        "proj_neg_med_vx": round(bn[2], 2),
                        "rays_neg": int(bn[3]),
                    }
                )

    return {
        "ok": bool(swaps == 0 and dup_adj == 0),
        "sheets_audited": len(sheets),
        "adjacent_wrap_pairs_checked": int(adj_checked),
        "duplicate_winding_adjacent_pairs": int(dup_adj),
        "duplicate_winding_adjacent_rate": round(float(dup_adj / adj_checked), 5) if adj_checked else 0.0,
        "monotone_outward_pairs": int(mono_out),
        "monotone_winding_rate": round(float(mono_out / adj_checked), 5) if adj_checked else 1.0,
        "radial_order_pairs_checked": int(order_checked),
        "radial_order_swaps": int(swaps),
        "duplicate_winding_examples": dup_examples,
        "swapped_sheet_pairs": swap_examples,
    }


def _canonical_svd_axes(centered: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic PCA tangent projection with canonical axis signs."""
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    v0 = vt[0].copy()
    v1 = vt[1].copy()
    if v0[int(np.argmax(np.abs(v0)))] < 0:
        v0 = -v0
    if v1[int(np.argmax(np.abs(v1)))] < 0:
        v1 = -v1
    return v0, v1


def parameterize_sheet_isometric(
    s_pos: np.ndarray,
    s_nrm: np.ndarray,
    umb_xy_at_z: np.ndarray,
    lo_xyz: np.ndarray,
    step_vx: float = 3.0,
    max_grid_w: int = 1024,
    max_grid_h: int = 1024,
) -> dict[str, Any] | None:
    """True 1:1 isometric `(arc_theta, arc_z)` sheet parameterization with median-step calibration."""
    if len(s_pos) < 16:
        return None
    iz = np.clip(np.rint(s_pos[:, 2]).astype(np.int32), 0, len(umb_xy_at_z) - 1)
    gx = s_pos[:, 0] + float(lo_xyz[0]) - umb_xy_at_z[iz, 0]
    gy = s_pos[:, 1] + float(lo_xyz[1]) - umb_xy_at_z[iz, 1]
    r = np.hypot(gx, gy)
    th = np.arctan2(gy, gx)
    th0 = float(np.angle(np.mean(np.exp(1j * th))))
    th_u = np.angle(np.exp(1j * (th - th0)))
    r_med = float(np.median(r))

    # Arc-length along scroll azimuth
    order = np.argsort(th_u)
    th_s, r_s = th_u[order], r[order]
    n_bins = max(12, min(128, int((th_u.max() - th_u.min()) * r_med / (step_vx * 2.0)) + 1))
    edges = np.linspace(th_u.min() - 1e-6, th_u.max() + 1e-6, n_bins + 1)
    bin_r = np.full(n_bins, r_med, dtype=np.float64)
    has_b = np.zeros(n_bins, dtype=bool)
    for b in range(n_bins):
        mb = (th_s >= edges[b]) & (th_s < edges[b + 1])
        if mb.any():
            bin_r[b] = float(np.median(r_s[mb]))
            has_b[b] = True
    if has_b.any() and not has_b.all():
        bc = 0.5 * (edges[:-1] + edges[1:])
        bin_r = np.interp(bc, bc[has_b], bin_r[has_b])
    if n_bins >= 3:
        bin_r = ndimage.gaussian_filter1d(bin_r, sigma=2.5, mode="nearest")
    dth = np.diff(edges)
    r_nodes = np.interp(edges, 0.5 * (edges[:-1] + edges[1:]), bin_r)
    arc_base = np.maximum(0.5 * (r_nodes[:-1] + r_nodes[1:]) * dth, 1e-6)
    dr = np.clip(np.diff(r_nodes), -0.65 * arc_base, 0.65 * arc_base)
    cum_s = np.concatenate([[0.0], np.cumsum(np.sqrt(arc_base * arc_base + dr * dr))])
    u_phys = np.interp(th_u, edges, cum_s)

    # Arc-length along Z accounting for radial tilt and azimuthal twist
    z_f = s_pos[:, 2].astype(np.float64)
    z_bins = max(12, min(128, int((z_f.max() - z_f.min()) / (step_vx * 4.0)) + 1))
    z_edges = np.linspace(z_f.min() - 1e-6, z_f.max() + 1e-6, z_bins + 1)
    zr_bin = np.full(z_bins, r_med, dtype=np.float64)
    zt_bin = np.zeros(z_bins, dtype=np.float64)
    zhas = np.zeros(z_bins, dtype=bool)
    for b in range(z_bins):
        mb = (z_f >= z_edges[b]) & (z_f < z_edges[b + 1])
        if mb.any():
            zr_bin[b] = float(np.median(r[mb]))
            zt_bin[b] = float(np.median(th_u[mb]))
            zhas[b] = True
    if zhas.any() and not zhas.all():
        zbc = 0.5 * (z_edges[:-1] + z_edges[1:])
        zr_bin = np.interp(zbc, zbc[zhas], zr_bin[zhas])
        zt_bin = np.interp(zbc, zbc[zhas], zt_bin[zhas])
    if z_bins >= 3:
        zr_bin = ndimage.gaussian_filter1d(zr_bin, sigma=2.0, mode="nearest")
        zt_bin = ndimage.gaussian_filter1d(zt_bin, sigma=2.0, mode="nearest")
    dz_e = np.diff(z_edges)
    zbc = 0.5 * (z_edges[:-1] + z_edges[1:])
    zr_nodes = np.interp(z_edges, zbc, zr_bin)
    zt_nodes = np.interp(z_edges, zbc, zt_bin)
    dr_z = np.diff(zr_nodes)
    dt_z = 0.5 * (zr_nodes[:-1] + zr_nodes[1:]) * np.diff(zt_nodes)
    ds_z = np.sqrt(dz_e * dz_e + dr_z * dr_z + dt_z * dt_z)
    cum_v = np.concatenate([[0.0], np.cumsum(ds_z)])
    v_phys = np.interp(z_f, z_edges, cum_v)

    u_min, u_max = float(u_phys.min()), float(u_phys.max())
    v_min, v_max = float(v_phys.min()), float(v_phys.max())
    W = int(math.ceil((u_max - u_min) / step_vx)) + 1
    H = int(math.ceil((v_max - v_min) / step_vx)) + 1
    if W < 2 or H < 2 or W > max_grid_w or H > max_grid_h:
        centered = (s_pos - s_pos.mean(axis=0)).astype(np.float64)
        v0, v1 = _canonical_svd_axes(centered)
        u_phys = centered @ v0
        v_phys = centered @ v1
        u_min, u_max = float(u_phys.min()), float(u_phys.max())
        v_min, v_max = float(v_phys.min()), float(v_phys.max())
        W = min(max_grid_w, max(2, int(math.ceil((u_max - u_min) / step_vx)) + 1))
        H = min(max_grid_h, max(2, int(math.ceil((v_max - v_min) / step_vx)) + 1))

    def _sample_grid(u_arr: np.ndarray, v_arr: np.ndarray, w_n: int, h_n: int):
        tree_uv = cKDTree(np.stack([u_arr, v_arr], axis=1))
        gu = float(u_arr.min()) + np.arange(w_n, dtype=np.float64) * step_vx
        gv = float(v_arr.min()) + np.arange(h_n, dtype=np.float64) * step_vx
        uu, vv = np.meshgrid(gu, gv)
        q_uv = np.stack([uu.ravel(), vv.ravel()], axis=1)
        k_nn = min(6, len(s_pos))
        dists, idxs = tree_uv.query(q_uv, k=k_nn, distance_upper_bound=max(step_vx * 2.3, 7.2))
        if k_nn == 1:
            dists, idxs = dists[:, None], idxs[:, None]
        vf = np.isfinite(dists[:, 0])
        xf = np.full((len(q_uv), 3), -1.0, dtype=np.float32)
        nf = np.zeros((len(q_uv), 3), dtype=np.float32)
        if vf.any():
            iv = np.nonzero(vf)[0]
            dv_q, jv_q = dists[iv], idxs[iv]
            fin = np.isfinite(dv_q)
            sig = max(step_vx * 1.1, 3.0)
            wt = np.where(fin, np.exp(-0.5 * (np.where(fin, dv_q, 0.0) / sig) ** 2), 0.0)
            wsum = wt.sum(axis=1, keepdims=True) + 1e-9
            j_safe = np.where(fin, jv_q, 0)
            xf[iv] = np.sum(wt[..., None] * s_pos[j_safe], axis=1) / wsum
            navg = np.sum(wt[..., None] * s_nrm[j_safe], axis=1) / wsum
            navg /= np.linalg.norm(navg, axis=1, keepdims=True) + 1e-9
            nf[iv] = navg
        return xf.reshape(h_n, w_n, 3), nf.reshape(h_n, w_n, 3), vf.reshape(h_n, w_n)

    xyz_g, nrm_g, val_g = _sample_grid(u_phys, v_phys, W, H)
    vu = val_g[:, :-1] & val_g[:, 1:]
    vv = val_g[:-1, :] & val_g[1:, :]
    su = float(np.median(np.linalg.norm(xyz_g[:, 1:][vu] - xyz_g[:, :-1][vu], axis=-1)) / step_vx) if vu.sum() >= 8 else 1.0
    sv = float(np.median(np.linalg.norm(xyz_g[1:, :][vv] - xyz_g[:-1, :][vv], axis=-1)) / step_vx) if vv.sum() >= 8 else 1.0
    su = float(np.clip(su, 0.65, 2.2))
    sv = float(np.clip(sv, 0.65, 2.2))
    if abs(su - 1.0) > 0.05 or abs(sv - 1.0) > 0.05:
        u2 = u_phys * su
        v2 = v_phys * sv
        w2 = min(max_grid_w, max(2, int(math.ceil((float(u2.max()) - float(u2.min())) / step_vx)) + 1))
        h2 = min(max_grid_h, max(2, int(math.ceil((float(v2.max()) - float(v2.min())) / step_vx)) + 1))
        xyz_g, nrm_g, val_g = _sample_grid(u2, v2, w2, h2)
    return {"xyz": xyz_g, "nrm": nrm_g, "valid": val_g, "step_vx": float(step_vx)}


def relax_sheet_isometric(
    g: dict[str, Any],
    vol_shape_zyx: tuple[int, int, int],
    dev: Any | None = None,
    iters: int = 80,
) -> None:
    """In-place tangential isometric relaxation preserving normal sheet positions."""
    vm = g["valid"]
    if iters <= 0 or int(vm.sum()) < 24:
        return
    Z, Y, X = vol_shape_zyx
    H, W = vm.shape
    step_target = float(g["step_vx"])
    p_grid = g["xyz"]
    n_grid = g["nrm"]
    imap = np.full((H, W), -1, dtype=np.int32)
    pts_v = p_grid[vm].astype(np.float32)
    nrm_v = n_grid[vm].astype(np.float32)
    imap[vm] = np.arange(len(pts_v), dtype=np.int32)
    eu_l, ev_l = [], []
    hu = vm[:, :-1] & vm[:, 1:]
    if hu.any():
        eu_l.append(imap[:, :-1][hu])
        ev_l.append(imap[:, 1:][hu])
    vv = vm[:-1, :] & vm[1:, :]
    if vv.any():
        eu_l.append(imap[:-1, :][vv])
        ev_l.append(imap[1:, :][vv])
    if not eu_l:
        return
    ea_np = np.concatenate(eu_l).astype(np.int64)
    eb_np = np.concatenate(ev_l).astype(np.int64)
    n_nodes = len(pts_v)
    use_numpy_fast = n_nodes < 6000
    if not use_numpy_fast:
        try:
            import torch
        except ImportError:
            use_numpy_fast = True
    if use_numpy_fast:
        p_cur = pts_v.copy()
        deg = np.zeros((n_nodes, 1), dtype=np.float32)
        np.add.at(deg[:, 0], ea_np, 1.0)
        np.add.at(deg[:, 0], eb_np, 1.0)
        deg = np.maximum(deg, 1.0)
        n_np_it = min(iters, 40)
        for _ in range(n_np_it):
            diff = p_cur[eb_np] - p_cur[ea_np]
            dist = np.linalg.norm(diff, axis=1, keepdims=True) + 1e-6
            corr = 0.25 * (dist - step_target) * (diff / dist)
            grad = np.zeros_like(p_cur)
            np.add.at(grad, ea_np, corr)
            np.add.at(grad, eb_np, -corr)
            grad /= deg
            grad -= np.sum(grad * nrm_v, axis=1, keepdims=True) * nrm_v
            p_cur += grad
        p_rel = np.clip(p_cur, [1.0, 1.0, 1.0], [X - 2.0, Y - 2.0, Z - 2.0]).astype(np.float32)
        g["xyz"][vm] = p_rel
        return
    if dev is None:
        dev = torch.device("cpu")
    ea_g = torch.from_numpy(ea_np).to(dev)
    eb_g = torch.from_numpy(eb_np).to(dev)
    p0_g = torch.from_numpy(pts_v).to(dev)
    n_g = torch.from_numpy(nrm_v).to(dev)
    p_var = p0_g.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([p_var], lr=0.35)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=0.03)
    for _ in range(iters):
        opt.zero_grad()
        el = torch.norm(p_var[eb_g] - p_var[ea_g], dim=1)
        e_len = torch.mean((el - step_target) ** 2)
        disp = p_var - p0_g
        dn = torch.sum(disp * n_g, dim=1)
        e_nrm = torch.mean(dn * dn)
        e_anc = torch.mean(torch.sum(disp * disp, dim=1))
        loss = 10.0 * e_len + 16.0 * e_nrm + 0.005 * e_anc
        loss.backward()
        opt.step()
        sched.step()
    p_rel = p_var.detach().to("cpu").numpy()
    p_rel = np.clip(p_rel, [1.0, 1.0, 1.0], [X - 2.0, Y - 2.0, Z - 2.0]).astype(np.float32)
    g["xyz"][vm] = p_rel


def _render_top_grids_against_scene(
    ct_or_fetch: np.ndarray | Callable[[int, int, int, int, int, int], np.ndarray],
    vol_shape_zyx: tuple[int, int, int],
    target_grids: list[dict[str, Any]],
    scene_pos: np.ndarray,
    scene_nrm: np.ndarray,
    scene_sid: np.ndarray,
    half_slab_vx: float = 5.0,
    n_samples: int = 9,
    voronoi_alpha: float = 0.45,
) -> float:
    """Voronoi-clamped slab render for `target_grids` checking clearances against ALL active scene surfels."""
    if not target_grids:
        return 0.0
    Z, Y, X = vol_shape_zyx
    rel_u = np.linspace(-1.0, 1.0, n_samples, dtype=np.float32) if n_samples > 1 else np.zeros(1, np.float32)
    w_s = np.exp(-0.5 * (rel_u / 0.55) ** 2).astype(np.float32)
    w_s /= w_s.sum()

    scene_tree = cKDTree(scene_pos) if len(scene_pos) else None
    bleeds: list[float] = []
    for g in target_grids:
        vm = g["valid"]
        n_v = int(vm.sum())
        if n_v == 0:
            g["strip"] = np.zeros(vm.shape, dtype=np.float32)
            g["bleed_frac"] = 0.0
            continue
        pts_v = g["xyz"][vm].astype(np.float32)
        nrm_v = g["nrm"][vm].astype(np.float32)
        sid_v = np.full(n_v, int(g["sheet_id"]), dtype=np.int32)

        if scene_tree is not None:
            k_q = min(20, len(scene_pos))
            idxs_sc = scene_tree.query(pts_v, k=k_q, distance_upper_bound=26.0, workers=4)[1]
            if k_q == 1:
                idxs_sc = idxs_sc[:, None]
            # Append queried target vertices in front so mesh_clearances indexes cleanly into a combined buffer
            n_sc = len(scene_pos)
            # Filter down to unique referenced scene nodes for minimal per-sheet memory
            valid_sc = idxs_sc < n_sc
            uniq_sc, inv_sc = np.unique(idxs_sc[valid_sc], return_inverse=True)
            comb_pos = np.concatenate([pts_v, scene_pos[uniq_sc]], axis=0).astype(np.float32)
            comb_nrm = np.concatenate([nrm_v, scene_nrm[uniq_sc]], axis=0).astype(np.float32)
            comb_sid = np.concatenate([sid_v, scene_sid[uniq_sc]], axis=0).astype(np.int32)
            remapped = np.full((n_v, k_q), len(comb_pos), dtype=np.int64)
            remapped[valid_sc] = n_v + inv_sc
            # Pad rows for scene nodes (never queried since we slice [:n_v])
            full_idx = np.full((len(comb_pos), k_q), len(comb_pos), dtype=np.int64)
            full_idx[:n_v] = remapped
            bounds = hololock_core.mesh_clearances(
                comb_pos, comb_nrm, comb_sid, full_idx, half_slab_vx, True
            )[:n_v]
        else:
            bounds = np.full((n_v, 4), 26.0, dtype=np.float32)

        d_in, d_out, safe_in, safe_out = bounds.T
        lo_t = np.minimum(half_slab_vx, voronoi_alpha * safe_in)
        hi_t = np.minimum(half_slab_vx, voronoi_alpha * safe_out)
        t_mat = rel_u[None, :] * np.where(rel_u[None, :] < 0, lo_t[:, None], hi_t[:, None])
        bleed = (t_mat < -0.5 * d_in[:, None]) | (t_mat > 0.5 * d_out[:, None])

        if callable(ct_or_fetch):
            pad = int(math.ceil(half_slab_vx)) + 3
            x0 = max(0, int(np.floor(pts_v[:, 0].min())) - pad)
            x1 = min(X, int(np.ceil(pts_v[:, 0].max())) + pad + 1)
            y0 = max(0, int(np.floor(pts_v[:, 1].min())) - pad)
            y1 = min(Y, int(np.ceil(pts_v[:, 1].max())) + pad + 1)
            z0 = max(0, int(np.floor(pts_v[:, 2].min())) - pad)
            z1 = min(Z, int(np.ceil(pts_v[:, 2].max())) + pad + 1)
            ct_sub = ct_or_fetch(z0, z1, y0, y1, x0, x1).astype(np.float32, copy=False)
            pts_loc = pts_v - np.array([x0, y0, z0], dtype=np.float32)
            stack = hololock_core.sample_rays(ct_sub, pts_loc, nrm_v, t_mat)
        else:
            ct_f = ct_or_fetch.astype(np.float32, copy=False)
            stack = hololock_core.sample_rays(ct_f, pts_v, nrm_v, t_mat)

        face = 0.55 * (stack @ w_s) + 0.45 * np.percentile(stack, 75, axis=1)
        strip = np.zeros(vm.shape, dtype=np.float32)
        strip[vm] = face
        g["strip"] = strip
        g["bleed_frac"] = float(bleed.mean())
        g["slab_half_width_med"] = float(np.median(0.5 * (lo_t + hi_t)))
        bleeds.append(g["bleed_frac"])
    return float(np.mean(bleeds)) if bleeds else 0.0


def _save_fiber_previews(grids: list[dict[str, Any]], out_dir: Path, max_fibers: int = 8) -> list[str]:
    """Save contrast-stretched previews of the largest stitched recto papyrus sheets."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        plt = None
        import tifffile

    fib_dir = out_dir / "fibers"
    fib_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for idx, g in enumerate(grids[:max_fibers]):
        if "strip" not in g:
            continue
        vm = g["valid"]
        if not vm.any():
            continue
        st = g["strip"]
        lo, hi = np.percentile(st[vm], [2, 98])
        if hi <= lo + 1e-6:
            hi = lo + 1.0
        img = np.clip((st - lo) / (hi - lo), 0.0, 1.0)
        img = np.where(vm, img, 0.0)
        stem = f"sheet_{idx:03d}_w{int(g['winding']):+03d}_{g.get('area_cm2', 0.0):.2f}cm2"
        if plt is not None:
            out_p = fib_dir / f"{stem}.png"
            plt.imsave(out_p, img, cmap="gray", vmin=0.0, vmax=1.0)
        else:
            out_p = fib_dir / f"{stem}.tif"
            tifffile.imwrite(out_p, (img * 255.0).round().astype(np.uint8))
        saved.append(str(out_p))
    return saved


def unwrap_volume(
    *,
    scroll: str,
    shape_zyx: tuple[int, int, int],
    umb_xy_at_z: np.ndarray,
    lo_xyz: np.ndarray,
    voxel_um: float,
    out_dir: str | Path,
    ct: np.ndarray | None = None,
    m7: np.ndarray | None = None,
    wsm: dict[str, Any] | None = None,
    fetch_block: Callable[[int, int, int, int, int, int], tuple[np.ndarray, np.ndarray]] | None = None,
    fetch_wsm_block: Callable[[int, int, int, int, int, int], dict[str, Any]] | None = None,
    fetch_ct: Callable[[int, int, int, int, int, int], np.ndarray] | None = None,
    prob_thresh: float | None = None,
    slab_z: int = 384,
    overlap_z: int = 96,
    tile_xy: int | None = None,
    overlap_xy: int = 96,
    cell_stride: int = 6,
    mesh_step_vx: float = 3.0,
    min_sheet_surfels: int = 25,
    max_grids: int = 1200,
    max_export: int = 40,
    relax_iters: int = 64,
    half_slab_vx: float = 5.0,
    use_mps: bool = True,
    use_ct_bridge: bool = True,
    use_defrag: bool = True,
    do_export_spiral: bool = False,
    do_render_fibers: bool = False,
    flatten_method: str = "lscm_slim",
    slim_iters: int = 8,
    max_solve_verts: int = 16000,
    reserved_z_min: int | None = None,
    prize_allowed: bool | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run multi-slab and optional XY-tiled HoloLock unwrapping with global zero-holonomy stitching."""
    has_m7 = (ct is not None and m7 is not None) or (fetch_block is not None)
    has_wsm = (wsm is not None) or (fetch_wsm_block is not None)
    if has_m7 == has_wsm:
        raise ValueError("Provide either (ct, m7)/fetch_block OR wsm/fetch_wsm_block (not both)")
    mode = "wsm" if has_wsm else "m7"
    p_thresh = float(prob_thresh if prob_thresh is not None else (0.5 if mode == "wsm" else 0.24))
    if voxel_um <= 0 or not np.isfinite(voxel_um):
        raise ValueError(f"Expected positive finite voxel_um, got {voxel_um}")
    if mesh_step_vx <= 0 or cell_stride < 1 or half_slab_vx <= 0:
        raise ValueError("Invalid mesh_step_vx, cell_stride, or half_slab_vx")

    Z, Y, X = (int(v) for v in shape_zyx)
    lo_f = np.asarray(lo_xyz, dtype=np.float32)
    umb = np.asarray(umb_xy_at_z, dtype=np.float64)
    if umb.shape != (Z, 2) or lo_f.shape != (3,):
        raise ValueError(f"Expected umb ({Z}, 2) and lo_xyz (3,), got {umb.shape} and {lo_f.shape}")
    if reserved_z_min is not None and int(lo_f[2]) + Z >= int(reserved_z_min):
        raise ValueError(f"Volume z_hi={int(lo_f[2]) + Z} violates reserved_z_min={reserved_z_min}")

    out_p = Path(out_dir)
    if do_export_spiral and (out_p / "winding_inference").exists():
        raise FileExistsError(f"Spiral output already exists: {out_p / 'winding_inference'}")
    out_p.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    plan = plan_blocks((Z, Y, X), slab_z=slab_z, overlap_z=overlap_z, tile_xy=tile_xy, overlap_xy=overlap_xy)
    blocks = plan["blocks"]
    seams = plan["seams"]
    if verbose:
        print(
            f"[UNWRAP] {scroll} (mode={mode}): shape={(Z, Y, X)} ({voxel_um:.3f} um) -> "
            f"grid={plan['grid_shape']} ({len(blocks)} blocks, {len(seams)} seams)"
        )

    block_nodes: list[dict[str, Any]] = []
    block_edges: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for blk in blocks:
        bi = blk["index"]
        z0, z1, y0, y1, x0, x1 = blk["bounds_zyx"]
        blk_lo = np.array([lo_f[0] + x0, lo_f[1] + y0, lo_f[2] + z0], dtype=np.float32)
        if mode == "wsm":
            if fetch_wsm_block is not None:
                wsm_b = fetch_wsm_block(z0, z1, y0, y1, x0, x1)
            else:
                assert wsm is not None
                wsm_b = _slice_wsm_block(wsm, z0, z1, y0, y1, x0, x1)
            res = run_hololock(
                scroll=f"{scroll}_b{bi}",
                ct=None,
                m7=None,
                wsm=wsm_b,
                prob_thresh=p_thresh,
                umb_xy_at_z=umb[z0:z1],
                lo_xyz=blk_lo,
                cell_stride=cell_stride,
                mesh_step_vx=mesh_step_vx,
                use_coupled_opt=False,
                use_adaptive_slab=False,
                use_mps=use_mps,
                use_ct_bridge=False,
                use_defrag=False,
                use_intrinsic_flatten=False,
            )
        else:
            if fetch_block is not None:
                ct_b, m7_b = fetch_block(z0, z1, y0, y1, x0, x1)
            else:
                assert ct is not None and m7 is not None
                ct_b = ct[z0:z1, y0:y1, x0:x1]
                m7_b = m7[z0:z1, y0:y1, x0:x1]
            res = run_hololock(
                scroll=f"{scroll}_b{bi}",
                ct=ct_b,
                m7=m7_b,
                prob_thresh=p_thresh,
                umb_xy_at_z=umb[z0:z1],
                lo_xyz=blk_lo,
                cell_stride=cell_stride,
                mesh_step_vx=mesh_step_vx,
                use_coupled_opt=False,
                use_adaptive_slab=False,
                use_mps=use_mps,
                use_ct_bridge=use_ct_bridge,
                use_defrag=use_defrag,
                use_intrinsic_flatten=False,
            )
        pos_v = res.pos.copy()
        pos_v[:, 0] += float(x0)
        pos_v[:, 1] += float(y0)
        pos_v[:, 2] += float(z0)
        act = res.sheet_id >= 0
        block_nodes.append(
            {
                "bounds_zyx": blk["bounds_zyx"],
                "keep_zyx": blk["keep_zyx"],
                "pos": pos_v,
                "normal": res.normal,
                "sheet_id": res.sheet_id,
                "winding": res.winding,
                "act": act,
            }
        )
        block_edges.append((res.edge_u, res.edge_v, res.edge_k, res.edge_kind))
        if verbose:
            print(
                f"  block {bi + 1}/{len(blocks)} z=[{z0}:{z1}] y=[{y0}:{y1}] x=[{x0}:{x1}]: "
                f"{int(act.sum()):,} active surfels, {len(res.grids)} sheets in {res.runtime_s:.2f}s",
                flush=True,
            )

    # Index global sheet IDs: (block_idx, local_sheet_id) -> gid
    sheet_map: dict[tuple[int, int], int] = {}
    sheet_local_w: list[int] = []
    sheet_sizes: list[int] = []
    sheet_block: list[int] = []
    sheet_pts_cache: dict[int, np.ndarray] = {}
    sheet_nrm_cache: dict[int, np.ndarray] = {}
    for bi, bn in enumerate(block_nodes):
        act = bn["act"]
        if not act.any():
            continue
        s_act = bn["sheet_id"][act]
        w_act = bn["winding"][act]
        p_act = bn["pos"][act]
        n_act = bn["normal"][act]
        for lsid in sorted(int(v) for v in np.unique(s_act)):
            ms = s_act == lsid
            gid = len(sheet_map)
            sheet_map[(bi, lsid)] = gid
            vals, cnts = np.unique(w_act[ms], return_counts=True)
            sheet_local_w.append(int(vals[np.argmax(cnts)]))
            sheet_sizes.append(int(ms.sum()))
            sheet_block.append(bi)
            sheet_pts_cache[gid] = p_act[ms]
            sheet_nrm_cache[gid] = n_act[ms]
    n_sheets_all = len(sheet_map)

    # Match surfels across every overlapping 3D seam (axis 0=Z, 1=Y, 2=X)
    seam_votes_by_pair: dict[tuple[int, int], list[tuple[int, int, int, float, float, float]]] = {}
    seam_votes_all: list[tuple[int, int, int, float, float, float]] = []
    seam_residuals_vx: list[float] = []
    per_seam: list[dict[str, Any]] = []
    seam_overlap_boxes: dict[tuple[int, int], tuple[int, int, int, int, int, int]] = {}
    axis_names = ("z", "y", "x")
    pos_col_for_axis = {0: 2, 1: 1, 2: 0}

    for bi, bj, axis, ov_lo, ov_hi in seams:
        sa, sb = block_nodes[bi], block_nodes[bj]
        ba, bb = sa["bounds_zyx"], sb["bounds_zyx"]
        y_lo, y_hi = max(ba[2], bb[2]), min(ba[3], bb[3])
        x_lo, x_hi = max(ba[4], bb[4]), min(ba[5], bb[5])
        z_lo, z_hi = max(ba[0], bb[0]), min(ba[1], bb[1])
        seam_overlap_boxes[(bi, bj)] = (z_lo, z_hi, y_lo, y_hi, x_lo, x_hi)

        def _ov_mask(sn: dict[str, Any]) -> np.ndarray:
            p = sn["pos"]
            m = sn["act"] & (p[:, 2] >= z_lo) & (p[:, 2] < z_hi) & (p[:, 1] >= y_lo) & (p[:, 1] < y_hi) & (p[:, 0] >= x_lo) & (p[:, 0] < x_hi)
            col = pos_col_for_axis[axis]
            if ov_hi - ov_lo > 8:
                m &= (p[:, col] >= ov_lo + 2) & (p[:, col] <= ov_hi - 2)
            return m

        ma = _ov_mask(sa)
        mb = _ov_mask(sb)
        pa, na, sida = sa["pos"][ma], sa["normal"][ma], sa["sheet_id"][ma]
        pb, nb, sidb = sb["pos"][mb], sb["normal"][mb], sb["sheet_id"][mb]

        votes_this: list[tuple[int, int, int, float, float, float]] = []
        res_this: list[float] = []
        matched_pairs = 0
        if len(pa) and len(pb):
            dists, nn = cKDTree(pb).query(pa, k=1, distance_upper_bound=4.5)
            fin = np.isfinite(dists)
            ia = np.nonzero(fin)[0]
            ib = nn[ia]
            ncos = np.sum(na[ia] * nb[ib], axis=1)
            n_mid = na[ia] + nb[ib]
            n_mid /= np.maximum(np.linalg.norm(n_mid, axis=1, keepdims=True), 1e-9)
            dn = np.abs(np.sum((pb[ib] - pa[ia]) * n_mid, axis=1))
            ok = (ncos >= 0.85) & (dn <= 2.4)
            ia, ib, dk, ncos, dn = ia[ok], ib[ok], dists[ia[ok]], ncos[ok], dn[ok]
            matched_pairs = int(len(ia))

            pair_d: dict[tuple[int, int], list[float]] = defaultdict(list)
            pair_c: dict[tuple[int, int], list[float]] = defaultdict(list)
            pair_dn: dict[tuple[int, int], list[float]] = defaultdict(list)
            for u_i, v_i, dv, cv, dnv in zip(ia.tolist(), ib.tolist(), dk.tolist(), ncos.tolist(), dn.tolist()):
                ga = sheet_map[(bi, int(sida[u_i]))]
                gb = sheet_map[(bj, int(sidb[v_i]))]
                pair_d[(ga, gb)].append(float(dv))
                pair_c[(ga, gb)].append(float(cv))
                pair_dn[(ga, gb)].append(float(dnv))

            for (ga, gb), dlist in pair_d.items():
                if len(dlist) >= 6:
                    vote = (
                        ga,
                        gb,
                        len(dlist),
                        float(np.median(dlist)),
                        float(np.median(pair_c[(ga, gb)])),
                        float(np.median(pair_dn[(ga, gb)])),
                    )
                    votes_this.append(vote)
                    seam_votes_all.append(vote)
                    seam_residuals_vx.extend(dlist)
                    res_this.extend(dlist)

        seam_votes_by_pair[(bi, bj)] = votes_this
        rec = {
            "seam": f"b{bi}-b{bj}",
            "axis": axis_names[axis],
            "overlap": [int(ov_lo), int(ov_hi)],
            "matched_surfel_pairs": matched_pairs,
            "matched_sheet_links": len(votes_this),
            "resid_med_vx": round(float(np.median(res_this)), 3) if res_this else 0.0,
            "resid_p90_vx": round(float(np.percentile(res_this, 90)), 3) if res_this else 0.0,
        }
        per_seam.append(rec)
        if verbose:
            print(
                f"  seam {rec['seam']} ({rec['axis']}=[{ov_lo}:{ov_hi}]): "
                f"{matched_pairs:,} pairs, {len(votes_this)} links, med={rec['resid_med_vx']:.2f} vx",
                flush=True,
            )

    # Direct global integer winding solve coupling cross-seam k=0 and intra-block radial k=+-1 edges
    edge_dedup: dict[tuple[int, int], tuple[int, float, int]] = {}
    for ga, gb, cnt, md, mc, med_dn in seam_votes_all:
        if ga == gb or sheet_block[ga] == sheet_block[gb]:
            continue
        a, b = (ga, gb) if ga < gb else (gb, ga)
        w_e = float(cnt) * mc / (1.0 + 0.35 * md + 0.5 * med_dn)
        prev = edge_dedup.get((a, b))
        if prev is None or prev[2] == 1 or w_e > prev[1]:
            edge_dedup[(a, b)] = (0, w_e, 0)

    radial_pair_dir: dict[tuple[int, int], int] = {}
    n_radial_links = 0
    for bi, bn in enumerate(block_nodes):
        if not bn["act"].any():
            continue
        seu, sev, sek, sekd = block_edges[bi]
        if len(seu) == 0:
            continue
        m_rad = (sekd == 1) & (sek != 0)
        if not m_rad.any():
            continue
        su, sv, sk = seu[m_rad], sev[m_rad], sek[m_rad]
        lu, lv = bn["sheet_id"][su], bn["sheet_id"][sv]
        ok_r = (lu >= 0) & (lv >= 0) & (lu != lv)
        if not ok_r.any():
            continue
        lu, lv, sk = lu[ok_r], lv[ok_r], np.sign(sk[ok_r]).astype(np.int32)
        max_ls = int(max(lu.max(), lv.max()))
        lsid_to_gid = np.full(max_ls + 1, -1, dtype=np.int32)
        for (blk_i, lsid), gid in sheet_map.items():
            if blk_i == bi and lsid <= max_ls:
                lsid_to_gid[lsid] = gid
        gu, gv = lsid_to_gid[lu], lsid_to_gid[lv]
        ok_g = (gu >= 0) & (gv >= 0) & (gu != gv)
        if not ok_g.any():
            continue
        gu, gv, sk = gu[ok_g], gv[ok_g], sk[ok_g]
        swap = gu > gv
        a_arr = np.where(swap, gv, gu).astype(np.int64)
        b_arr = np.where(swap, gu, gv).astype(np.int64)
        dk_arr = np.where(swap, -sk, sk)
        pair_key = (a_arr << 32) | b_arr
        pos_m = dk_arr > 0
        neg_m = dk_arr < 0
        ukeys = np.unique(pair_key)
        pos_k, pos_c = np.unique(pair_key[pos_m], return_counts=True) if pos_m.any() else (np.zeros(0, np.int64), np.zeros(0, np.int64))
        neg_k, neg_c = np.unique(pair_key[neg_m], return_counts=True) if neg_m.any() else (np.zeros(0, np.int64), np.zeros(0, np.int64))
        pos_map = dict(zip(pos_k.tolist(), pos_c.tolist()))
        neg_map = dict(zip(neg_k.tolist(), neg_c.tolist()))
        for kv in ukeys.tolist():
            np_cnt = int(pos_map.get(kv, 0))
            nn_cnt = int(neg_map.get(kv, 0))
            tot_cnt = np_cnt + nn_cnt
            maj = max(np_cnt, nn_cnt)
            if maj < 3 or (float(maj) / float(tot_cnt)) < 0.75:
                continue
            a_i = int(kv >> 32)
            b_i = int(kv & 0xFFFFFFFF)
            if (a_i, b_i) in edge_dedup and edge_dedup[(a_i, b_i)][2] == 0:
                continue
            ek_val = 1 if np_cnt > nn_cnt else -1
            edge_dedup[(a_i, b_i)] = (ek_val, float(maj), 1)
            radial_pair_dir[(a_i, b_i)] = ek_val
            radial_pair_dir[(b_i, a_i)] = -ek_val
            n_radial_links += 1

    if verbose:
        print(
            f"  [SOLVE] {n_sheets_all:,} block sheets, {len(seam_votes_all):,} seam links, "
            f"{n_radial_links:,} intra-block radial (+1) links",
            flush=True,
        )

    if edge_dedup and n_sheets_all > 0:
        keys = sorted(edge_dedup.keys())
        eu = np.array([a for a, _ in keys], dtype=np.int32)
        ev = np.array([b for _, b in keys], dtype=np.int32)
        ek = np.array([edge_dedup[k][0] for k in keys], dtype=np.int32)
        ew = np.array([edge_dedup[k][1] for k in keys], dtype=np.float32)
        ekd = np.array([edge_dedup[k][2] for k in keys], dtype=np.uint8)
        _, block_hodge_res = compute_hodge_curl_residual(n_sheets_all, eu, ev, ek, ew)
        lock = hololock_core.holonomy_lock(
            n_sheets_all, eu, ev, ek, ew, block_hodge_res, max_rounds=80, res_weight=3.0
        )
        alive = lock["alive"].astype(bool)
        global_w = hololock_core.solve_l1_winding(
            n_sheets_all, eu[alive], ev[alive], ek[alive], ew[alive], max_iters=120
        ).astype(np.int32)
        sm = ekd == 0
        rm = ekd == 1
        seam_consistency = float(((global_w[ev[sm]] - global_w[eu[sm]]) == ek[sm]).mean()) if sm.any() else 1.0
        radial_consistency = float(((global_w[ev[rm]] - global_w[eu[rm]]) == ek[rm]).mean()) if rm.any() else 1.0
        init_bad_tri = int(lock["init_tri_bad"])
        final_bad_tri = int(lock["final_tri_bad"])
        init_bad_quad = int(lock["init_quad_bad"])
        final_bad_quad = int(lock["final_quad_bad"])
        # Retain radial-direction pairs supported by the solved global winding
        alive_rad = alive & rm & ((global_w[ev] - global_w[eu]) == ek)
        radial_pair_dir = {}
        for a_i, b_i, k_i in zip(eu[alive_rad].tolist(), ev[alive_rad].tolist(), ek[alive_rad].tolist()):
            radial_pair_dir[(a_i, b_i)] = int(k_i)
            radial_pair_dir[(b_i, a_i)] = -int(k_i)
    else:
        global_w = np.array(sheet_local_w, dtype=np.int32)
        seam_consistency = 1.0
        radial_consistency = 1.0
        init_bad_tri = 0
        final_bad_tri = 0
        init_bad_quad = 0
        final_bad_quad = 0

    # Per-seam mutual best-match union with radial-order monotonicity & conflict veto
    parent = list(range(n_sheets_all))
    comp_blocks: dict[int, set[int]] = {g: {sheet_block[g]} for g in range(n_sheets_all)}
    comp_members: dict[int, set[int]] = {g: {g} for g in range(n_sheets_all)}
    comp_pts: dict[int, list[np.ndarray]] = {g: [sheet_pts_cache[g]] for g in range(n_sheets_all)}
    comp_nrm: dict[int, list[np.ndarray]] = {g: [sheet_nrm_cache[g]] for g in range(n_sheets_all)}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    ov_geom_cache: dict[tuple[tuple[int, int], int], tuple[float, float, float, float, float] | None] = {}

    def _seam_geom(seam_key: tuple[int, int], gid: int) -> tuple[float, float, float, float, float] | None:
        ck = (seam_key, gid)
        if ck in ov_geom_cache:
            return ov_geom_cache[ck]
        pts = sheet_pts_cache[gid]
        z_lo, z_hi, y_lo, y_hi, x_lo, x_hi = seam_overlap_boxes[seam_key]
        m = (
            (pts[:, 2] >= z_lo) & (pts[:, 2] < z_hi)
            & (pts[:, 1] >= y_lo) & (pts[:, 1] < y_hi)
            & (pts[:, 0] >= x_lo) & (pts[:, 0] < x_hi)
        )
        p_use = pts[m] if int(m.sum()) >= 4 else pts
        iz = np.clip(np.rint(p_use[:, 2]).astype(np.int32), 0, Z - 1)
        dx = p_use[:, 0] + float(lo_f[0]) - umb[iz, 0]
        dy = p_use[:, 1] + float(lo_f[1]) - umb[iz, 1]
        r = np.hypot(dx, dy)
        th = np.arctan2(dy, dx)
        th0 = float(np.angle(np.mean(np.exp(1j * th))))
        th_u = np.angle(np.exp(1j * (th - th0)))
        val = (
            float(np.median(r)),
            float(np.median(p_use[:, 2])),
            float(p_use[:, 2].max() - p_use[:, 2].min()),
            th0,
            float(np.percentile(np.abs(th_u), 90)),
        )
        ov_geom_cache[ck] = val
        return val

    cand_merges: list[tuple[int, int, int, float, float]] = []
    radial_order_vetoes = 0
    for seam_key, votes_this in seam_votes_by_pair.items():
        best_fwd: dict[int, tuple[int, int]] = {}
        best_rev: dict[int, tuple[int, int]] = {}
        for ga, gb, cnt, md, mc, med_dn in votes_this:
            if global_w[ga] != global_w[gb] or cnt < 12 or md > 2.4 or med_dn > 1.6 or mc < 0.90:
                continue
            if cnt > best_fwd.get(ga, (-1, -1))[1]:
                best_fwd[ga] = (gb, cnt)
            if cnt > best_rev.get(gb, (-1, -1))[1]:
                best_rev[gb] = (ga, cnt)
        mutual_this: list[tuple[int, int, int, float, float]] = []
        for ga, gb, cnt, md, mc, med_dn in votes_this:
            if global_w[ga] != global_w[gb] or cnt < 12 or md > 2.4 or med_dn > 1.6 or mc < 0.90:
                continue
            if best_fwd.get(ga, (-1, -1))[0] == gb and best_rev.get(gb, (-1, -1))[0] == ga:
                mutual_this.append((ga, gb, cnt, md, mc))
        accepted_this: list[tuple[int, int]] = []
        for ga, gb, cnt, md, mc in sorted(mutual_this, key=lambda t: -t[2]):
            bad = False
            g_a = _seam_geom(seam_key, ga)
            g_b = _seam_geom(seam_key, gb)
            for ga0, gb0 in accepted_this:
                da = radial_pair_dir.get((ga0, ga))
                db = radial_pair_dir.get((gb0, gb))
                if da is not None and db is not None and da == -db:
                    bad = True
                    break
                if g_a is not None and g_b is not None:
                    g_a0 = _seam_geom(seam_key, ga0)
                    g_b0 = _seam_geom(seam_key, gb0)
                    if g_a0 is not None and g_b0 is not None:
                        ra, za, zsa, tha, thsa = g_a
                        ra0, za0, zsa0, tha0, thsa0 = g_a0
                        rb, _, _, _, _ = g_b
                        rb0, _, _, _, _ = g_b0
                        dth = abs(float(np.angle(np.exp(1j * (tha - tha0)))))
                        if (
                            abs(za - za0) <= 0.5 * (zsa + zsa0) + 12.0
                            and dth <= max(thsa + thsa0, 0.08)
                            and abs(ra - ra0) >= 4.0
                            and abs(rb - rb0) >= 4.0
                            and (ra - ra0) * (rb - rb0) < 0.0
                        ):
                            bad = True
                            break
            if bad:
                radial_order_vetoes += 1
                continue
            accepted_this.append((ga, gb))
            cand_merges.append((ga, gb, cnt, md, mc))

    for ga, gb, cnt, md, mc in sorted(cand_merges, key=lambda t: -t[2]):
        ra, rb = find(ga), find(gb)
        if ra == rb or (comp_blocks[ra] & comp_blocks[rb]):
            continue
        if any((u, v) in radial_pair_dir for u in comp_members[ra] for v in comp_members[rb]):
            continue
        pa_c = np.concatenate(comp_pts[ra], axis=0)
        na_c = np.concatenate(comp_nrm[ra], axis=0)
        pb_c = np.concatenate(comp_pts[rb], axis=0)
        nb_c = np.concatenate(comp_nrm[rb], axis=0)
        if not check_no_radial_collision(pa_c, na_c, pb_c) or not check_no_radial_collision(pb_c, nb_c, pa_c):
            continue
        parent[rb] = ra
        comp_blocks[ra] |= comp_blocks[rb]
        comp_members[ra] |= comp_members[rb]
        comp_pts[ra].extend(comp_pts[rb])
        comp_nrm[ra].extend(comp_nrm[rb])
        del comp_blocks[rb], comp_members[rb], comp_pts[rb], comp_nrm[rb]

    # Disjoint midpoint ownership filtering prevents duplicate surfels in Z/Y/X overlaps
    if verbose:
        print(f"  [DEDUP] Collecting disjoint surfels across {len(block_nodes)} blocks...", flush=True)
    all_pos, all_nrm, all_sid_raw, all_wind = [], [], [], []
    kept_l2g_arrs: list[np.ndarray] = []
    node_offset = 0
    for bi, bn in enumerate(block_nodes):
        kz0, kz1, ky0, ky1, kx0, kx1 = bn["keep_zyx"]
        p = bn["pos"]
        n_loc = len(p)
        l2g_arr = np.full(n_loc, -1, dtype=np.int32)
        mz = (
            bn["act"]
            & (p[:, 2] >= kz0) & (p[:, 2] < kz1)
            & (p[:, 1] >= ky0) & (p[:, 1] < ky1)
            & (p[:, 0] >= kx0) & (p[:, 0] < kx1)
        )
        idx_kept = np.nonzero(mz)[0]
        if len(idx_kept):
            l2g_arr[idx_kept] = np.arange(node_offset, node_offset + len(idx_kept), dtype=np.int32)
            node_offset += len(idx_kept)
            all_pos.append(p[idx_kept])
            all_nrm.append(bn["normal"][idx_kept])
            l_s = bn["sheet_id"][idx_kept]
            gids_loc = np.array([sheet_map[(bi, int(ls))] for ls in l_s.tolist()], dtype=np.int32)
            all_sid_raw.append(np.array([find(int(g)) for g in gids_loc.tolist()], dtype=np.int32))
            all_wind.append(global_w[gids_loc])
        kept_l2g_arrs.append(l2g_arr)

    if not all_pos:
        raise RuntimeError(f"No active surfels recovered for {scroll}")

    cat_pos = np.concatenate(all_pos, axis=0).astype(np.float32)
    cat_nrm = np.concatenate(all_nrm, axis=0).astype(np.float32)
    cat_sid_raw = np.concatenate(all_sid_raw, axis=0)
    cat_wind = np.concatenate(all_wind, axis=0)
    cat_wind -= int(cat_wind.min())

    # Vectorized retained edge graph filtered to exact solved winding differences
    if verbose:
        print(f"  [EDGES] Filtering retained edges across {len(cat_pos):,} owned surfels...", flush=True)
    eu_parts, ev_parts, ek_parts, ekd_parts = [], [], [], []
    for bi, (seu, sev, sek, sekd) in enumerate(block_edges):
        if len(seu) == 0:
            continue
        l2g_arr = kept_l2g_arrs[bi]
        gu = l2g_arr[seu]
        gv = l2g_arr[sev]
        ok = (gu >= 0) & (gv >= 0)
        if not ok.any():
            continue
        gu, gv, sek_o, sekd_o = gu[ok], gv[ok], sek[ok], sekd[ok]
        ok2 = (cat_wind[gv] - cat_wind[gu]) == sek_o
        if ok2.any():
            eu_parts.append(gu[ok2])
            ev_parts.append(gv[ok2])
            ek_parts.append(sek_o[ok2].astype(np.int32, copy=False))
            ekd_parts.append(sekd_o[ok2].astype(np.uint8, copy=False))
    if eu_parts:
        r_eu = np.concatenate(eu_parts)
        r_ev = np.concatenate(ev_parts)
        r_ek = np.concatenate(ek_parts)
        r_ekd = np.concatenate(ekd_parts)
    else:
        r_eu = np.zeros(0, dtype=np.int32)
        r_ev = np.zeros(0, dtype=np.int32)
        r_ek = np.zeros(0, dtype=np.int32)
        r_ekd = np.zeros(0, dtype=np.uint8)
    del eu_parts, ev_parts, ek_parts, ekd_parts, kept_l2g_arrs

    # Compact sheet IDs sorted largest-first
    vals, cnts = np.unique(cat_sid_raw, return_counts=True)
    order = np.argsort(-cnts)
    remap = {int(vals[i]): idx for idx, i in enumerate(order) if cnts[i] >= min_sheet_surfels}
    cat_sid = np.array([remap.get(int(s), -1) for s in cat_sid_raw.tolist()], dtype=np.int32)
    act_m = cat_sid >= 0

    # Group surfel indices by sheet for O(N) parameterization lookup
    if verbose:
        print(f"  [PARAM] Parameterizing up to {min(len(remap), max_grids)} sheets (of {len(remap)})...", flush=True)
    sheet_indices: dict[int, list[int]] = defaultdict(list)
    for idx_i, s_val in enumerate(cat_sid.tolist()):
        if s_val >= 0:
            sheet_indices[s_val].append(idx_i)

    from .flatten import compute_grid_distortion, flatten_grid_intrinsic

    n_unique_keep = min(len(remap), max_grids)
    grids_all: list[dict[str, Any]] = []
    for new_sid in range(n_unique_keep):
        idxs = np.asarray(sheet_indices[new_sid], dtype=np.intp)
        g = parameterize_sheet_isometric(cat_pos[idxs], cat_nrm[idxs], umb, lo_f, step_vx=mesh_step_vx)
        if g is None or int(g["valid"].sum()) < 16:
            continue
        relax_sheet_isometric(g, (Z, Y, X), dev=None, iters=relax_iters)
        if flatten_method == "lscm_slim" and int(g["valid"].sum()) >= 64:
            xyz_f, nrm_f, val_f, f_info = flatten_grid_intrinsic(
                g["xyz"],
                g["valid"],
                g["nrm"],
                step_vx=float(g["step_vx"]),
                slim_iters=slim_iters,
                max_solve_verts=max_solve_verts,
            )
            if f_info.get("applied") and int(val_f.sum()) >= 16:
                g["xyz"] = xyz_f
                g["nrm"] = nrm_f
                g["valid"] = val_f
                g["flatten_metrics"] = f_info
        wv, wc = np.unique(cat_wind[idxs], return_counts=True)
        g["sheet_id"] = new_sid
        g["winding"] = int(wv[np.argmax(wc)])
        grids_all.append(g)

    # Exact physical area and isometric distortion across all stitched sheets
    vx2_to_cm2 = (float(voxel_um) * 1e-4) ** 2
    full_height = 0
    edge_errs: list[np.ndarray] = []
    shear_meds: list[float] = []
    sd_vals: list[float] = []
    flipped_total = 0
    for g in grids_all:
        vm = g["valid"]
        xyz = g["xyz"]
        step = float(g["step_vx"])
        vq = vm[:-1, :-1] & vm[:-1, 1:] & vm[1:, :-1] & vm[1:, 1:]
        area_cm2 = 0.0
        if vq.any():
            p00 = xyz[:-1, :-1][vq]
            area_cm2 = float(
                np.linalg.norm(np.cross(xyz[:-1, 1:][vq] - p00, xyz[1:, :-1][vq] - p00), axis=-1).sum()
            ) * vx2_to_cm2
            zs = xyz[vm][:, 2]
            if float(zs.max() - zs.min()) >= float(Z) * 0.72:
                full_height += 1
        g["area_cm2"] = area_cm2
        d_m = g["flatten_metrics"]["after"] if "flatten_metrics" in g else compute_grid_distortion(xyz, vm, step)
        if np.isfinite(d_m["shear_deg_med"]):
            shear_meds.append(float(d_m["shear_deg_med"]))
        if np.isfinite(d_m["sym_dirichlet"]):
            sd_vals.append(float(d_m["sym_dirichlet"]))
        flipped_total += int(d_m["flipped_triangles"])
        vu = vm[:, :-1] & vm[:, 1:]
        vv = vm[:-1, :] & vm[1:, :]
        if vu.any():
            edge_errs.append(np.abs(np.linalg.norm(xyz[:, 1:][vu] - xyz[:, :-1][vu], axis=-1) / step - 1.0))
        if vv.any():
            edge_errs.append(np.abs(np.linalg.norm(xyz[1:, :][vv] - xyz[:-1, :][vv], axis=-1) / step - 1.0))

    grids_all.sort(key=lambda g: -float(g["area_cm2"]))
    sheet_areas = [float(g["area_cm2"]) for g in grids_all]
    ee = np.concatenate(edge_errs) if edge_errs else np.zeros(1, dtype=np.float32)

    # Render top exported sheets against ALL active scene surfels for accurate zero-bleed verification
    ct_source: np.ndarray | Callable[[int, int, int, int, int, int], np.ndarray]
    if mode == "wsm":
        if wsm is not None:
            ct_source = wsm["ct"] if wsm.get("ct") is not None else wsm["prob"]
        elif fetch_ct is not None:
            ct_source = fetch_ct
        else:
            assert fetch_wsm_block is not None

            def _fetch_wsm_ct(z0: int, z1: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
                wb = fetch_wsm_block(z0, z1, y0, y1, x0, x1)
                return wb["ct"] if wb.get("ct") is not None else wb["prob"]

            ct_source = _fetch_wsm_ct
    elif ct is not None:
        ct_source = ct
    elif fetch_ct is not None:
        ct_source = fetch_ct
    else:
        assert fetch_block is not None
        ct_source = lambda z0, z1, y0, y1, x0, x1: fetch_block(z0, z1, y0, y1, x0, x1)[0]

    if verbose:
        print(f"  [RENDER] Rendering top {min(max_export, len(grids_all))} sheets against {int(act_m.sum()):,} surfels...", flush=True)
    bleed_mean = _render_top_grids_against_scene(
        ct_source,
        (Z, Y, X),
        grids_all[:max_export],
        cat_pos[act_m],
        cat_nrm[act_m],
        cat_sid[act_m],
        half_slab_vx=half_slab_vx,
    )

    if verbose:
        print(f"  [AUDIT] Checking {len(r_eu):,} retained edges and short cycles...", flush=True)
    ret_inconsistent = int(((cat_wind[r_ev] - cat_wind[r_eu]) != r_ek).sum()) if len(r_eu) else 0
    if len(r_eu) > 800_000:
        sub_u = r_eu[:800_000]
        sub_v = r_ev[:800_000]
        sub_k = r_ek[:800_000]
        uniq_n, inv_uv = np.unique(np.concatenate([sub_u, sub_v]), return_inverse=True)
        half_e = len(sub_u)
        ret_hol = compute_cycle_holonomy_defect_rate(len(uniq_n), inv_uv[:half_e], inv_uv[half_e:], sub_k)
    else:
        ret_hol = compute_cycle_holonomy_defect_rate(len(cat_pos), r_eu, r_ev, r_ek)
    dup_w = compute_same_wrap_violations(cat_pos, cat_nrm, cat_sid, sample_cap=16000)

    tf_paths = export_grids_to_tifxyz(grids_all, out_p / "tifxyz", lo_f, prefix=scroll, max_export=max_export)
    tf_ok = sum(int(validate_tifxyz(p)["ok"]) for p in tf_paths)
    exported_grids = sorted(grids_all, key=lambda g: -int(g["valid"].sum()))[:max_export]
    for g, p_tf in zip(exported_grids, tf_paths):
        g["name"] = Path(p_tf).name

    post_stitch_audit = audit_stitched_sheets(exported_grids, umb, lo_f, (Z, Y, X))

    spiral_audit: dict[str, Any] | None = None
    if do_export_spiral:
        sp_obj = SimpleNamespace(
            pos=cat_pos,
            edge_u=r_eu,
            edge_v=r_ev,
            edge_k=r_ek,
            edge_kind=r_ekd,
            sheet_id=cat_sid,
            winding=cat_wind,
            scroll=scroll,
            method="HoloLock_WSM_Unwrap_v051" if mode == "wsm" else "HoloLock_Unwrap_v051",
        )
        export_spiral(sp_obj, lo_f, out_p / "winding_inference")
        spiral_audit = verify_spiral_dir(out_p / "winding_inference")

    fiber_files = _save_fiber_previews(grids_all, out_p) if do_render_fibers else []

    elapsed = time.perf_counter() - t0
    total_area_cm2 = float(sum(sheet_areas))
    largest_cm2 = float(sheet_areas[0]) if sheet_areas else 0.0
    report: dict[str, Any] = {
        "scroll": scroll,
        "mode": mode,
        "voxel_um": float(voxel_um),
        "volume_shape_zyx": [Z, Y, X],
        "physical_size_mm": [round(Z * voxel_um * 1e-3, 2), round(Y * voxel_um * 1e-3, 2), round(X * voxel_um * 1e-3, 2)],
        "global_bounds_xyz": [
            [int(lo_f[0]), int(lo_f[1]), int(lo_f[2])],
            [int(lo_f[0]) + X, int(lo_f[1]) + Y, int(lo_f[2]) + Z],
        ],
        "reserved_z_min": reserved_z_min,
        "prize_allowed": prize_allowed,
        "grid_shape_zyx": list(plan["grid_shape"]),
        "num_blocks": len(blocks),
        "slabs": [[int(a), int(b)] for a, b in plan["z_slabs"]],
        "y_tiles": [[int(a), int(b)] for a, b in plan["y_tiles"]],
        "x_tiles": [[int(a), int(b)] for a, b in plan["x_tiles"]],
        "per_seam": per_seam,
        "num_block_sheets": n_sheets_all,
        "num_stitched_sheets": len(grids_all),
        "sheets_spanning_full_height": full_height,
        "sheets_ge_0p5cm2": int(sum(1 for a in sheet_areas if a >= 0.5)),
        "sheets_ge_1cm2": int(sum(1 for a in sheet_areas if a >= 1.0)),
        "sheets_ge_2cm2": int(sum(1 for a in sheet_areas if a >= 2.0)),
        "total_area_cm2": round(total_area_cm2, 3),
        "largest_sheet_cm2": round(largest_cm2, 3),
        "top10_sheet_areas_cm2": [round(a, 3) for a in sheet_areas[:10]],
        "unique_windings_active": int(len(np.unique(cat_wind[act_m]))) if act_m.any() else 0,
        "winding_span_active": int(cat_wind[act_m].max() - cat_wind[act_m].min() + 1) if act_m.any() else 0,
        "seam_links": len(seam_votes_all),
        "intra_block_radial_links": int(n_radial_links),
        "seam_winding_consistency": round(seam_consistency, 4),
        "radial_winding_consistency": round(radial_consistency, 4),
        "radial_order_vetoes": int(radial_order_vetoes),
        "seam_init_bad_tri": init_bad_tri,
        "seam_final_bad_tri": final_bad_tri,
        "seam_init_bad_quad": init_bad_quad,
        "seam_final_bad_quad": final_bad_quad,
        "seam_resid_med_vx": round(float(np.median(seam_residuals_vx)), 3) if seam_residuals_vx else 0.0,
        "seam_resid_p90_vx": round(float(np.percentile(seam_residuals_vx, 90)), 3) if seam_residuals_vx else 0.0,
        "seam_resid_med_um": round(float(np.median(seam_residuals_vx)) * voxel_um, 2) if seam_residuals_vx else 0.0,
        "retained_edges": int(len(r_eu)),
        "retained_inconsistent_edges": ret_inconsistent,
        "retained_cycle_holonomy": ret_hol,
        "dup_wrap_violation_rate": round(dup_w, 5),
        "post_stitch_audit": post_stitch_audit,
        "iso10": round(float((ee <= 0.10).mean()), 4),
        "edge_stretch_med": round(float(np.median(ee)), 4),
        "flatten_method": flatten_method,
        "shear_deg_med": round(float(np.median(shear_meds)), 3) if shear_meds else float("nan"),
        "sym_dirichlet_med": round(float(np.median(sd_vals)), 4) if sd_vals else float("nan"),
        "flipped_triangles_total": int(flipped_total),
        "slab_bleed_through_rate": round(bleed_mean, 5),
        "tifxyz_audit": {"valid_count": tf_ok, "total_exported": len(tf_paths)},
        "spiral_fitting": spiral_audit,
        "fiber_previews": fiber_files,
        "wall_clock_s": round(elapsed, 2),
        "throughput_cm2_per_s": round(total_area_cm2 / max(elapsed, 1e-6), 4),
    }
    (out_p / "unwrap_report.json").write_text(json.dumps(report, indent=2))
    if verbose:
        print(
            f"[UNWRAP DONE] {scroll}: {len(grids_all)} sheets ({full_height} full-height, "
            f"{report['sheets_ge_1cm2']} >=1 cm^2), total={total_area_cm2:.2f} cm^2, "
            f"largest={largest_cm2:.2f} cm^2, seam={seam_consistency * 100:.1f}%, "
            f"radial={radial_consistency * 100:.1f}% ({n_radial_links} links), "
            f"swaps={post_stitch_audit['radial_order_swaps']}, "
            f"dupAdj={post_stitch_audit['duplicate_winding_adjacent_pairs']}, "
            f"hol={ret_hol['cycle_defect_rate'] * 100:.3f}%, dupW={dup_w * 100:.3f}%, "
            f"bleed={bleed_mean * 100:.2f}%, t={elapsed:.1f}s"
        )
    return {
        "report": report,
        "grids": grids_all,
        "pos": cat_pos[act_m],
        "nrm": cat_nrm[act_m],
        "sid": cat_sid[act_m],
        "wind": cat_wind[act_m],
        "block_nodes": block_nodes,
        "tifxyz_paths": [str(p) for p in tf_paths],
    }
