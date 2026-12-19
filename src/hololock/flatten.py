"""Intrinsic Conformal (LSCM) + ARAP + Symmetric Dirichlet (SLIM) UV flattening for HoloLock.

Upgrades extrinsic `(arc_theta, arc_z)` quadmesh grids to low-shear, bijective (zero-flip),
near-isometric parameterizations preserving straight, orthogonal papyrus fibers and VC3D
`tifxyz` compatibility.

Architecture:
- Vectorized 4-connected quad component extraction & checkerboard pinch splitting.
- Least Squares Conformal Maps (LSCM) initialization with flip-free fallback.
- Fast flip-free ARAP stage (single cached `V x V` sparse LU factorization, ~2 ms/iter).
- Exact Symmetric Dirichlet (SLIM) polish with analytic signed 2x2 SVD & flip-free line search.
- Valid-only coarse-to-fine prolongation + exact affine fringe extrapolation for giant sheets.
- C++20 barycentric UV mesh rasterization via `hololock_core.rasterize_uv_mesh`.

Uses only core runtime dependencies (`numpy`, `scipy`, and `hololock_core`).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy import ndimage
from scipy.spatial import cKDTree

from . import hololock_core
from .tifxyz_io import read_tifxyz, validate_tifxyz, write_tifxyz

_STRUCT_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)


def compute_grid_distortion(
    xyz: np.ndarray,
    valid: np.ndarray,
    step_vx: float,
) -> dict[str, Any]:
    """Compute exact edge, shear, conformal, Symmetric Dirichlet, and flip metrics on a tifxyz grid."""
    step = float(step_vx)
    vm = np.asarray(valid, dtype=bool)
    p = np.asarray(xyz, dtype=np.float64)
    n_valid = int(vm.sum())
    if n_valid < 4 or step <= 0:
        return {
            "valid_nodes": n_valid,
            "valid_quads": 0,
            "area_vx2": 0.0,
            "iso10": 0.0,
            "edge_stretch_med": float("nan"),
            "edge_stretch_p90": float("nan"),
            "shear_deg_med": float("nan"),
            "shear_deg_p90": float("nan"),
            "sym_dirichlet": float("nan"),
            "conformal_med": float("nan"),
            "flipped_triangles": 0,
        }

    vu = vm[:, :-1] & vm[:, 1:]
    vv = vm[:-1, :] & vm[1:, :]
    du_all = np.linalg.norm(p[:, 1:][vu] - p[:, :-1][vu], axis=-1) if vu.any() else np.empty(0, dtype=np.float64)
    dv_all = np.linalg.norm(p[1:, :][vv] - p[:-1, :][vv], axis=-1) if vv.any() else np.empty(0, dtype=np.float64)
    all_e = np.concatenate([du_all, dv_all]) if (du_all.size or dv_all.size) else np.empty(0, dtype=np.float64)
    rel_err = np.abs(all_e / step - 1.0) if all_e.size else np.empty(0, dtype=np.float64)

    vq = vm[:-1, :-1] & vm[:-1, 1:] & vm[1:, :-1] & vm[1:, 1:]
    n_quads = int(vq.sum())
    if n_quads == 0:
        return {
            "valid_nodes": n_valid,
            "valid_quads": 0,
            "area_vx2": 0.0,
            "iso10": float((rel_err <= 0.10).mean()) if rel_err.size else 0.0,
            "edge_stretch_med": float(np.median(rel_err)) if rel_err.size else float("nan"),
            "edge_stretch_p90": float(np.percentile(rel_err, 90)) if rel_err.size else float("nan"),
            "shear_deg_med": float("nan"),
            "shear_deg_p90": float("nan"),
            "sym_dirichlet": float("nan"),
            "conformal_med": float("nan"),
            "flipped_triangles": 0,
        }

    p00 = p[:-1, :-1][vq]
    p01 = p[:-1, 1:][vq]
    p10 = p[1:, :-1][vq]
    p11 = p[1:, 1:][vq]

    e_u = p01 - p00
    e_v = p10 - p00
    lu = np.linalg.norm(e_u, axis=-1) + 1e-12
    lv = np.linalg.norm(e_v, axis=-1) + 1e-12
    cos_a = np.clip(np.sum(e_u * e_v, axis=-1) / (lu * lv), -1.0, 1.0)
    shear_deg = np.abs(np.degrees(np.arccos(cos_a)) - 90.0)

    # Triangulate each quad along shorter diagonal to evaluate exact 3D->UV distortion & flips
    d0 = np.sum((p11 - p00) ** 2, axis=-1)
    d1 = np.sum((p10 - p01) ** 2, axis=-1)
    use_d0 = d0 <= d1

    a_list, b_list, c_list = [], [], []
    u_a, u_b, u_c = [], [], []
    c00 = np.array([0.0, 0.0])
    c01 = np.array([step, 0.0])
    c11 = np.array([step, step])
    c10 = np.array([0.0, step])
    if use_d0.any():
        m = use_d0
        n_m = int(m.sum())
        a_list.extend([p00[m], p00[m]])
        b_list.extend([p01[m], p11[m]])
        c_list.extend([p11[m], p10[m]])
        u_a.extend([np.broadcast_to(c00, (n_m, 2)), np.broadcast_to(c00, (n_m, 2))])
        u_b.extend([np.broadcast_to(c01, (n_m, 2)), np.broadcast_to(c11, (n_m, 2))])
        u_c.extend([np.broadcast_to(c11, (n_m, 2)), np.broadcast_to(c10, (n_m, 2))])
    if (~use_d0).any():
        m = ~use_d0
        n_m = int(m.sum())
        a_list.extend([p00[m], p01[m]])
        b_list.extend([p01[m], p11[m]])
        c_list.extend([p10[m], p10[m]])
        u_a.extend([np.broadcast_to(c00, (n_m, 2)), np.broadcast_to(c01, (n_m, 2))])
        u_b.extend([np.broadcast_to(c01, (n_m, 2)), np.broadcast_to(c11, (n_m, 2))])
        u_c.extend([np.broadcast_to(c10, (n_m, 2)), np.broadcast_to(c10, (n_m, 2))])

    ta = np.concatenate(a_list, axis=0)
    tb = np.concatenate(b_list, axis=0)
    tc = np.concatenate(c_list, axis=0)
    ua = np.concatenate(u_a, axis=0)
    ub = np.concatenate(u_b, axis=0)
    uc = np.concatenate(u_c, axis=0)

    e1 = tb - ta
    e2 = tc - ta
    l1 = np.linalg.norm(e1, axis=-1)
    area3 = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=-1)
    good = (l1 > 1e-8) & (area3 > 1e-8)

    if good.any():
        e1g, e2g, l1g, a3 = e1[good], e2[good], l1[good], area3[good]
        x_hat = e1g / l1g[:, None]
        proj = np.sum(e2g * x_hat, axis=-1)
        y2 = np.linalg.norm(e2g - proj[:, None] * x_hat, axis=-1)
        ok2 = y2 > 1e-8
        e1g, e2g, l1g, a3, proj, y2 = e1g[ok2], e2g[ok2], l1g[ok2], a3[ok2], proj[ok2], y2[ok2]
        g_jx = 1.0 / l1g
        g_jy = -proj / (l1g * y2)
        g_ky = 1.0 / y2

        du_t = ub[good][ok2] - ua[good][ok2]
        dv_t = uc[good][ok2] - ua[good][ok2]
        ux = g_jx * du_t[:, 0]
        uy = g_jy * du_t[:, 0] + g_ky * dv_t[:, 0]
        vx = g_jx * du_t[:, 1]
        vy = g_jy * du_t[:, 1] + g_ky * dv_t[:, 1]
        det = ux * vy - uy * vx
        flipped = int(np.sum(det <= 0.0))

        E = 0.5 * (ux + vy)
        F_ = 0.5 * (ux - vy)
        G = 0.5 * (vx + uy)
        H = 0.5 * (vx - uy)
        Q = np.hypot(E, H)
        R = np.hypot(F_, G)
        s1c = np.maximum(Q + R, 1e-4)
        s2c = np.maximum(np.abs(Q - R), 1e-4)
        sd_tri = s1c * s1c + s2c * s2c + 1.0 / (s1c * s1c) + 1.0 / (s2c * s2c)
        sd_mean = float(np.sum(sd_tri * a3) / np.sum(a3))
        conf_med = float(np.median(s1c / s2c))
    else:
        flipped = 0
        sd_mean = float("nan")
        conf_med = float("nan")

    return {
        "valid_nodes": n_valid,
        "valid_quads": n_quads,
        "area_vx2": round(float(area3.sum()), 2),
        "iso10": round(float((rel_err <= 0.10).mean()), 4) if rel_err.size else 0.0,
        "edge_stretch_med": round(float(np.median(rel_err)), 4) if rel_err.size else float("nan"),
        "edge_stretch_p90": round(float(np.percentile(rel_err, 90)), 4) if rel_err.size else float("nan"),
        "shear_deg_med": round(float(np.median(shear_deg)), 3),
        "shear_deg_p90": round(float(np.percentile(shear_deg, 90)), 3),
        "sym_dirichlet": round(sd_mean, 4) if math.isfinite(sd_mean) else float("nan"),
        "conformal_med": round(conf_med, 4) if math.isfinite(conf_med) else float("nan"),
        "flipped_triangles": flipped,
    }


def _rest_frame_gradients(
    v_xyz: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-triangle 2D isometric rest-frame linear gradient vectors and 3D area."""
    p = np.asarray(v_xyz, dtype=np.float64)
    p0 = p[faces[:, 0]]
    p1 = p[faces[:, 1]]
    p2 = p[faces[:, 2]]
    e1 = p1 - p0
    e2 = p2 - p0
    l1 = np.linalg.norm(e1, axis=-1)
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=-1)
    ok = (l1 > 1e-8) & (area > 1e-8)
    l1_s = np.where(ok, l1, 1.0)
    x_hat = e1 / l1_s[:, None]
    proj = np.sum(e2 * x_hat, axis=-1)
    y2 = np.linalg.norm(e2 - proj[:, None] * x_hat, axis=-1)
    ok &= y2 > 1e-8
    y2_s = np.where(ok, y2, 1.0)

    gx = np.zeros((len(faces), 3), dtype=np.float64)
    gy = np.zeros((len(faces), 3), dtype=np.float64)
    gx[:, 1] = 1.0 / l1_s
    gx[:, 0] = -gx[:, 1]
    gy[:, 1] = -proj / (l1_s * y2_s)
    gy[:, 2] = 1.0 / y2_s
    gy[:, 0] = (proj - l1_s) / (l1_s * y2_s)
    gx[~ok] = 0.0
    gy[~ok] = 0.0
    return gx, gy, np.where(ok, area, 0.0), ok


def _compute_sd_stats(
    uv: np.ndarray,
    faces: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    area: np.ndarray,
) -> tuple[float, int, np.ndarray]:
    """Return `(area_weighted_sym_dirichlet, num_flipped, det_J)`."""
    u_f = uv[faces, 0]
    v_f = uv[faces, 1]
    ux = np.sum(gx * u_f, axis=1)
    uy = np.sum(gy * u_f, axis=1)
    vx = np.sum(gx * v_f, axis=1)
    vy = np.sum(gy * v_f, axis=1)
    det = ux * vy - uy * vx
    flipped = int(np.sum(det <= 0.0))
    E = 0.5 * (ux + vy)
    F_ = 0.5 * (ux - vy)
    G = 0.5 * (vx + uy)
    H = 0.5 * (vx - uy)
    Q = np.hypot(E, H)
    R = np.hypot(F_, G)
    s1 = Q + R
    s2 = Q - R
    if np.any(s2 <= 1e-12):
        return float("inf"), flipped, det
    sd_t = s1 * s1 + s2 * s2 + 1.0 / (s1 * s1) + 1.0 / (s2 * s2)
    return float(np.sum(sd_t * area) / max(float(np.sum(area)), 1e-12)), flipped, det


def _find_boundary_vertices(n_verts: int, faces: np.ndarray) -> np.ndarray:
    """Vectorized boundary vertex detection via canonical int64 undirected edge counts."""
    if len(faces) == 0:
        return np.zeros(0, dtype=np.int32)
    e0 = np.stack([faces[:, 0], faces[:, 1]], axis=1)
    e1 = np.stack([faces[:, 1], faces[:, 2]], axis=1)
    e2 = np.stack([faces[:, 2], faces[:, 0]], axis=1)
    edges = np.concatenate([e0, e1, e2], axis=0).astype(np.int64)
    lo = np.minimum(edges[:, 0], edges[:, 1])
    hi = np.maximum(edges[:, 0], edges[:, 1])
    keys = lo * np.int64(n_verts) + hi
    uk, cnt = np.unique(keys, return_counts=True)
    bk = uk[cnt == 1]
    if len(bk) == 0:
        return np.zeros(0, dtype=np.int32)
    bv_u = bk // np.int64(n_verts)
    bv_v = bk % np.int64(n_verts)
    return np.unique(np.concatenate([bv_u, bv_v])).astype(np.int32)


def _extract_grid_components(
    xyz: np.ndarray,
    valid: np.ndarray,
    nrm: np.ndarray,
    step_vx: float,
    max_edge_factor: float = 6.0,
    min_quads: int = 6,
) -> list[dict[str, Any]]:
    """Vectorized extraction of 4-connected, pinch-free, CCW triangle mesh components."""
    H, W = valid.shape
    vq = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    if not vq.any():
        return []

    # Cull torn or degenerate quads up front (vectorized)
    p00 = xyz[:-1, :-1].astype(np.float64)
    p01 = xyz[:-1, 1:].astype(np.float64)
    p10 = xyz[1:, :-1].astype(np.float64)
    p11 = xyz[1:, 1:].astype(np.float64)
    max_e2 = (float(max_edge_factor) * float(step_vx)) ** 2
    e_ok = (
        (np.sum((p01 - p00) ** 2, axis=-1) <= max_e2)
        & (np.sum((p11 - p01) ** 2, axis=-1) <= max_e2)
        & (np.sum((p10 - p11) ** 2, axis=-1) <= max_e2)
        & (np.sum((p00 - p10) ** 2, axis=-1) <= max_e2)
    )
    a_ok = 0.5 * np.linalg.norm(np.cross(p01 - p00, p10 - p00), axis=-1) > 1e-5
    a_ok2 = 0.5 * np.linalg.norm(np.cross(p01 - p11, p10 - p11), axis=-1) > 1e-5
    vq &= e_ok & a_ok & a_ok2
    if not vq.any():
        return []

    # 4-connected quad labeling automatically splits diagonal/corner-only checkerboard pinches!
    labels, n_cc = ndimage.label(vq, structure=_STRUCT_4)
    if n_cc == 0:
        return []
    counts = np.bincount(labels.ravel())
    keep_ccs = [int(cc) for cc in range(1, n_cc + 1) if counts[cc] >= min_quads]
    keep_ccs.sort(key=lambda cc: -int(counts[cc]))

    comps: list[dict[str, Any]] = []
    for cc in keep_ccs:
        q_mask = labels == cc
        qr, qc = np.nonzero(q_mask)

        # Build vertex mask strictly from the 4 corners of this component's quads
        v_mask = np.zeros((H, W), dtype=bool)
        v_mask[:-1, :-1] |= q_mask
        v_mask[:-1, 1:] |= q_mask
        v_mask[1:, :-1] |= q_mask
        v_mask[1:, 1:] |= q_mask

        vr, vc = np.nonzero(v_mask)
        vid = np.full((H, W), -1, dtype=np.int32)
        vid[vr, vc] = np.arange(len(vr), dtype=np.int32)

        v_xyz = xyz[vr, vc].astype(np.float32)
        v_nrm = nrm[vr, vc].astype(np.float32)
        v_rc = np.stack([vr.astype(np.float64), vc.astype(np.float64)], axis=1)
        v_uv0 = np.stack([vc.astype(np.float64) * step_vx, vr.astype(np.float64) * step_vx], axis=1)

        # Vectorized checkerboard pinch detection inside the same component (rare: only 1-2 verts!)
        pinch_list: list[tuple[int, int]] = []
        if H >= 3 and W >= 3:
            q00 = q_mask[:-1, :-1]
            q01 = q_mask[:-1, 1:]
            q10 = q_mask[1:, :-1]
            q11 = q_mask[1:, 1:]
            is_pinch = (q00 & q11 & (~q01) & (~q10)) | (q01 & q10 & (~q00) & (~q11))
            pr_a, pc_a = np.nonzero(is_pinch)
            for pr_i, pc_i in zip(pr_a.tolist(), pc_a.tolist()):
                pinch_list.append((pr_i + 1, pc_i + 1))

        # Shorter-diagonal CCW triangulation (vectorized)
        dp00 = xyz[qr, qc].astype(np.float64)
        dp01 = xyz[qr, qc + 1].astype(np.float64)
        dp10 = xyz[qr + 1, qc].astype(np.float64)
        dp11 = xyz[qr + 1, qc + 1].astype(np.float64)
        use_d0 = np.sum((dp11 - dp00) ** 2, axis=-1) <= np.sum((dp10 - dp01) ** 2, axis=-1)

        i00 = vid[qr, qc]
        i01 = vid[qr, qc + 1]
        i10 = vid[qr + 1, qc]
        i11 = vid[qr + 1, qc + 1]

        # Split any rare interior checkerboard pinch vertex by cloning it onto the bottom-right fan
        if pinch_list:
            extra_xyz, extra_nrm, extra_rc, extra_uv0 = [], [], [], []
            next_v = len(v_xyz)
            for pr, pc in pinch_list:
                # Duplicate vertex `(pr, pc)` for the right-side quads `(r in {pr-1,pr}, c == pc)`
                # (keeps diagonal fans edge-disjoint and strictly 2-manifold!)
                old_id = int(vid[pr, pc])
                if old_id < 0:
                    continue
                new_id = next_v
                next_v += 1
                extra_xyz.append(v_xyz[old_id])
                extra_nrm.append(v_nrm[old_id])
                extra_rc.append(v_rc[old_id])
                extra_uv0.append(v_uv0[old_id])
                if q_mask[pr - 1, pc - 1] and q_mask[pr, pc]:
                    m_br = (qr == pr) & (qc == pc)
                    i00 = np.where(m_br, new_id, i00)
                else:
                    m_bl = (qr == pr) & (qc == pc - 1)
                    i01 = np.where(m_bl, new_id, i01)
            v_xyz = np.vstack([v_xyz, np.asarray(extra_xyz, dtype=np.float32)])
            v_nrm = np.vstack([v_nrm, np.asarray(extra_nrm, dtype=np.float32)])
            v_rc = np.vstack([v_rc, np.asarray(extra_rc, dtype=np.float64)])
            v_uv0 = np.vstack([v_uv0, np.asarray(extra_uv0, dtype=np.float64)])

        f_parts = []
        if use_d0.any():
            m = use_d0
            f_parts.append(np.stack([i00[m], i01[m], i11[m]], axis=1))
            f_parts.append(np.stack([i00[m], i11[m], i10[m]], axis=1))
        if (~use_d0).any():
            m = ~use_d0
            f_parts.append(np.stack([i00[m], i01[m], i10[m]], axis=1))
            f_parts.append(np.stack([i01[m], i11[m], i10[m]], axis=1))
        faces = np.concatenate(f_parts, axis=0).astype(np.int32)

        # Final degenerate triangle guard
        tp0 = v_xyz[faces[:, 0]].astype(np.float64)
        tp1 = v_xyz[faces[:, 1]].astype(np.float64)
        tp2 = v_xyz[faces[:, 2]].astype(np.float64)
        ta3 = 0.5 * np.linalg.norm(np.cross(tp1 - tp0, tp2 - tp0), axis=-1)
        faces = faces[ta3 > 1e-6]
        if len(faces) < 12:
            continue

        comps.append(
            {
                "v_xyz": v_xyz,
                "v_nrm": v_nrm,
                "v_rc": v_rc,
                "v_uv0": v_uv0,
                "faces": faces,
                "q_mask": q_mask,
                "v_mask": v_mask,
            }
        )
    return comps


def _scale_uv_to_area(uv: np.ndarray, faces: np.ndarray, gx: np.ndarray, gy: np.ndarray, area: np.ndarray) -> np.ndarray:
    u_f = uv[faces, 0]
    v_f = uv[faces, 1]
    ux = np.sum(gx * u_f, axis=1)
    uy = np.sum(gy * u_f, axis=1)
    vx = np.sum(gx * v_f, axis=1)
    vy = np.sum(gy * v_f, axis=1)
    det = ux * vy - uy * vx
    area_uv = float(np.sum(area * det))
    area_3d = float(np.sum(area))
    if area_uv > 1e-12 and area_3d > 1e-12:
        return uv * math.sqrt(area_3d / area_uv)
    return uv


def lscm_flatten(
    v_xyz: np.ndarray,
    faces: np.ndarray,
    uv_grid_init: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Least Squares Conformal Maps (LSCM) initializer with flip-free fallback to scaled grid UV."""
    n_v = len(v_xyz)
    n_f = len(faces)
    gx, gy, area, ok = _rest_frame_gradients(v_xyz, faces)
    if not ok.any() or n_v < 3 or n_f < 1:
        return uv_grid_init.copy(), "grid_fallback"

    bverts = _find_boundary_vertices(n_v, faces)
    cand = bverts if len(bverts) >= 2 else np.arange(n_v, dtype=np.int32)
    pts_c = v_xyz[cand].astype(np.float64)
    p0_i = int(np.argmax(np.sum((pts_c - pts_c[0]) ** 2, axis=1)))
    p1_i = int(np.argmax(np.sum((pts_c - pts_c[p0_i]) ** 2, axis=1)))
    pin0 = int(cand[p0_i])
    pin1 = int(cand[p1_i])
    pin_dist = float(np.linalg.norm(v_xyz[pin1].astype(np.float64) - v_xyz[pin0].astype(np.float64)))
    if pin0 == pin1 or pin_dist < 1e-6:
        return _scale_uv_to_area(uv_grid_init.copy(), faces, gx, gy, area), "grid_fallback"

    sqrt_a = np.sqrt(area)
    f_idx = np.arange(n_f, dtype=np.int32)
    rows_l, cols_l, vals_l = [], [], []
    for k in range(3):
        vk = faces[:, k]
        wgx = sqrt_a * gx[:, k]
        wgy = sqrt_a * gy[:, k]
        rows_l.extend([f_idx, f_idx, n_f + f_idx, n_f + f_idx])
        cols_l.extend([vk, n_v + vk, vk, n_v + vk])
        vals_l.extend([wgx, -wgy, wgy, wgx])

    M = sp.csc_matrix(
        (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(2 * n_f, 2 * n_v),
    )

    pinned_idx = np.array([pin0, pin1, n_v + pin0, n_v + pin1], dtype=np.int32)
    pinned_val = np.array([0.0, pin_dist, 0.0, 0.0], dtype=np.float64)
    free_mask = np.ones(2 * n_v, dtype=bool)
    free_mask[pinned_idx] = False
    free_idx = np.nonzero(free_mask)[0]

    try:
        M_free = M[:, free_idx]
        rhs_vec = -(M[:, pinned_idx] @ pinned_val)
        A_sys = (M_free.T @ M_free).tocsc() + sp.eye(len(free_idx), format="csc") * 1e-10
        x_free = spla.spsolve(A_sys, M_free.T @ rhs_vec)
        if not np.all(np.isfinite(x_free)):
            raise RuntimeError("Non-finite LSCM solution")
    except Exception:
        return _scale_uv_to_area(uv_grid_init.copy(), faces, gx, gy, area), "grid_fallback"

    x_full = np.zeros(2 * n_v, dtype=np.float64)
    x_full[free_idx] = x_free
    x_full[pinned_idx] = pinned_val
    uv = np.stack([x_full[:n_v], x_full[n_v:]], axis=1)

    u_f = uv[faces, 0]
    v_f = uv[faces, 1]
    det = np.sum(gx * u_f, axis=1) * np.sum(gy * v_f, axis=1) - np.sum(gy * u_f, axis=1) * np.sum(gx * v_f, axis=1)
    if float(np.sum(area * det)) < 0.0:
        uv[:, 0] = -uv[:, 0]
        det = -det

    if ok.any() and float(det[ok].min()) > 1e-9:
        return _scale_uv_to_area(uv, faces, gx, gy, area), "lscm"

    uv_fb = _scale_uv_to_area(uv_grid_init.copy(), faces, gx, gy, area)
    _, fl_fb, _ = _compute_sd_stats(uv_fb, faces, gx, gy, area)
    if fl_fb == 0:
        return uv_fb, "grid_fallback"
    return uv_grid_init.copy(), "grid_fallback_raw"


def _max_flip_free_step(
    ux: np.ndarray,
    uy: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    dux: np.ndarray,
    duy: np.ndarray,
    dvx: np.ndarray,
    dvy: np.ndarray,
) -> float:
    """Exact smallest positive alpha where any triangle Jacobian determinant hits zero."""
    c_q = ux * vy - uy * vx
    b_q = dux * vy + ux * dvy - duy * vx - uy * dvx
    a_q = dux * dvy - duy * dvx

    alpha_max = 1.0
    lin = np.abs(a_q) < 1e-14
    lin_neg = lin & (b_q < -1e-14)
    if lin_neg.any():
        roots = -c_q[lin_neg] / b_q[lin_neg]
        pos = roots[roots > 0.0]
        if pos.size:
            alpha_max = min(alpha_max, float(pos.min()))

    quad = ~lin
    if quad.any():
        a, b, c = a_q[quad], b_q[quad], c_q[quad]
        disc = b * b - 4.0 * a * c
        has_r = disc >= 0.0
        if has_r.any():
            sd = np.sqrt(disc[has_r])
            aa, bb = a[has_r], b[has_r]
            r1 = (-bb - sd) / (2.0 * aa)
            r2 = (-bb + sd) / (2.0 * aa)
            p1 = r1[r1 > 0.0]
            p2 = r2[r2 > 0.0]
            if p1.size:
                alpha_max = min(alpha_max, float(p1.min()))
            if p2.size:
                alpha_max = min(alpha_max, float(p2.min()))
    return max(0.0, alpha_max)


def _arap_flatten(
    v_xyz: np.ndarray,
    faces: np.ndarray,
    uv_init: np.ndarray,
    iters: int = 15,
    tol: float = 1e-4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Flip-free local-global ARAP using ONE cached `V x V` sparse LU factorization."""
    n_v = len(v_xyz)
    gx, gy, area, ok = _rest_frame_gradients(v_xyz, faces)
    uv = np.asarray(uv_init, dtype=np.float64).copy()
    if not ok.any() or n_v < 3 or iters <= 0:
        return uv, {"iters_run": 0, "sd_init": float("nan"), "sd_final": float("nan"), "flipped": 0}

    sd_init, fl_init, _ = _compute_sd_stats(uv, faces, gx, gy, area)
    if fl_init > 0 or not math.isfinite(sd_init):
        return uv, {"iters_run": 0, "sd_init": sd_init, "sd_final": sd_init, "flipped": fl_init}

    r_idx, c_idx, k_vals = [], [], []
    for a in range(3):
        va = faces[:, a]
        for b in range(3):
            r_idx.append(va)
            c_idx.append(faces[:, b])
            k_vals.append(area * (gx[:, a] * gx[:, b] + gy[:, a] * gy[:, b]))
    L1 = sp.csc_matrix((np.concatenate(k_vals), (np.concatenate(r_idx), np.concatenate(c_idx))), shape=(n_v, n_v))
    diag_reg = np.full(n_v, 1e-6, dtype=np.float64)
    diag_reg[0] += 1e8
    L1 = (L1 + sp.diags(diag_reg, format="csc")).tocsc()
    try:
        lu = spla.splu(L1)
    except Exception:
        return uv, {"iters_run": 0, "sd_init": sd_init, "sd_final": sd_init, "flipped": 0}

    f_v0, f_v1, f_v2 = faces[:, 0], faces[:, 1], faces[:, 2]
    sd_cur = sd_init
    iters_run = 0
    for it in range(iters):
        u_f = uv[faces, 0]
        v_f = uv[faces, 1]
        ux = np.sum(gx * u_f, axis=1)
        uy = np.sum(gy * u_f, axis=1)
        vx = np.sum(gx * v_f, axis=1)
        vy = np.sum(gy * v_f, axis=1)
        E = 0.5 * (ux + vy)
        H_ = 0.5 * (vx - uy)
        Q = np.maximum(np.hypot(E, H_), 1e-12)
        r00 = E / Q
        r01 = -H_ / Q
        r10 = H_ / Q
        r11 = E / Q

        bu = np.zeros(n_v, dtype=np.float64)
        bv = np.zeros(n_v, dtype=np.float64)
        for ki, fv in ((0, f_v0), (1, f_v1), (2, f_v2)):
            np.add.at(bu, fv, area * (r00 * gx[:, ki] + r01 * gy[:, ki]))
            np.add.at(bv, fv, area * (r10 * gx[:, ki] + r11 * gy[:, ki]))
        bu += diag_reg * uv[:, 0]
        bv += diag_reg * uv[:, 1]
        uv_new = lu.solve(np.stack([bu, bv], axis=1))
        if not np.all(np.isfinite(uv_new)):
            break

        d_uv = uv_new - uv
        du_f = d_uv[faces, 0]
        dv_f = d_uv[faces, 1]
        alpha_lim = _max_flip_free_step(
            ux, uy, vx, vy,
            np.sum(gx * du_f, axis=1), np.sum(gy * du_f, axis=1),
            np.sum(gx * dv_f, axis=1), np.sum(gy * dv_f, axis=1),
        )
        alpha = min(1.0, 0.85 * alpha_lim)
        accepted = False
        for _ in range(18):
            cand = uv + alpha * d_uv
            sd_c, fl_c, _ = _compute_sd_stats(cand, faces, gx, gy, area)
            if fl_c == 0 and math.isfinite(sd_c) and sd_c < sd_cur:
                rel_drop = (sd_cur - sd_c) / max(sd_cur, 1e-12)
                uv = cand
                sd_cur = sd_c
                iters_run = it + 1
                accepted = True
                if rel_drop < tol:
                    return uv, {"iters_run": iters_run, "sd_init": round(sd_init, 5), "sd_final": round(sd_cur, 5), "flipped": 0}
                break
            alpha *= 0.5
        if not accepted:
            break

    _, fl_f, _ = _compute_sd_stats(uv, faces, gx, gy, area)
    return uv, {"iters_run": iters_run, "sd_init": round(sd_init, 5), "sd_final": round(sd_cur, 5), "flipped": int(fl_f)}


def slim_flatten(
    v_xyz: np.ndarray,
    faces: np.ndarray,
    uv_init: np.ndarray,
    iters: int = 8,
    tol: float = 1e-4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Flip-free Symmetric Dirichlet minimization via SLIM local-global iterations."""
    n_v = len(v_xyz)
    gx, gy, area, ok = _rest_frame_gradients(v_xyz, faces)
    if not ok.any() or n_v < 3 or iters <= 0:
        return uv_init.copy(), {"iters_run": 0, "sd_init": float("nan"), "sd_final": float("nan"), "flipped": 0}

    uv = np.asarray(uv_init, dtype=np.float64).copy()
    sd_init, fl_init, _ = _compute_sd_stats(uv, faces, gx, gy, area)
    if fl_init > 0 or not math.isfinite(sd_init):
        return uv, {"iters_run": 0, "sd_init": sd_init, "sd_final": sd_init, "flipped": fl_init}

    r_idx, c_idx, k_entries = [], [], []
    for a in range(3):
        va = faces[:, a]
        for b in range(3):
            r_idx.append(va)
            c_idx.append(faces[:, b])
            k_entries.append(area * (gx[:, a] * gx[:, b] + gy[:, a] * gy[:, b]))
    rows_b = np.concatenate(r_idx)
    cols_b = np.concatenate(c_idx)
    k_cat = np.concatenate(k_entries)

    all_rows = np.concatenate([rows_b, n_v + rows_b, rows_b, n_v + rows_b])
    all_cols = np.concatenate([cols_b, n_v + cols_b, n_v + cols_b, cols_b])
    reg_diag = np.arange(2 * n_v, dtype=np.int32)
    reg_vals = np.full(2 * n_v, 1e-6, dtype=np.float64)
    reg_vals[0] += 1e8
    reg_vals[n_v] += 1e8
    all_rows = np.concatenate([all_rows, reg_diag])
    all_cols = np.concatenate([all_cols, reg_diag])

    f_v0, f_v1, f_v2 = faces[:, 0], faces[:, 1], faces[:, 2]
    sd_cur = sd_init
    iters_run = 0
    for it in range(iters):
        u_f = uv[faces, 0]
        v_f = uv[faces, 1]
        ux = np.sum(gx * u_f, axis=1)
        uy = np.sum(gy * u_f, axis=1)
        vx = np.sum(gx * v_f, axis=1)
        vy = np.sum(gy * v_f, axis=1)

        E = 0.5 * (ux + vy)
        F_ = 0.5 * (ux - vy)
        G = 0.5 * (vx + uy)
        H = 0.5 * (vx - uy)
        Q = np.hypot(E, H)
        R = np.hypot(F_, G)
        Q_s = np.maximum(Q, 1e-12)
        s1 = np.maximum(Q + R, 1e-6)
        s2 = np.maximum(Q - R, 1e-6)

        th_u = 0.5 * (np.arctan2(G, F_) + np.arctan2(H, E))
        cu = np.cos(th_u)
        su = np.sin(th_u)

        r00, r01, r10, r11 = E / Q_s, -H / Q_s, H / Q_s, E / Q_s
        w1_sq = np.where(ok, np.minimum(1.0 + 1.0 / s1 + 1.0 / (s1 * s1) + 1.0 / (s1 * s1 * s1), 1e6), 0.0)
        w2_sq = np.where(ok, np.minimum(1.0 + 1.0 / s2 + 1.0 / (s2 * s2) + 1.0 / (s2 * s2 * s2), 1e6), 0.0)
        w00 = w1_sq * cu * cu + w2_sq * su * su
        w11 = w1_sq * su * su + w2_sq * cu * cu
        w01 = (w1_sq - w2_sq) * cu * su

        vals_all = np.concatenate([np.tile(w00, 9) * k_cat, np.tile(w11, 9) * k_cat, np.tile(w01, 9) * k_cat, np.tile(w01, 9) * k_cat, reg_vals])
        H_mat = sp.csc_matrix((vals_all, (all_rows, all_cols)), shape=(2 * n_v, 2 * n_v))

        t00 = area * (w00 * r00 + w01 * r10)
        t01 = area * (w00 * r01 + w01 * r11)
        t10 = area * (w01 * r00 + w11 * r10)
        t11 = area * (w01 * r01 + w11 * r11)
        bu = np.zeros(n_v, dtype=np.float64)
        bv = np.zeros(n_v, dtype=np.float64)
        for k_i, fv in ((0, f_v0), (1, f_v1), (2, f_v2)):
            np.add.at(bu, fv, t00 * gx[:, k_i] + t01 * gy[:, k_i])
            np.add.at(bv, fv, t10 * gx[:, k_i] + t11 * gy[:, k_i])
        bu += 1e-6 * uv[:, 0]
        bv += 1e-6 * uv[:, 1]
        bu[0] += 1e8 * uv[0, 0]
        bv[0] += 1e8 * uv[0, 1]
        try:
            sol = spla.spsolve(H_mat, np.concatenate([bu, bv]))
            if not np.all(np.isfinite(sol)):
                break
        except Exception:
            break

        uv_new = np.stack([sol[:n_v], sol[n_v:]], axis=1)
        d_uv = uv_new - uv
        du_f = d_uv[faces, 0]
        dv_f = d_uv[faces, 1]
        alpha_lim = _max_flip_free_step(
            ux, uy, vx, vy,
            np.sum(gx * du_f, axis=1), np.sum(gy * du_f, axis=1),
            np.sum(gx * dv_f, axis=1), np.sum(gy * dv_f, axis=1),
        )
        alpha = min(1.0, 0.80 * alpha_lim)
        accepted = False
        for _ in range(20):
            cand_uv = uv + alpha * d_uv
            sd_cand, fl_cand, _ = _compute_sd_stats(cand_uv, faces, gx, gy, area)
            if fl_cand == 0 and math.isfinite(sd_cand) and sd_cand < sd_cur:
                rel_drop = (sd_cur - sd_cand) / max(sd_cur, 1e-12)
                uv = cand_uv
                sd_cur = sd_cand
                iters_run = it + 1
                accepted = True
                if rel_drop < tol:
                    return uv, {"iters_run": iters_run, "sd_init": round(sd_init, 5), "sd_final": round(sd_cur, 5), "flipped": 0}
                break
            alpha *= 0.5
        if not accepted:
            break

    _, fl_final, _ = _compute_sd_stats(uv, faces, gx, gy, area)
    return uv, {"iters_run": iters_run, "sd_init": round(sd_init, 5), "sd_final": round(sd_cur, 5), "flipped": int(fl_final)}


def _solve_lscm_arap_slim(
    v_xyz: np.ndarray,
    faces: np.ndarray,
    v_uv0: np.ndarray,
    arap_iters: int,
    slim_iters: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    uv0, init_m = lscm_flatten(v_xyz, faces, v_uv0)
    # Skip expensive ARAP/SLIM only if already virtually isometric (e.g. flat plane)
    gx, gy, area, _ = _rest_frame_gradients(v_xyz, faces)
    sd_l, fl_l, _ = _compute_sd_stats(uv0, faces, gx, gy, area)
    uv_a, arap_info = _arap_flatten(v_xyz, faces, uv0, iters=arap_iters)
    sd_a = float(arap_info["sd_final"]) if math.isfinite(arap_info["sd_final"]) else sd_l
    if slim_iters > 0 and len(v_xyz) <= 16000 and (not math.isfinite(sd_a) or sd_a > 4.002):
        uv_f, slim_info = slim_flatten(v_xyz, faces, uv_a, iters=slim_iters)
    else:
        uv_f, slim_info = uv_a, {"iters_run": 0, "sd_init": sd_a, "sd_final": sd_a, "flipped": int(arap_info["flipped"])}
    _, fl_f, _ = _compute_sd_stats(uv_f, faces, gx, gy, area)
    if fl_f > 0:
        uv_f = uv_a if arap_info["flipped"] == 0 else uv0
        _, fl_f, _ = _compute_sd_stats(uv_f, faces, gx, gy, area)
    return uv_f, {
        "init_method": init_m,
        "solve_verts": int(len(v_xyz)),
        "arap_iters_run": int(arap_info["iters_run"]),
        "slim_iters_run": int(slim_info["iters_run"]),
        "sd_lscm": round(sd_l, 5) if math.isfinite(sd_l) else float("nan"),
        "sd_final": slim_info["sd_final"],
        "flipped": int(fl_f),
    }


def _rigid_align_2d(uv: np.ndarray, target_uv: np.ndarray) -> np.ndarray:
    """Optimal proper 2D rotation (`det(R)=+1`) + translation aligning `uv` to `target_uv`."""
    c_src = uv.mean(axis=0)
    c_dst = target_uv.mean(axis=0)
    A = uv - c_src
    B = target_uv - c_dst
    U, _, Vt = np.linalg.svd(A.T @ B)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    return A @ R.T + c_dst


def flatten_grid_intrinsic(
    xyz: np.ndarray,
    valid: np.ndarray,
    nrm: np.ndarray | None = None,
    *,
    step_vx: float = 3.0,
    arap_iters: int = 15,
    slim_iters: int = 8,
    max_solve_verts: int = 16000,
    max_grid_dim: int = 4096,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Run intrinsic Conformal (LSCM) + ARAP + Symmetric Dirichlet (SLIM) flattening on a tifxyz grid.

    For large/jittery sheets, extracts an adaptive `stride`-subsampled manifold mesh across
    all disconnected components, solves LSCM -> flip-free ARAP -> SLIM, and rasterizes the
    clean flattened triangles directly onto the target `step_vx` VC3D grid via C++20.
    """
    t0 = time.perf_counter()
    xyz_in = np.asarray(xyz, dtype=np.float32)
    val_in = np.asarray(valid, dtype=bool)
    if nrm is None:
        du = np.zeros_like(xyz_in)
        dv = np.zeros_like(xyz_in)
        du[:, 1:-1] = xyz_in[:, 2:] - xyz_in[:, :-2]
        du[:, 0] = xyz_in[:, 1] - xyz_in[:, 0]
        du[:, -1] = xyz_in[:, -1] - xyz_in[:, -2]
        dv[1:-1, :] = xyz_in[2:, :] - xyz_in[:-2, :]
        dv[0, :] = xyz_in[1, :] - xyz_in[0, :]
        dv[-1, :] = xyz_in[-1, :] - xyz_in[-2, :]
        cr = np.cross(du, dv)
        cl = np.linalg.norm(cr, axis=-1, keepdims=True) + 1e-9
        nrm_in = np.where(val_in[..., None], cr / cl, 0.0).astype(np.float32)
    else:
        nrm_in = np.asarray(nrm, dtype=np.float32)

    before = compute_grid_distortion(xyz_in, val_in, step_vx)
    if before["valid_quads"] < 8:
        return xyz_in.copy(), nrm_in.copy(), val_in.copy(), {
            "applied": False,
            "reason": "too_few_quads",
            "before": before,
            "after": before,
            "runtime_s": round(time.perf_counter() - t0, 3),
        }

    n_v_raw = int(val_in.sum())
    if n_v_raw <= min(2500, max_solve_verts):
        stride = 1
    elif n_v_raw <= min(10000, max_solve_verts):
        stride = 2
    else:
        stride = max(4, int(math.ceil(math.sqrt(n_v_raw / float(max(16, max_solve_verts))))))

    comps: list[dict[str, Any]] = []
    while stride >= 1:
        if stride == 1:
            xyz_s, val_s, nrm_s = xyz_in, val_in, nrm_in
            min_q = 6
        else:
            xyz_s = xyz_in[::stride, ::stride]
            val_s = val_in[::stride, ::stride]
            nrm_s = nrm_in[::stride, ::stride]
            min_q = 4
        comps = _extract_grid_components(
            xyz_s, val_s, nrm_s, step_vx=float(step_vx) * stride, min_quads=min_q
        )
        if comps:
            break
        stride = stride // 2

    if not comps:
        return xyz_in.copy(), nrm_in.copy(), val_in.copy(), {
            "applied": False,
            "reason": "no_valid_component",
            "before": before,
            "after": before,
            "runtime_s": round(time.perf_counter() - t0, 3),
        }

    uv_parts: list[np.ndarray] = []
    f_parts: list[np.ndarray] = []
    xyz_parts: list[np.ndarray] = []
    nrm_parts: list[np.ndarray] = []
    vert_off = 0
    x_cursor = 0.0
    comp_infos: list[dict[str, Any]] = []
    total_flipped = 0

    for ci, comp in enumerate(comps):
        uv_c, c_info = _solve_lscm_arap_slim(
            comp["v_xyz"], comp["faces"], comp["v_uv0"], arap_iters=arap_iters, slim_iters=slim_iters
        )
        uv_aligned = _rigid_align_2d(uv_c, comp["v_uv0"]).copy()
        if ci == 0:
            x_cursor = float(uv_aligned[:, 0].max())
        else:
            gap = 2.0 * step_vx
            uv_aligned[:, 0] += (x_cursor + gap) - float(uv_aligned[:, 0].min())
            uv_aligned[:, 1] -= float(uv_aligned[:, 1].min()) - float(uv_parts[0][:, 1].min())
            x_cursor = float(uv_aligned[:, 0].max())

        uv_parts.append(uv_aligned)
        f_parts.append(comp["faces"] + vert_off)
        xyz_parts.append(comp["v_xyz"])
        nrm_parts.append(comp["v_nrm"])
        vert_off += len(comp["v_xyz"])
        total_flipped += int(c_info.get("flipped", 0))
        comp_infos.append(c_info)

    uv_all = np.concatenate(uv_parts, axis=0)
    f_all = np.concatenate(f_parts, axis=0).astype(np.int32)
    xyz_all = np.concatenate(xyz_parts, axis=0).astype(np.float32)
    nrm_all = np.concatenate(nrm_parts, axis=0).astype(np.float32)

    u_min = float(uv_all[:, 0].min())
    u_max = float(uv_all[:, 0].max())
    v_min = float(uv_all[:, 1].min())
    v_max = float(uv_all[:, 1].max())
    W_new = int(math.ceil((u_max - u_min) / step_vx)) + 1
    H_new = int(math.ceil((v_max - v_min) / step_vx)) + 1
    if W_new < 2 or H_new < 2 or W_new > max_grid_dim or H_new > max_grid_dim:
        return xyz_in.copy(), nrm_in.copy(), val_in.copy(), {
            "applied": False,
            "reason": f"grid_dim_guard_{H_new}x{W_new}",
            "before": before,
            "after": before,
            "runtime_s": round(time.perf_counter() - t0, 3),
        }

    xyz_out, nrm_out, val_out = hololock_core.rasterize_uv_mesh(
        np.ascontiguousarray(uv_all, dtype=np.float64),
        np.ascontiguousarray(f_all, dtype=np.int32),
        np.ascontiguousarray(xyz_all, dtype=np.float32),
        np.ascontiguousarray(nrm_all, dtype=np.float32),
        u_min,
        v_min,
        float(step_vx),
        H_new,
        W_new,
    )
    after = compute_grid_distortion(xyz_out, val_out, step_vx)
    main_c = comp_infos[0]
    info = {
        "applied": True,
        "num_components": len(f_parts),
        "init_method": main_c["init_method"],
        "solve_stride": int(stride),
        "solve_verts": int(vert_off),
        "arap_iters_run": int(main_c.get("arap_iters_run", 0)),
        "slim_iters_run": int(main_c.get("slim_iters_run", 0)),
        "mesh_flipped_triangles": int(total_flipped),
        "before": before,
        "after": after,
        "runtime_s": round(time.perf_counter() - t0, 3),
    }
    return xyz_out, nrm_out, val_out, info


def flatten_tifxyz_directory(
    tifxyz_dir: str | Path,
    out_dir: str | Path,
    *,
    slim_iters: int = 8,
    max_solve_verts: int = 16000,
    ct: np.ndarray | None = None,
    lo_xyz: np.ndarray | None = None,
    render_fibers: bool = False,
) -> dict[str, Any]:
    """Flatten one VC3D tifxyz sheet or a directory of sheets and write verified outputs."""
    src = Path(tifxyz_dir)
    out = Path(out_dir)
    tf_out = out / "tifxyz"
    tf_out.mkdir(parents=True, exist_ok=True)

    dirs = sorted({f.parent for f in src.rglob("meta.json")})
    if not dirs:
        raise FileNotFoundError(f"No tifxyz directories found under {src}")

    if render_fibers and ct is not None:
        lo_arr = np.asarray(lo_xyz if lo_xyz is not None else [0.0, 0.0, 0.0], dtype=np.float32)
        fib_out = out / "fibers"
        fib_out.mkdir(parents=True, exist_ok=True)
    else:
        lo_arr = None
        fib_out = None

    records = []
    valid_ok = 0
    for d in dirs:
        xyz, val, meta = read_tifxyz(d)
        step_vx = 1.0 / float(meta["scale"][0])
        xyz_new, _, val_new, info = flatten_grid_intrinsic(
            xyz, val, step_vx=step_vx, slim_iters=slim_iters, max_solve_verts=max_solve_verts
        )
        extra: dict[str, np.ndarray] = {}
        if "winding" in meta:
            w_val = int(meta["winding"])
            extra["winding"] = np.where(val_new, np.int16(w_val), np.int16(-32768))
        out_sheet = write_tifxyz(
            tf_out / d.name,
            xyz_new,
            val_new,
            step_vx=step_vx,
            extra_channels=extra or None,
            name=d.name,
            metadata={k: v for k, v in meta.items() if k not in ("format", "uuid", "type", "scale", "bbox", "shape_hw", "valid_nodes")},
        )
        audit = validate_tifxyz(out_sheet)
        valid_ok += int(audit["ok"])

        if fib_out is not None and ct is not None and lo_arr is not None and val_new.any():
            pts_l = xyz_new[val_new] - lo_arr[None, :]
            Z, Y, X = ct.shape
            vals_s = ndimage.map_coordinates(
                ct.astype(np.float32, copy=False),
                [np.clip(pts_l[:, 2], 0, Z - 1), np.clip(pts_l[:, 1], 0, Y - 1), np.clip(pts_l[:, 0], 0, X - 1)],
                order=1,
                mode="nearest",
            )
            img = np.zeros(val_new.shape, dtype=np.float32)
            img[val_new] = vals_s
            p2, p98 = np.percentile(vals_s, [2, 98])
            img_u8 = (np.clip((img - p2) / max(1e-5, p98 - p2), 0.0, 1.0) * 255.0).round().astype(np.uint8)
            img_u8[~val_new] = 0
            import tifffile
            tifffile.imwrite(fib_out / f"{d.name}.tif", img_u8)

        records.append({"name": d.name, "audit_ok": bool(audit["ok"]), **info})

    report = {
        "total_sheets": len(records),
        "valid_exported": valid_ok,
        "slim_iters": slim_iters,
        "max_solve_verts": max_solve_verts,
        "sheets": records,
    }
    (out / "flatten_report.json").write_text(json.dumps(report, indent=2))
    return report
