"""Drop-in geometric refinement, CT recto-face snapping, and Voronoi anti-bleed layer extraction.

Shared backend for both `hololock refine` and `ink_eval.recto_snap`:
1. Intrinsic 3D same-sheet Taubin normal fairing removes discrete staircase roughness
   without shrinking curved sheets or mixing across wraps.
2. Same-sheet Gaussian-weighted MLS tangent-plane projection (with dominant-sheet lock
   for single-surface queries) keeps multi-slab projections C-smooth and wrap-pure.
3. Inter-sheet Voronoi clearance measures true `(d_in, d_out)` spacing against other
   sheets along `±n`, clamping every depth offset strictly inside `[-alpha*d_in, +alpha*d_out]`
   with `alpha < 0.5` (`bleed = 0.00%`).
4. Macroscopic CT recto-face snapping (`smooth_sigma = 12.0`) tracks the smooth inward
   air-to-papyrus boundary without chasing high-frequency fiber or ink fluctuations.
5. Native `1.0-vx` isotropic `2*half_layers+1` layer extraction preserves physical papyrus
   thickness scale for downstream 3D ink detectors.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from .tifxyz_io import read_tifxyz, write_tifxyz


def fair_cloud_same_sheet(
    pos: np.ndarray,
    nrm: np.ndarray,
    sid: np.ndarray,
    radius: float = 24.0,
    sigma: float = 12.0,
    iters: int = 8,
    k_max: int = 96,
    lam: float = 0.60,
    mu: float = -0.62,
    max_anchors: int = 12000,
) -> tuple[np.ndarray, np.ndarray]:
    """Intrinsic 3D same-sheet Taubin normal fairing (curvature-preserving, zero cross-wrap mixing)."""
    p = np.asarray(pos, dtype=np.float32).copy()
    n = np.asarray(nrm, dtype=np.float32).copy()
    sid_arr = np.asarray(sid)
    if len(p) == 0 or iters <= 0:
        return p, n

    for s_val in np.unique(sid_arr):
        if s_val < 0:
            continue
        m = np.nonzero(sid_arr == s_val)[0]
        if len(m) < 20:
            continue
        ps = p[m]
        ns = n[m]
        stride = max(1, len(m) // max_anchors)
        anc_p = ps[::stride]
        tree = cKDTree(anc_p)
        k = min(k_max, len(anc_p))
        if k <= 1:
            continue
        dd, jj = tree.query(ps, k=k, distance_upper_bound=radius)
        if k == 1:
            continue
        fin = np.isfinite(dd)
        js = np.where(fin, jj, 0)
        wt = np.where(fin, np.exp(-0.5 * (np.where(fin, dd, 0.0) / sigma) ** 2), 0.0).astype(np.float32)
        ws = wt.sum(axis=1, keepdims=True) + 1e-6
        has_nb = wt.sum(axis=1) > 0.0
        for _ in range(iters):
            for step in (lam, mu):
                anc = ps[::stride]
                pbar = np.sum(wt[..., None] * anc[js], axis=1) / ws
                dn = np.where(has_nb, np.sum((pbar - ps) * ns, axis=1), 0.0).astype(np.float32)
                ps = ps + (step * dn)[:, None] * ns
        p[m] = ps
    return p, n


def _compute_voronoi_clearance(
    pts: np.ndarray,
    nrm: np.ndarray,
    sid: np.ndarray,
    src_pts: np.ndarray,
    src_sid: np.ndarray,
    tree: cKDTree,
    max_search: float = 26.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute nearest OTHER-sheet normal distances (d_in, d_out) for every projected point."""
    n_v = len(pts)
    d_in = np.full(n_v, max_search, dtype=np.float32)
    d_out = np.full(n_v, max_search, dtype=np.float32)
    if n_v == 0 or len(src_pts) == 0:
        return d_in, d_out

    unique_sids = np.unique(src_sid[src_sid >= 0])
    if len(unique_sids) <= 1:
        return d_in, d_out

    k_nn = min(64, len(src_pts))
    dd_all, jj_all = tree.query(pts, k=k_nn, distance_upper_bound=max_search)
    if k_nn == 1:
        dd_all, jj_all = dd_all[:, None], jj_all[:, None]

    def _update_point(i: int, cand_idx: np.ndarray) -> None:
        diff = src_pts[cand_idx] - pts[i]
        proj = diff @ nrm[i]
        perp = np.sqrt(np.maximum(0.0, np.sum(diff * diff, axis=1) - proj * proj))
        ok = (perp <= 5.5) & (np.abs(proj) >= 3.0)
        if not ok.any():
            return
        po = proj[ok]
        neg = po[po < 0]
        pos_p = po[po > 0]
        if len(neg):
            d_in[i] = min(float(d_in[i]), float(-neg.max()))
        if len(pos_p):
            d_out[i] = min(float(d_out[i]), float(pos_p.min()))

    missed: list[int] = []
    for i in range(n_v):
        fin = np.isfinite(dd_all[i])
        if not fin.any():
            continue
        cand = jj_all[i][fin]
        other = src_sid[cand] != sid[i]
        if not other.any():
            # Dense same-sheet cloud saturated k=64 within max_search; resolve via excluded-sheet query
            if len(cand) == k_nn:
                missed.append(i)
            continue
        _update_point(i, cand[other])

    if missed:
        miss_arr = np.asarray(missed, dtype=np.int32)
        for s_val in np.unique(sid[miss_arr]):
            m_i = miss_arr[sid[miss_arr] == s_val]
            other_idx = np.nonzero(src_sid != s_val)[0]
            if len(other_idx) == 0:
                continue
            k_fb = min(24, len(other_idx))
            dd_fb, jj_fb = cKDTree(src_pts[other_idx]).query(pts[m_i], k=k_fb, distance_upper_bound=max_search)
            if k_fb == 1:
                dd_fb, jj_fb = dd_fb[:, None], jj_fb[:, None]
            for local_pos, orig_i in enumerate(m_i.tolist()):
                fin_fb = np.isfinite(dd_fb[local_pos])
                if fin_fb.any():
                    _update_point(orig_i, other_idx[jj_fb[local_pos][fin_fb]])
    return d_in, d_out


def snap_to_ct_recto_face(
    ct: np.ndarray,
    pts_hw3: np.ndarray,
    nrm_hw3: np.ndarray,
    valid_hw: np.ndarray,
    d_in_hw: np.ndarray | None = None,
    d_out_hw: np.ndarray | None = None,
    search_lo: float = -5.5,
    search_hi: float = 4.0,
    step_vx: float = 0.5,
    smooth_sigma: float = 12.0,
    edge_blend: float = 0.5,
    halfmax_frac: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Snap an `(H, W, 3)` surface mesh onto the inward-facing CT air-to-papyrus recto edge.

    Returns `(snapped_pts_hw3, shift_hw)`.
    """
    H, W = valid_hw.shape
    Z, Y, X = ct.shape
    ct_f = ct.astype(np.float32, copy=False)

    ts = np.arange(search_lo, search_hi + 1e-6, step_vx, dtype=np.float32)
    T = len(ts)
    iv = np.nonzero(valid_hw)
    n_v = len(iv[0])
    if n_v == 0:
        return pts_hw3.copy(), np.zeros((H, W), dtype=np.float32)

    p = pts_hw3[iv].astype(np.float32)
    nv = nrm_hw3[iv].astype(np.float32)

    if d_in_hw is not None:
        lo_bound = -np.minimum(-search_lo, 0.45 * d_in_hw[iv])
    else:
        lo_bound = np.full(n_v, search_lo, dtype=np.float32)
    if d_out_hw is not None:
        hi_bound = np.minimum(search_hi, 0.45 * d_out_hw[iv])
    else:
        hi_bound = np.full(n_v, search_hi, dtype=np.float32)

    prof = np.empty((n_v, T), dtype=np.float32)
    for ti, t in enumerate(ts):
        q = p + t * nv
        coords = np.stack(
            [
                np.clip(q[:, 2], 0.0, Z - 1.001),
                np.clip(q[:, 1], 0.0, Y - 1.001),
                np.clip(q[:, 0], 0.0, X - 1.001),
            ],
            axis=0,
        )
        prof[:, ti] = map_coordinates(ct_f, coords, order=1, mode="nearest")

    prof_s = gaussian_filter(prof, sigma=(0.0, 1.0))

    in_peak_win = (ts[None, :] >= np.maximum(lo_bound[:, None], -2.5)) & (
        ts[None, :] <= np.minimum(hi_bound[:, None], 3.5)
    )
    prof_pk = np.where(in_peak_win, prof_s, -1e9)
    idx_pk = np.argmax(prof_pk, axis=1)
    idx_pk[~in_peak_win.any(axis=1)] = int(np.argmin(np.abs(ts)))

    d_peak = ts[idx_pk]
    in_val_win = (ts[None, :] >= np.maximum(lo_bound[:, None], d_peak[:, None] - 5.5)) & (
        ts[None, :] <= d_peak[:, None]
    )
    prof_vl = np.where(in_val_win, prof_s, 1e9)
    idx_vl = np.argmin(prof_vl, axis=1)
    idx_vl[~in_val_win.any(axis=1)] = idx_pk[~in_val_win.any(axis=1)]

    grad = np.gradient(prof_s, step_vx, axis=1)
    shift_raw = np.zeros(n_v, dtype=np.float32)
    for i in range(n_v):
        ivl = int(idx_vl[i])
        ipk = int(idx_pk[i])
        if ipk <= ivl + 1:
            shift_raw[i] = float(ts[ipk])
            continue
        g_seg = grad[i, ivl : ipk + 1]
        d_grad = float(ts[ivl + int(np.argmax(g_seg))])
        v_val = float(prof_s[i, ivl])
        v_pk = float(prof_s[i, ipk])
        if v_pk - v_val > 6.0:
            lvl = v_val + halfmax_frac * (v_pk - v_val)
            above = np.nonzero(prof_s[i, ivl : ipk + 1] >= lvl)[0]
            d_hm = float(ts[ivl + int(above[0])]) if len(above) else d_grad
        else:
            d_hm = d_grad
        shift_raw[i] = (1.0 - edge_blend) * d_grad + edge_blend * d_hm

    shift_raw = np.clip(shift_raw, lo_bound, hi_bound)

    if smooth_sigma > 0:
        sh_map = np.zeros((H, W), dtype=np.float32)
        sh_map[iv] = shift_raw
        w_map = valid_hw.astype(np.float32)
        num = gaussian_filter(sh_map * w_map, sigma=smooth_sigma)
        den = gaussian_filter(w_map, sigma=smooth_sigma)
        sh_smooth = np.where(valid_hw, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)
    else:
        sh_smooth = np.zeros((H, W), dtype=np.float32)
        sh_smooth[iv] = shift_raw

    lo_g = np.zeros((H, W), dtype=np.float32)
    hi_g = np.zeros((H, W), dtype=np.float32)
    lo_g[iv] = lo_bound
    hi_g[iv] = hi_bound
    sh_smooth = np.where(valid_hw, np.clip(sh_smooth, lo_g, hi_g), 0.0).astype(np.float32)

    snapped = pts_hw3.copy().astype(np.float32)
    snapped[iv] = p + sh_smooth[iv][:, None] * nv
    return snapped, sh_smooth


def _project_mls_same_sheet(
    q_xyz: np.ndarray,
    src_pts: np.ndarray,
    src_nrm: np.ndarray,
    src_sid: np.ndarray,
    tree: cKDTree,
    k_mls: int = 12,
    sigma_vx: float = 4.5,
    max_dist_vx: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project `q_xyz` `(H, W, 3)` smoothly onto the dominant local sheet's MLS tangent plane."""
    H, W, _ = q_xyz.shape
    qf = q_xyz.reshape(-1, 3).astype(np.float32)
    ok_q = np.all(np.isfinite(qf), axis=1) & (qf[:, 2] > 0)
    q_safe = np.where(ok_q[:, None], qf, 0.0)

    k = min(k_mls, len(src_pts))
    hit_pts = np.zeros((H * W, 3), dtype=np.float32)
    hit_nrm = np.zeros((H * W, 3), dtype=np.float32)
    hit_sid = np.full(H * W, -1, dtype=np.int32)
    if k == 0 or len(src_pts) == 0:
        return hit_pts.reshape(H, W, 3), hit_nrm.reshape(H, W, 3), hit_sid.reshape(H, W), np.zeros((H, W), bool)

    dists, nn = tree.query(q_safe, k=k, distance_upper_bound=max_dist_vx)
    if k == 1:
        dists, nn = dists[:, None], nn[:, None]

    valid = ok_q & np.isfinite(dists[:, 0])
    iv = np.nonzero(valid)[0]
    if len(iv) > 0:
        d_iv = dists[iv]
        j_iv = nn[iv]
        dom_sid = src_sid[j_iv[:, 0]]
        fin = np.isfinite(d_iv)
        j_safe = np.where(fin, j_iv, 0)
        same = fin & (src_sid[j_safe] == dom_sid[:, None])
        wt = np.where(same, np.exp(-0.5 * (np.where(same, d_iv, 0.0) / sigma_vx) ** 2), 0.0).astype(np.float32)
        wsum = wt.sum(axis=1, keepdims=True) + 1e-6

        p_bar = np.sum(wt[..., None] * src_pts[j_safe], axis=1) / wsum
        n_ref = src_nrm[j_iv[:, 0]]
        n_nb = src_nrm[j_safe]
        n_sign = np.where(np.sum(n_nb * n_ref[:, None, :], axis=2) >= 0.0, 1.0, -1.0).astype(np.float32)
        n_bar = np.sum((wt * n_sign)[..., None] * n_nb, axis=1) / wsum
        n_bar /= np.maximum(np.linalg.norm(n_bar, axis=1, keepdims=True), 1e-6)

        d_plane = np.clip(np.sum((qf[iv] - p_bar) * n_bar, axis=1), -8.0, 8.0)
        p_proj = qf[iv] - d_plane[:, None] * n_bar
        drift = np.linalg.norm(p_proj - p_bar, axis=1)
        too_far = drift > 9.0
        if too_far.any():
            p_proj[too_far] = p_bar[too_far]

        hit_pts[iv] = p_proj
        hit_nrm[iv] = n_bar
        hit_sid[iv] = dom_sid

    return hit_pts.reshape(H, W, 3), hit_nrm.reshape(H, W, 3), hit_sid.reshape(H, W), valid.reshape(H, W)


def project_dominant_sheet_mls(
    q_xyz: np.ndarray,
    src_pts: np.ndarray,
    src_nrm: np.ndarray,
    src_sid: np.ndarray,
    tree: cKDTree,
    k_mls: int = 12,
    sigma_vx: float = 4.5,
    max_dist_vx: float = 12.0,
    dom_frac: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Same-sheet MLS projection preferring the single dominant sheet when it covers >= `dom_frac`."""
    p0, n0, s0, v0 = _project_mls_same_sheet(
        q_xyz, src_pts, src_nrm, src_sid, tree, k_mls=k_mls, sigma_vx=sigma_vx, max_dist_vx=max_dist_vx
    )
    if not v0.any():
        return p0, n0, s0, v0
    vals, cnts = np.unique(s0[v0], return_counts=True)
    if len(vals) <= 1 or float(cnts.max()) / float(v0.sum()) < dom_frac:
        return p0, n0, s0, v0
    dom = int(vals[np.argmax(cnts)])
    m_dom = src_sid == dom
    p1, n1, s1, v1 = _project_mls_same_sheet(
        q_xyz,
        src_pts[m_dom],
        src_nrm[m_dom],
        src_sid[m_dom],
        cKDTree(src_pts[m_dom]),
        k_mls=k_mls,
        sigma_vx=sigma_vx,
        max_dist_vx=max_dist_vx,
    )
    fb = v0 & ~v1
    if fb.any():
        p1[fb] = p0[fb]
        n1[fb] = n0[fb]
        s1[fb] = s0[fb]
        v1[fb] = True
    return p1, n1, s1, v1


def sample_17_layer_isotropic_voronoi(
    ct: np.ndarray,
    query_xyz: np.ndarray,
    src_pts: np.ndarray,
    src_nrm: np.ndarray,
    src_sid: np.ndarray,
    adaptive_clamp: bool,
    recto_snap: bool = False,
    use_mls: bool = True,
    use_fairing: bool = True,
    use_dominant_sheet: bool = True,
    half_depth: int = 8,
    alpha: float = 0.49,
    mls_k: int = 12,
    mls_sigma: float = 4.5,
    snap_smooth_sigma: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Project `query_xyz` onto traced sheets, optionally snap to CT recto face, and sample an
    isotropic `2*half_depth+1`-layer stack with strict Voronoi half-cell clamping (`bleed = 0.00%`).
    """
    H, W, _ = query_xyz.shape
    src_pts_f = np.asarray(src_pts, dtype=np.float32)
    src_nrm_f = np.asarray(src_nrm, dtype=np.float32)
    src_sid_i = np.asarray(src_sid, dtype=np.int32)

    if use_fairing and use_mls and len(src_pts_f) >= 20:
        src_pts_f, src_nrm_f = fair_cloud_same_sheet(src_pts_f, src_nrm_f, src_sid_i)

    tree = cKDTree(src_pts_f)

    if use_mls:
        if use_dominant_sheet:
            hit_pts, hit_nrm, hit_sid, val_hw = project_dominant_sheet_mls(
                query_xyz, src_pts_f, src_nrm_f, src_sid_i, tree, k_mls=mls_k, sigma_vx=mls_sigma
            )
        else:
            hit_pts, hit_nrm, hit_sid, val_hw = _project_mls_same_sheet(
                query_xyz, src_pts_f, src_nrm_f, src_sid_i, tree, k_mls=mls_k, sigma_vx=mls_sigma
            )
    else:
        q_flat = query_xyz.reshape(-1, 3).astype(np.float32)
        ok_q = q_flat[:, 2] > 0
        dists, nn = tree.query(np.where(ok_q[:, None], q_flat, 0.0), k=1, distance_upper_bound=12.0)
        valid = ok_q & np.isfinite(dists)
        hit_pts = np.zeros((H, W, 3), dtype=np.float32)
        hit_nrm = np.zeros((H, W, 3), dtype=np.float32)
        hit_sid = np.full((H, W), -1, dtype=np.int32)
        val_hw = valid.reshape(H, W)
        hit_pts.reshape(-1, 3)[valid] = src_pts_f[nn[valid]]
        hit_nrm.reshape(-1, 3)[valid] = src_nrm_f[nn[valid]]
        hit_sid.reshape(-1)[valid] = src_sid_i[nn[valid]]

    iv = np.nonzero(val_hw)
    d_in_v, d_out_v = _compute_voronoi_clearance(
        hit_pts[iv], hit_nrm[iv], hit_sid[iv], src_pts_f, src_sid_i, tree
    )
    d_in_hw = np.full((H, W), 26.0, dtype=np.float32)
    d_out_hw = np.full((H, W), 26.0, dtype=np.float32)
    d_in_hw[iv] = d_in_v
    d_out_hw[iv] = d_out_v

    snap_shift_med = 0.0
    if recto_snap and len(iv[0]) > 0:
        snapped_pts, sh_map = snap_to_ct_recto_face(
            ct,
            hit_pts,
            hit_nrm,
            val_hw,
            d_in_hw=d_in_hw,
            d_out_hw=d_out_hw,
            smooth_sigma=snap_smooth_sigma,
        )
        snap_shift_med = float(np.median(sh_map[iv]))
        d_in_hw[iv] = np.maximum(1.5, d_in_hw[iv] + sh_map[iv])
        d_out_hw[iv] = np.maximum(1.5, d_out_hw[iv] - sh_map[iv])
        hit_pts = snapped_pts

    surf_dists = np.linalg.norm(hit_pts[iv] - query_xyz[iv], axis=1) if len(iv[0]) else np.array([np.nan])
    med_d = float(np.median(surf_dists))
    signed_d = np.sum((hit_pts[iv] - query_xyz[iv]) * hit_nrm[iv], axis=1) if len(iv[0]) else np.array([np.nan])
    med_signed = float(np.median(signed_d))

    raw_offsets = np.arange(-half_depth, half_depth + 1, dtype=np.float32)
    n_v = len(iv[0])
    d_in_eff = d_in_hw[iv]
    d_out_eff = d_out_hw[iv]
    if adaptive_clamp:
        lo_t = -alpha * d_in_eff
        hi_t = alpha * d_out_eff
        t_mat = np.clip(raw_offsets[None, :], lo_t[:, None], hi_t[:, None])
    else:
        t_mat = np.broadcast_to(raw_offsets[None, :], (n_v, len(raw_offsets))).copy()

    bleed = (t_mat < -0.5 * d_in_eff[:, None]) | (t_mat > 0.5 * d_out_eff[:, None])
    bleed_frac = float(bleed.mean()) if bleed.size else 0.0

    Z, Y, X = ct.shape
    ct_f = ct.astype(np.float32, copy=False)
    p_v = hit_pts[iv]
    n_v_vec = hit_nrm[iv]
    stack = np.zeros((len(raw_offsets), H, W), dtype=np.float32)
    for si in range(len(raw_offsets)):
        pts_s = p_v + t_mat[:, si : si + 1] * n_v_vec
        coords = np.stack(
            [
                np.clip(pts_s[:, 2], 0.0, Z - 1.001),
                np.clip(pts_s[:, 1], 0.0, Y - 1.001),
                np.clip(pts_s[:, 0], 0.0, X - 1.001),
            ],
            axis=0,
        )
        stack[si][iv] = map_coordinates(ct_f, coords, order=1, mode="nearest")

    stats = {
        "surf_dist_med_vx": round(med_d, 3),
        "signed_offset_med_vx": round(med_signed, 3),
        "snap_shift_med_vx": round(snap_shift_med, 3),
        "bleed_frac": round(bleed_frac, 4),
    }
    return stack, val_hw, stats


def _estimate_grid_normals(xyz: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Estimate smooth unit normals on a `(H, W, 3)` sheet grid using valid finite differences."""
    H, W, _ = xyz.shape
    nrm = np.zeros((H, W, 3), dtype=np.float32)
    if H < 2 or W < 2 or int(valid.sum()) < 4:
        return nrm

    du = np.zeros_like(xyz, dtype=np.float32)
    dv = np.zeros_like(xyz, dtype=np.float32)
    has_u = np.zeros((H, W), dtype=bool)
    has_v = np.zeros((H, W), dtype=bool)

    both_u = valid[:, :-2] & valid[:, 2:]
    du[:, 1:-1][both_u] = 0.5 * (xyz[:, 2:][both_u] - xyz[:, :-2][both_u])
    has_u[:, 1:-1] |= both_u
    fwd_u = ~has_u[:, :-1] & valid[:, :-1] & valid[:, 1:]
    du[:, :-1][fwd_u] = xyz[:, 1:][fwd_u] - xyz[:, :-1][fwd_u]
    has_u[:, :-1] |= fwd_u
    bwd_u = ~has_u[:, 1:] & valid[:, 1:] & valid[:, :-1]
    du[:, 1:][bwd_u] = xyz[:, 1:][bwd_u] - xyz[:, :-1][bwd_u]
    has_u[:, 1:] |= bwd_u

    both_v = valid[:-2, :] & valid[2:, :]
    dv[1:-1, :][both_v] = 0.5 * (xyz[2:, :][both_v] - xyz[:-2, :][both_v])
    has_v[1:-1, :] |= both_v
    fwd_v = ~has_v[:-1, :] & valid[:-1, :] & valid[1:, :]
    dv[:-1, :][fwd_v] = xyz[1:, :][fwd_v] - xyz[:-1, :][fwd_v]
    has_v[:-1, :] |= fwd_v
    bwd_v = ~has_v[1:, :] & valid[1:, :] & valid[:-1, :]
    dv[1:, :][bwd_v] = xyz[1:, :][bwd_v] - xyz[:-1, :][bwd_v]
    has_v[1:, :] |= bwd_v

    ok = valid & has_u & has_v
    cr = np.cross(du, dv)
    ln = np.linalg.norm(cr, axis=-1, keepdims=True)
    good = ok & (ln[..., 0] > 1e-6)
    nrm[good] = cr[good] / ln[good]
    return nrm


def _discover_tifxyz_dirs(target: Path) -> list[Path]:
    """Return sorted VC3D tifxyz directories inside `target` (or `[target]` itself)."""
    if (target / "meta.json").exists() and (target / "z.tif").exists():
        return [target]
    return sorted({f.parent for f in target.rglob("meta.json") if (f.parent / "z.tif").exists()})


def _load_extra_channels(sheet_dir: Path, valid_shape: tuple[int, int]) -> dict[str, np.ndarray]:
    import tifffile

    extras: dict[str, np.ndarray] = {}
    for p in sorted(sheet_dir.glob("*.tif")):
        stem = p.stem
        if stem in ("x", "y", "z"):
            continue
        arr = tifffile.imread(p)
        if arr.shape == valid_shape:
            extras[stem] = arr
    return extras


def refine_tifxyz_directory(
    tifxyz_dir: str | Path,
    ct: np.ndarray,
    lo_xyz: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0),
    out_dir: str | Path = "refined",
    recto_snap: bool = True,
    half_layers: int = 8,
    mls_k: int = 12,
    mls_sigma: float = 4.5,
    alpha: float = 0.49,
    snap_smooth_sigma: float = 12.0,
    use_fairing: bool = True,
) -> dict[str, Any]:
    """Refine any VC3D `tifxyz` directory or multi-sheet folder against a CT subvolume.

    Writes refined `tifxyz/`, Voronoi-clamped `(2*half_layers+1)` stacks, preview PNG/TIF
    images, and `refine_report.json` under `out_dir`.
    """
    import tifffile

    if half_layers < 0 or mls_k < 1 or mls_sigma <= 0 or not (0.0 < alpha < 0.5):
        raise ValueError("Invalid refine parameters: require half_layers>=0, mls_k>=1, mls_sigma>0, 0<alpha<0.5")
    if ct.ndim != 3 or ct.size == 0:
        raise ValueError(f"Expected nonempty 3D CT array, got shape {ct.shape}")

    src_root = Path(tifxyz_dir)
    out_root = Path(out_dir)
    sheet_dirs = _discover_tifxyz_dirs(src_root)
    if not sheet_dirs:
        raise FileNotFoundError(f"No VC3D tifxyz directories found under {src_root}")

    lo = np.asarray(lo_xyz, dtype=np.float32)
    Z, Y, X = ct.shape
    bounds_hi = np.array([X - 1.0, Y - 1.0, Z - 1.0], dtype=np.float32)

    loaded_sheets: list[dict[str, Any]] = []
    pts_cloud_parts: list[np.ndarray] = []
    nrm_cloud_parts: list[np.ndarray] = []
    sid_cloud_parts: list[np.ndarray] = []

    for idx, sd in enumerate(sheet_dirs):
        try:
            xyz_g, valid, meta = read_tifxyz(sd)
        except Exception:
            continue
        if int(valid.sum()) < 4:
            continue
        xyz_l = xyz_g.copy()
        xyz_l[valid] = xyz_g[valid] - lo[None, :]
        nrm = _estimate_grid_normals(xyz_l, valid)
        n_ok = valid & (np.linalg.norm(nrm, axis=-1) > 0.5)
        in_ct = (
            n_ok
            & (xyz_l[..., 0] >= 0.0)
            & (xyz_l[..., 0] <= bounds_hi[0])
            & (xyz_l[..., 1] >= 0.0)
            & (xyz_l[..., 1] <= bounds_hi[1])
            & (xyz_l[..., 2] >= 0.0)
            & (xyz_l[..., 2] <= bounds_hi[2])
        )
        rel_name = sd.name if sd == src_root else str(sd.relative_to(src_root)).replace("/", "__")
        loaded_sheets.append(
            {
                "sheet_id": idx,
                "name": rel_name,
                "src_dir": sd,
                "xyz_g": xyz_g,
                "xyz_l": xyz_l,
                "valid": valid,
                "in_ct": in_ct,
                "nrm": nrm,
                "meta": meta,
                "extras": _load_extra_channels(sd, valid.shape),
            }
        )
        if in_ct.any():
            pts_cloud_parts.append(xyz_l[in_ct].astype(np.float32))
            nrm_cloud_parts.append(nrm[in_ct].astype(np.float32))
            sid_cloud_parts.append(np.full(int(in_ct.sum()), idx, dtype=np.int32))

    if not loaded_sheets:
        raise ValueError(f"No valid tifxyz sheets with >=4 nodes found under {src_root}")

    if pts_cloud_parts:
        all_pts = np.concatenate(pts_cloud_parts, axis=0)
        all_nrm = np.concatenate(nrm_cloud_parts, axis=0)
        all_sid = np.concatenate(sid_cloud_parts, axis=0)
        if use_fairing and len(all_pts) >= 20:
            all_pts, all_nrm = fair_cloud_same_sheet(all_pts, all_nrm, all_sid)
        cloud_tree = cKDTree(all_pts)
    else:
        all_pts = np.zeros((0, 3), dtype=np.float32)
        all_nrm = np.zeros((0, 3), dtype=np.float32)
        all_sid = np.zeros((0,), dtype=np.int32)
        cloud_tree = None

    tif_out = out_root / "tifxyz"
    stk_out = out_root / "stacks"
    prv_out = out_root / "previews"
    tif_out.mkdir(parents=True, exist_ok=True)
    stk_out.mkdir(parents=True, exist_ok=True)
    prv_out.mkdir(parents=True, exist_ok=True)

    raw_offsets = np.arange(-half_layers, half_layers + 1, dtype=np.float32)
    ct_f = ct.astype(np.float32, copy=False)

    bleed_before_vals: list[float] = []
    bleed_after_vals: list[float] = []
    bleed_weights: list[int] = []
    snap_shifts_all: list[np.ndarray] = []
    d_in_all: list[np.ndarray] = []
    d_out_all: list[np.ndarray] = []
    sheet_reports: list[dict[str, Any]] = []

    for sh in loaded_sheets:
        idx = sh["sheet_id"]
        xyz_g = sh["xyz_g"].copy()
        xyz_l = sh["xyz_l"]
        valid = sh["valid"]
        in_ct = sh["in_ct"]
        H, W = valid.shape
        meta = sh["meta"]
        step_vx = 1.0 / float(meta["scale"][0])

        n_in = int(in_ct.sum())
        if n_in > 0 and cloud_tree is not None:
            # Query within the same sheet so sheets never mix during smoothing
            m_self = all_sid == idx
            if m_self.any():
                self_pts = all_pts[m_self]
                self_nrm = all_nrm[m_self]
                self_sid = all_sid[m_self]
                # Adaptive search radius covers sparse external meshes (e.g. 20-vx Villa grids)
                search_r = max(12.0, 1.5 * step_vx)
                hit_pts, hit_nrm, hit_sid, hit_val = _project_mls_same_sheet(
                    np.where(in_ct[..., None], xyz_l, -1.0),
                    self_pts,
                    self_nrm,
                    self_sid,
                    cKDTree(self_pts),
                    k_mls=mls_k,
                    sigma_vx=max(mls_sigma, 0.5 * step_vx),
                    max_dist_vx=search_r,
                )
            else:
                hit_pts, hit_nrm, hit_sid, hit_val = (
                    xyz_l.copy(),
                    sh["nrm"].copy(),
                    np.full((H, W), idx, dtype=np.int32),
                    in_ct.copy(),
                )
            hit_val &= in_ct
            iv = np.nonzero(hit_val)

            d_in_v, d_out_v = _compute_voronoi_clearance(
                hit_pts[iv], hit_nrm[iv], hit_sid[iv], all_pts, all_sid, cloud_tree
            )
            d_in_hw = np.full((H, W), 26.0, dtype=np.float32)
            d_out_hw = np.full((H, W), 26.0, dtype=np.float32)
            d_in_hw[iv] = d_in_v
            d_out_hw[iv] = d_out_v

            if recto_snap and len(iv[0]) > 0:
                sn_pts, sh_map = snap_to_ct_recto_face(
                    ct_f,
                    hit_pts,
                    hit_nrm,
                    hit_val,
                    d_in_hw=d_in_hw,
                    d_out_hw=d_out_hw,
                    smooth_sigma=snap_smooth_sigma,
                )
                sh_iv = sh_map[iv]
                snap_shifts_all.append(sh_iv)
                snap_med = float(np.median(sh_iv))
                d_in_eff = np.maximum(1.5, d_in_v + sh_iv)
                d_out_eff = np.maximum(1.5, d_out_v - sh_iv)
                hit_pts = sn_pts
            else:
                snap_med = 0.0
                d_in_eff = d_in_v
                d_out_eff = d_out_v

            d_in_all.append(d_in_eff)
            d_out_all.append(d_out_eff)

            unclamped = np.broadcast_to(raw_offsets[None, :], (len(iv[0]), len(raw_offsets)))
            b_before = float(((unclamped < -0.5 * d_in_eff[:, None]) | (unclamped > 0.5 * d_out_eff[:, None])).mean())
            t_mat = np.clip(raw_offsets[None, :], -alpha * d_in_eff[:, None], alpha * d_out_eff[:, None])
            b_after = float(((t_mat < -0.5 * d_in_eff[:, None]) | (t_mat > 0.5 * d_out_eff[:, None])).mean())

            bleed_before_vals.append(b_before * len(iv[0]))
            bleed_after_vals.append(b_after * len(iv[0]))
            bleed_weights.append(len(iv[0]))

            stack = np.zeros((len(raw_offsets), H, W), dtype=np.float32)
            p_v = hit_pts[iv]
            n_v = hit_nrm[iv]
            for si in range(len(raw_offsets)):
                pts_s = p_v + t_mat[:, si : si + 1] * n_v
                coords = np.stack(
                    [
                        np.clip(pts_s[:, 2], 0.0, Z - 1.001),
                        np.clip(pts_s[:, 1], 0.0, Y - 1.001),
                        np.clip(pts_s[:, 0], 0.0, X - 1.001),
                    ],
                    axis=0,
                )
                stack[si][iv] = map_coordinates(ct_f, coords, order=1, mode="nearest")

            # Write compact uint8 anti-bleed stack and preview image
            stack_u8 = np.clip(np.rint(stack), 0, 255).astype(np.uint8) if ct.dtype == np.uint8 else stack
            np.save(stk_out / f"{sh['name']}_stack.npy", stack_u8)

            mid = stack[half_layers]
            if np.any(hit_val):
                lo_p, hi_p = np.percentile(mid[hit_val], [2, 98])
                prev = np.where(hit_val, np.clip((mid - lo_p) / max(1e-3, hi_p - lo_p), 0.0, 1.0), 0.0)
            else:
                prev = np.zeros((H, W), dtype=np.float32)
            tifffile.imwrite(
                prv_out / f"{sh['name']}_preview.tif",
                np.clip(np.rint(prev * 255.0), 0, 255).astype(np.uint8),
                photometric="minisblack",
                compression="zlib",
            )

            # Update global coordinates for refined in-crop nodes (keep out-of-crop nodes intact)
            xyz_g[iv] = hit_pts[iv] + lo[None, :]
            s_din_med = float(np.median(d_in_eff))
            s_dout_med = float(np.median(d_out_eff))
            s_n_ref = int(len(iv[0]))
        else:
            b_before = 0.0
            b_after = 0.0
            snap_med = 0.0
            s_din_med = 0.0
            s_dout_med = 0.0
            s_n_ref = 0

        extra_meta = {
            k: v
            for k, v in meta.items()
            if k not in ("format", "uuid", "type", "scale", "bbox", "shape_hw", "valid_nodes")
        }
        write_tifxyz(
            tif_out / sh["name"],
            xyz_g,
            valid,
            step_vx=step_vx,
            extra_channels=sh["extras"] or None,
            name=sh["name"],
            metadata=extra_meta or None,
        )
        sheet_reports.append(
            {
                "name": sh["name"],
                "shape_hw": [int(H), int(W)],
                "valid_nodes": int(valid.sum()),
                "refined_in_ct_nodes": s_n_ref,
                "bleed_before": round(b_before, 4),
                "bleed_after": round(b_after, 4),
                "median_snap_shift_vx": round(snap_med, 3),
                "d_in_med_vx": round(s_din_med, 3),
                "d_out_med_vx": round(s_dout_med, 3),
            }
        )

    tot_w = max(1, sum(bleed_weights))
    d_in_cat = np.concatenate(d_in_all) if d_in_all else np.array([], dtype=np.float32)
    d_out_cat = np.concatenate(d_out_all) if d_out_all else np.array([], dtype=np.float32)
    sh_cat = np.concatenate(snap_shifts_all) if snap_shifts_all else np.array([], dtype=np.float32)

    def _pstats(arr: np.ndarray) -> dict[str, float]:
        if arr.size == 0:
            return {"p10": 0.0, "med": 0.0, "p90": 0.0}
        p10, p50, p90 = np.percentile(arr, [10, 50, 90])
        return {"p10": round(float(p10), 3), "med": round(float(p50), 3), "p90": round(float(p90), 3)}

    report: dict[str, Any] = {
        "tifxyz_dir": str(src_root),
        "out_dir": str(out_root),
        "ct_shape_zyx": [int(Z), int(Y), int(X)],
        "lo_xyz": [float(v) for v in lo],
        "recto_snap": bool(recto_snap),
        "half_layers": int(half_layers),
        "num_layers": int(2 * half_layers + 1),
        "mls_k": int(mls_k),
        "mls_sigma": float(mls_sigma),
        "alpha": float(alpha),
        "valid_sheet_count": len(sheet_reports),
        "refined_node_count": int(sum(bleed_weights)),
        "bleed_before": round(float(sum(bleed_before_vals) / tot_w), 4) if bleed_weights else 0.0,
        "bleed_after": round(float(sum(bleed_after_vals) / tot_w), 4) if bleed_weights else 0.0,
        "median_snap_shift_vx": round(float(np.median(sh_cat)), 3) if sh_cat.size else 0.0,
        "clearance": {
            "d_in_vx": _pstats(d_in_cat),
            "d_out_vx": _pstats(d_out_cat),
        },
        "sheets": sheet_reports,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "refine_report.json").write_text(json.dumps(report, indent=2))
    return report
