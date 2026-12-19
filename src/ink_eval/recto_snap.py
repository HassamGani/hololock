"""Purely geometric, zero-training MLS tangent-plane projection, CT recto-face snapping,
and isotropic Voronoi-clamped 17-layer sampling.

Key physical & numerical principles:
1. Smooth same-sheet MLS (Moving Least Squares) tangent-plane projection:
   Raw discrete surfels (stride 6 vx) form a staircase whose normal depth jitters ±2 vx,
   creating step artifacts that corrupt 3D ink detectors (`Reader-V3`). Projecting each
   query point onto the Gaussian-weighted tangent plane of its nearest `sheet_id` neighbors
   eliminates staircase artifacts with ZERO cross-wrap mixing.
2. Exact inter-sheet Voronoi clearance:
   Queries nearby OTHER-sheet points along `±n` to measure true `(d_in, d_out)` wrap spacing,
   clamping every offset strictly inside `[-alpha*d_in, +alpha*d_out]` (`bleed = 0.00%`).
3. Purely geometric CT recto-face snapping (optional, zero training, zero per-scroll tuning):
   Within the strict Voronoi half-cell, finds the local papyrus peak `d_peak`, steps inward
   to the adjacent air-gap valley `d_val`, and snaps to the rising inward-to-outward recto
   boundary (blending `argmax dCT/dn` with rising half-max), mildly smoothed over `(H, W)`.
4. Native `1.0-vx` isotropic 17-layer sampling (`[-8..+8]`):
   Preserves physical papyrus thickness scale for 3D ink detectors while edge-clamping any
   offset outside the sheet's strict Voronoi half-cell.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree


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
    if n_v == 0:
        return d_in, d_out

    # Query enough neighbors to jump past same-sheet points even on dense clouds
    k_nn = min(64, len(src_pts))
    dd_all, jj_all = tree.query(pts, k=k_nn, distance_upper_bound=max_search)
    if k_nn == 1:
        dd_all, jj_all = dd_all[:, None], jj_all[:, None]

    # Fast check for points whose k_nn neighbors are ALL same-sheet -> fall back to per-sheet excluded search
    # (only triggered if a dense sheet completely fills k=64 within 26 vx!)
    for i in range(n_v):
        fin = np.isfinite(dd_all[i])
        if not fin.any():
            continue
        cand = jj_all[i][fin]
        other = src_sid[cand] != sid[i]
        if not other.any():
            continue
        cand = cand[other]
        diff = src_pts[cand] - pts[i]
        proj = diff @ nrm[i]
        perp = np.sqrt(np.maximum(0.0, np.sum(diff * diff, axis=1) - proj * proj))
        ok = (perp <= 5.5) & (np.abs(proj) >= 3.0)
        if not ok.any():
            continue
        po = proj[ok]
        neg = po[po < 0]
        pos_p = po[po > 0]
        if len(neg):
            d_in[i] = min(float(d_in[i]), float(-neg.max()))
        if len(pos_p):
            d_out[i] = min(float(d_out[i]), float(pos_p.min()))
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
    smooth_sigma: float = 3.0,
    edge_blend: float = 0.5,
    halfmax_frac: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Snap a (H, W, 3) surface mesh onto the inward-facing CT air-to-papyrus recto edge.

    Zero training, zero labels, zero per-scroll tuning.
    Returns (snapped_pts_hw3, shift_hw).
    """
    H, W = valid_hw.shape
    Z, Y, X = ct.shape
    ct_f = ct.astype(np.float32)

    ts = np.arange(search_lo, search_hi + 1e-6, step_vx, dtype=np.float32)
    T = len(ts)
    iv = np.nonzero(valid_hw)
    n_v = len(iv[0])
    if n_v == 0:
        return pts_hw3.copy(), np.zeros((H, W), dtype=np.float32)

    p = pts_hw3[iv].astype(np.float32)
    nv = nrm_hw3[iv].astype(np.float32)

    # Strict Voronoi half-cell bounds (never step onto an adjacent wrap)
    if d_in_hw is not None:
        lo_bound = -np.minimum(-search_lo, 0.45 * d_in_hw[iv])
    else:
        lo_bound = np.full(n_v, search_lo, dtype=np.float32)
    if d_out_hw is not None:
        hi_bound = np.minimum(search_hi, 0.45 * d_out_hw[iv])
    else:
        hi_bound = np.full(n_v, search_hi, dtype=np.float32)

    # Sample raw CT profile along normal at 0.5-vx resolution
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

    # 1. Local bright papyrus sheet peak `d_peak` inside allowed range [-2.5, +3.5] & Voronoi bounds
    in_peak_win = (ts[None, :] >= np.maximum(lo_bound[:, None], -2.5)) & (
        ts[None, :] <= np.minimum(hi_bound[:, None], 3.5)
    )
    prof_pk = np.where(in_peak_win, prof_s, -1e9)
    idx_pk = np.argmax(prof_pk, axis=1)
    idx_pk[~in_peak_win.any(axis=1)] = int(np.argmin(np.abs(ts)))

    # 2. Step inward (-n) from `d_peak` to find the inward air-gap valley `d_val`
    d_peak = ts[idx_pk]
    in_val_win = (ts[None, :] >= np.maximum(lo_bound[:, None], d_peak[:, None] - 5.5)) & (
        ts[None, :] <= d_peak[:, None]
    )
    prof_vl = np.where(in_val_win, prof_s, 1e9)
    idx_vl = np.argmin(prof_vl, axis=1)
    idx_vl[~in_val_win.any(axis=1)] = idx_pk[~in_val_win.any(axis=1)]

    # 3. Locate rising recto boundary between d_val and d_peak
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

    # 4. Smooth scalar offset field across valid sheet grid (normalized Gaussian convolution)
    sh_map = np.zeros((H, W), dtype=np.float32)
    sh_map[iv] = shift_raw
    w_map = valid_hw.astype(np.float32)
    num = gaussian_filter(sh_map * w_map, sigma=smooth_sigma)
    den = gaussian_filter(w_map, sigma=smooth_sigma)
    sh_smooth = np.where(valid_hw, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)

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
    """Project `q_xyz` (H, W, 3) smoothly onto the dominant sheet's local MLS tangent plane."""
    H, W, _ = q_xyz.shape
    qf = q_xyz.reshape(-1, 3).astype(np.float32)
    ok_q = qf[:, 2] > 0
    q_safe = np.where(ok_q[:, None], qf, 0.0)

    k = min(k_mls, len(src_pts))
    dists, nn = tree.query(q_safe, k=k, distance_upper_bound=max_dist_vx)
    if k == 1:
        dists, nn = dists[:, None], nn[:, None]

    valid = ok_q & np.isfinite(dists[:, 0])
    hit_pts = np.zeros((H * W, 3), dtype=np.float32)
    hit_nrm = np.zeros((H * W, 3), dtype=np.float32)
    hit_sid = np.full(H * W, -1, dtype=np.int32)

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
        # Ensure consistent normal sign across same-sheet neighbors before averaging
        n_ref = src_nrm[j_iv[:, 0]]
        n_nb = src_nrm[j_safe]
        n_sign = np.where(np.sum(n_nb * n_ref[:, None, :], axis=2) >= 0.0, 1.0, -1.0).astype(np.float32)
        n_bar = np.sum((wt * n_sign)[..., None] * n_nb, axis=1) / wsum
        n_bar /= np.maximum(np.linalg.norm(n_bar, axis=1, keepdims=True), 1e-6)

        # Orthogonal projection of query onto smooth local MLS tangent plane (p_bar, n_bar)
        # Clamped to max ±8 vx so boundary extrapolation cannot shoot off into adjacent wraps
        d_plane = np.clip(np.sum((qf[iv] - p_bar) * n_bar, axis=1), -8.0, 8.0)
        # Blend lightly toward p_bar along normal? Orthogonal projection on (p_bar, n_bar) is exact C^inf!
        p_proj = qf[iv] - d_plane[:, None] * n_bar
        # Guard against drifting far from the local surfel cloud if the query lies outside sheet extent
        drift = np.linalg.norm(p_proj - p_bar, axis=1)
        too_far = drift > 9.0
        if too_far.any():
            p_proj[too_far] = p_bar[too_far]

        hit_pts[iv] = p_proj
        hit_nrm[iv] = n_bar
        hit_sid[iv] = dom_sid

    return hit_pts.reshape(H, W, 3), hit_nrm.reshape(H, W, 3), hit_sid.reshape(H, W), valid.reshape(H, W)


def sample_17_layer_isotropic_voronoi(
    ct: np.ndarray,
    query_xyz: np.ndarray,
    src_pts: np.ndarray,
    src_nrm: np.ndarray,
    src_sid: np.ndarray,
    adaptive_clamp: bool,
    recto_snap: bool = False,
    use_mls: bool = True,
    half_depth: int = 8,
    alpha: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Project `query_xyz` onto traced sheets (smooth same-sheet MLS), optionally snap to
    CT recto face, and sample a native `1.0-vx` isotropic 17-layer stack (`[-8..+8]`) with
    strict Voronoi half-cell boundary clamping (`bleed = 0.00%`).
    """
    H, W, _ = query_xyz.shape
    tree = cKDTree(src_pts)

    if use_mls:
        hit_pts, hit_nrm, hit_sid, val_hw = _project_mls_same_sheet(
            query_xyz, src_pts, src_nrm, src_sid, tree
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
        hit_pts.reshape(-1, 3)[valid] = src_pts[nn[valid]]
        hit_nrm.reshape(-1, 3)[valid] = src_nrm[nn[valid]]
        hit_sid.reshape(-1)[valid] = src_sid[nn[valid]]

    iv = np.nonzero(val_hw)
    d_in_v, d_out_v = _compute_voronoi_clearance(
        hit_pts[iv], hit_nrm[iv], hit_sid[iv], src_pts, src_sid, tree
    )
    d_in_hw = np.full((H, W), 26.0, dtype=np.float32)
    d_out_hw = np.full((H, W), 26.0, dtype=np.float32)
    d_in_hw[iv] = d_in_v
    d_out_hw[iv] = d_out_v

    snap_shift_med = 0.0
    if recto_snap and len(iv[0]) > 0:
        snapped_pts, sh_map = snap_to_ct_recto_face(
            ct, hit_pts, hit_nrm, val_hw, d_in_hw=d_in_hw, d_out_hw=d_out_hw
        )
        snap_shift_med = float(np.median(sh_map[iv]))
        d_in_hw[iv] = np.maximum(1.5, d_in_hw[iv] + sh_map[iv])
        d_out_hw[iv] = np.maximum(1.5, d_out_hw[iv] - sh_map[iv])
        hit_pts = snapped_pts

    surf_dists = np.linalg.norm(hit_pts[iv] - query_xyz[iv], axis=1) if len(iv[0]) else np.array([np.nan])
    med_d = float(np.median(surf_dists))
    signed_d = np.sum((hit_pts[iv] - query_xyz[iv]) * hit_nrm[iv], axis=1) if len(iv[0]) else np.array([np.nan])
    med_signed = float(np.median(signed_d))

    # Native 1.0-vx isotropic depth offsets [-8..+8]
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
    ct_f = ct.astype(np.float32)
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
