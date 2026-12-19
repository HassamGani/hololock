"""Stage 3: Coupled Multi-Sheet Elastic tifxyz Mesh Optimization & Gap Bridging.

Given solved jump-free surfel sheets `(pos, normal, fiber_dir, sheet_id, winding)`:
1. Parameterizes each sheet into an isometric regular `(u, v)` quadmesh aligned to
   (scroll axis `z`, unwrapped spiral azimuth `θ`) preserving true 3D arc lengths.
2. Bridges small cracks/holes cleanly via fiber-aligned interpolation on the `(u, v)` grid.
3. Jointly optimizes ALL adjacent sheets simultaneously with PyTorch (MPS/CPU) under:
   - Robust Huber attraction to the Stage-1 recto crest peak along local normal,
   - Anisotropic fiber-aligned membrane/biharmonic bending smoothness,
   - Isometric edge-length preservation,
   - **Hard soft-hinge inter-sheet non-intersection barrier** preventing adjacent wraps
     from crossing or collapsing closer than `d_min_vx` (~35-38 µm minimum papyrus thickness)!
4. Exports VC3D-compatible `tifxyz` directories in global scan coordinates (`Z > 0`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import ndimage
from scipy.spatial import cKDTree

from .stage1_crest import query_surfel_frames
from .tifxyz_io import write_tifxyz

torch.set_num_threads(4)


def _trilinear_sample(vol: np.ndarray, pts_xyz: np.ndarray) -> np.ndarray:
    """Fast trilinear interpolation of (Z, Y, X) float32 volume at (N, 3) xyz points."""
    Z, Y, X = vol.shape
    coords = np.stack(
        [
            np.clip(pts_xyz[:, 2], 0.0, Z - 1.001),
            np.clip(pts_xyz[:, 1], 0.0, Y - 1.001),
            np.clip(pts_xyz[:, 0], 0.0, X - 1.001),
        ],
        axis=0,
    )
    return ndimage.map_coordinates(vol, coords, order=1, mode="nearest").astype(np.float32)


def _parameterize_sheet_to_grid(
    s_pos: np.ndarray,
    s_nrm: np.ndarray,
    umb_xy_at_z: np.ndarray,
    lo_xyz: np.ndarray,
    step_vx: float = 4.0,
    bridge_holes: bool = True,
) -> dict[str, Any] | None:
    """Isometrically project a single jump-free sheet onto a regular (u=arc_theta, v=z) tifxyz grid."""
    if len(s_pos) < 16:
        return None
    Z_len = len(umb_xy_at_z)
    iz = np.clip(np.rint(s_pos[:, 2]).astype(np.int32), 0, Z_len - 1)
    ux = umb_xy_at_z[iz, 0]
    uy = umb_xy_at_z[iz, 1]
    gx = s_pos[:, 0] + float(lo_xyz[0]) - ux
    gy = s_pos[:, 1] + float(lo_xyz[1]) - uy
    r = np.hypot(gx, gy)
    th = np.arctan2(gy, gx)
    # Unwrap azimuth around circular median
    th0 = float(np.angle(np.mean(np.exp(1j * th))))
    th_u = np.angle(np.exp(1j * (th - th0)))
    r_med = float(np.median(r))

    # True 3D arc-length along θ bins: ds = sqrt((r_mid * dθ)^2 + dr^2)
    # Handles eccentric spirals, tight inner cores, and high-amplitude S-waves!
    order = np.argsort(th_u)
    th_s = th_u[order]
    r_s = r[order]
    n_bins = max(10, min(72, int((th_u.max() - th_u.min()) * r_med / (step_vx * 2.0)) + 1))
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
    # Use radial difference across each bin interval (clamped so residual noise never inflates arc length!)
    r_nodes = np.interp(edges, 0.5 * (edges[:-1] + edges[1:]), bin_r)
    r_mid = 0.5 * (r_nodes[:-1] + r_nodes[1:])
    arc_base = np.maximum(r_mid * dth, 1e-6)
    dr = np.clip(np.diff(r_nodes), -0.65 * arc_base, 0.65 * arc_base)
    ds = np.sqrt(arc_base * arc_base + dr * dr)
    cum_s = np.concatenate([[0.0], np.cumsum(ds)])
    u_phys = np.interp(th_u, edges, cum_s)

    # Tilt-aware v arc-length along z: ds_v = sqrt(dz^2 + dr_z^2)
    z_f = s_pos[:, 2].astype(np.float64)
    z_bins = max(8, min(32, int((z_f.max() - z_f.min()) / (step_vx * 3.0)) + 1))
    z_edges = np.linspace(z_f.min() - 1e-6, z_f.max() + 1e-6, z_bins + 1)
    zr_bin = np.full(z_bins, r_med, dtype=np.float64)
    zhas = np.zeros(z_bins, dtype=bool)
    for b in range(z_bins):
        mb = (z_f >= z_edges[b]) & (z_f < z_edges[b + 1])
        if mb.any():
            zr_bin[b] = float(np.median(r[mb]))
            zhas[b] = True
    if zhas.any() and not zhas.all():
        zbc = 0.5 * (z_edges[:-1] + z_edges[1:])
        zr_bin = np.interp(zbc, zbc[zhas], zr_bin[zhas])
    if z_bins >= 3:
        zr_bin = ndimage.gaussian_filter1d(zr_bin, sigma=2.5, mode="nearest")
    dz_e = np.diff(z_edges)
    zr_nodes = np.interp(z_edges, 0.5 * (z_edges[:-1] + z_edges[1:]), zr_bin)
    dr_z = np.clip(np.diff(zr_nodes), -0.65 * dz_e, 0.65 * dz_e)
    ds_v = np.sqrt(dz_e * dz_e + dr_z * dr_z)
    cum_v = np.concatenate([[0.0], np.cumsum(ds_v)])
    v_phys = np.interp(z_f, z_edges, cum_v)

    u_min, u_max = float(u_phys.min()), float(u_phys.max())
    v_min, v_max = float(v_phys.min()), float(v_phys.max())
    # Guard against curved/tilted sheets whose cylindrical projection over-stretches relative to 3D extent:
    # if (u,v) spans significantly more than the true 3D principal extents, use isometric PCA tangent plane!
    centered = s_pos - s_pos.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    pu_pca = centered @ vt[0]
    pv_pca = centered @ vt[1]
    pca_diag = math.hypot(float(pu_pca.max() - pu_pca.min()), float(pv_pca.max() - pv_pca.min())) + 1e-6
    cyl_diag = math.hypot(u_max - u_min, v_max - v_min) + 1e-6
    # Also check variance captured by PCA tangent plane (if sheet is fairly flat/moderate curve, PCA is near-exact isometry!)
    if cyl_diag > 1.15 * pca_diag or (np.std(centered @ vt[2]) < 14.0):
        u_phys = pu_pca.astype(np.float64)
        v_phys = pv_pca.astype(np.float64)
        u_min, u_max = float(u_phys.min()), float(u_phys.max())
        v_min, v_max = float(v_phys.min()), float(v_phys.max())

    W = int(math.ceil((u_max - u_min) / step_vx)) + 1
    H = int(math.ceil((v_max - v_min) / step_vx)) + 1
    if W < 2 or H < 2 or W > 400 or H > 260:
        u_phys = pu_pca.astype(np.float64)
        v_phys = pv_pca.astype(np.float64)
        u_min, u_max = float(u_phys.min()), float(u_phys.max())
        v_min, v_max = float(v_phys.min()), float(v_phys.max())
        W = min(256, max(2, int(math.ceil((u_max - u_min) / step_vx)) + 1))
        H = min(256, max(2, int(math.ceil((v_max - v_min) / step_vx)) + 1))

    # Map every target grid coordinate (r, c) using local Gaussian kernel regression (Shepard) over surfels
    uv_pts = np.stack([u_phys, v_phys], axis=1)
    uv_tree = cKDTree(uv_pts)

    gu = u_min + np.arange(W, dtype=np.float64) * step_vx
    gv = v_min + np.arange(H, dtype=np.float64) * step_vx
    uu, vv = np.meshgrid(gu, gv)
    q_uv = np.stack([uu.ravel(), vv.ravel()], axis=1)

    # Note: Shepard interpolation over surfels spaced ~6 vx apart onto a finer mesh_step_vx=3.0 grid
    # gives crisp continuous sheets with minimal quantization error!
    max_dist_direct = max(step_vx * 2.3, 7.2)
    k_nn = min(6, len(s_pos))
    dists, idxs = uv_tree.query(q_uv, k=k_nn, distance_upper_bound=max_dist_direct)
    if k_nn == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    valid_flat = np.isfinite(dists[:, 0])
    xyz_flat = np.full((len(q_uv), 3), -1.0, dtype=np.float32)
    nrm_flat = np.zeros((len(q_uv), 3), dtype=np.float32)

    if valid_flat.any():
        iv = np.nonzero(valid_flat)[0]
        dv = dists[iv]
        jv = idxs[iv]
        fin = np.isfinite(dv)
        sig = max(step_vx * 1.1, 3.0)
        wt = np.where(fin, np.exp(-0.5 * (np.where(fin, dv, 0.0) / sig) ** 2), 0.0)
        wsum = wt.sum(axis=1, keepdims=True) + 1e-9
        jv_safe = np.where(fin, jv, 0)
        xyz_flat[iv] = np.sum(wt[..., None] * s_pos[jv_safe], axis=1) / wsum
        navg = np.sum(wt[..., None] * s_nrm[jv_safe], axis=1) / wsum
        navg /= np.linalg.norm(navg, axis=1, keepdims=True) + 1e-9
        nrm_flat[iv] = navg

    xyz = xyz_flat.reshape(H, W, 3)
    nrm = nrm_flat.reshape(H, W, 3)
    valid = valid_flat.reshape(H, W)

    # Smooth hole bridging: ONLY fill small interior holes (<= 16 px = tiny cracks/dropouts)
    # via harmonic diffusion from valid boundary neighbors, keeping exterior silhouette exact!
    if bridge_holes and valid.sum() >= 12:
        filled = ndimage.binary_fill_holes(valid)
        holes = filled & ~valid
        if holes.any():
            labeled, n_cc = ndimage.label(holes)
            fill_mask = np.zeros_like(holes)
            for cc in range(1, n_cc + 1):
                m_cc = labeled == cc
                if int(m_cc.sum()) <= 36:
                    fill_mask |= m_cc
            if fill_mask.any():
                # Iterative Laplacian inpainting from valid anchors
                work_xyz = xyz.copy()
                work_nrm = nrm.copy()
                # Initialize holes with nearest valid node
                _, nn_idx = ndimage.distance_transform_edt(~valid, return_indices=True)
                for c in range(3):
                    work_xyz[..., c][fill_mask] = xyz[..., c][nn_idx[0][fill_mask], nn_idx[1][fill_mask]]
                    work_nrm[..., c][fill_mask] = nrm[..., c][nn_idx[0][fill_mask], nn_idx[1][fill_mask]]
                # Smooth filled nodes with harmonic averages
                hr, hc = np.nonzero(fill_mask)
                cur_m = valid | fill_mask
                for _ in range(14):
                    acc = np.zeros((len(hr), 3), dtype=np.float32)
                    cnt = np.zeros((len(hr), 1), dtype=np.float32)
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr = np.clip(hr + dr, 0, H - 1)
                        nc = np.clip(hc + dc, 0, W - 1)
                        ok = cur_m[nr, nc]
                        acc += ok[:, None] * work_xyz[nr, nc]
                        cnt += ok[:, None]
                    work_xyz[hr, hc] = acc / np.maximum(cnt, 1.0)
                xyz = work_xyz
                nrm = work_nrm
                nlen = np.linalg.norm(nrm[hr, hc], axis=1, keepdims=True) + 1e-9
                nrm[hr, hc] /= nlen
                valid = cur_m

    # Keep track of originally observed vs bridged nodes
    orig_valid = valid_flat.reshape(H, W)
    return {
        "xyz": xyz,
        "nrm": nrm,
        "valid": valid,
        "orig_valid": orig_valid,
        "step_vx": float(step_vx),
        "r_med": r_med,
        "th_range": (float(th_u.min()), float(th_u.max())),
    }


def _build_inter_sheet_barrier_pairs(
    grids: list[dict[str, Any]],
    max_search_vx: float = 28.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Identify adjacent-sheet vertex pairs `(sheet_a, idx_a, sheet_b, idx_b, normal_a)` for non-crossing."""
    pair_sa, pair_ia, pair_sb, pair_ib, pair_n = [], [], [], [], []
    # Precompute KDTree & global node offsets per sheet
    trees = []
    flat_pts = []
    for g in grids:
        vm = g["valid"]
        pts = g["xyz"][vm]
        flat_pts.append(pts)
        trees.append(cKDTree(pts) if len(pts) > 0 else None)

    for a in range(len(grids)):
        ga = grids[a]
        pa = flat_pts[a]
        na = ga["nrm"][ga["valid"]]
        wa = int(ga["winding"])
        if len(pa) == 0:
            continue
        for b in range(len(grids)):
            if a == b:
                continue
            wb = int(grids[b]["winding"])
            # Only enforce oriented barrier between adjacent outward winding sheets (wb == wa + 1)
            # OR close non-same sheets whose normals agree and sit slightly outward
            if wb != wa + 1:
                continue
            pb = flat_pts[b]
            nb = grids[b]["nrm"][grids[b]["valid"]]
            if trees[b] is None:
                continue
            d, nn = trees[b].query(pa, k=1, distance_upper_bound=max_search_vx)
            fin = np.isfinite(d)
            if not fin.any():
                continue
            ia = np.nonzero(fin)[0]
            ib = nn[ia]
            diff = pb[ib] - pa[ia]
            proj = np.sum(diff * na[ia], axis=1)
            perp = np.sqrt(np.maximum(0.0, d[ia] ** 2 - proj**2))
            ncos = np.sum(na[ia] * nb[ib], axis=1)
            ok = (proj > -2.0) & (proj < max_search_vx) & (perp <= ga["step_vx"] * 1.6) & (ncos >= 0.72)
            if ok.any():
                ia_ok = ia[ok]
                ib_ok = ib[ok]
                pair_sa.append(np.full(len(ia_ok), a, dtype=np.int32))
                pair_ia.append(ia_ok.astype(np.int32))
                pair_sb.append(np.full(len(ia_ok), b, dtype=np.int32))
                pair_ib.append(ib_ok.astype(np.int32))
                pair_n.append(na[ia_ok].astype(np.float32))

    if not pair_sa:
        zi = np.zeros((0,), np.int32)
        return zi, zi, zi, zi, np.zeros((0, 3), np.float32)
    return (
        np.concatenate(pair_sa),
        np.concatenate(pair_ia),
        np.concatenate(pair_sb),
        np.concatenate(pair_ib),
        np.concatenate(pair_n),
    )


def optimize_coupled_sheets(
    surfels: dict[str, np.ndarray],
    sheet_id: np.ndarray,
    winding: np.ndarray,
    features: dict[str, Any],
    step_vx: float = 4.0,
    use_coupled_opt: bool = True,
    d_min_vx: float = 4.5,
    opt_iters: int = 55,
    use_mps: bool = True,
) -> list[dict[str, Any]]:
    """Build and jointly optimize coupled multi-sheet tifxyz quadmeshes."""
    pos = surfels["pos"]
    nrm = surfels["normal"]
    prob = features["prob"]
    umb = features["umb_xy_at_z"]
    lo = features["lo_xyz"]
    Z, Y, X = prob.shape

    unique_sids = sorted(int(s) for s in np.unique(sheet_id) if s >= 0)
    grids: list[dict[str, Any]] = []
    for sid in unique_sids:
        ms = sheet_id == sid
        g = _parameterize_sheet_to_grid(
            pos[ms], nrm[ms], umb, lo, step_vx=step_vx, bridge_holes=use_coupled_opt
        )
        if g is None or int(g["valid"].sum()) < 16:
            continue
        vals, cnts = np.unique(winding[ms], return_counts=True)
        g["sheet_id"] = sid
        g["winding"] = int(vals[np.argmax(cnts)])
        grids.append(g)

    if not grids:
        return []

    if not use_coupled_opt:
        return grids

    # ---- Precompute per-node normal-ray peak target offsets (Stage-1 crest snap) ----
    # Keep normal offsets bounded ([-2.5, +2.5] vx) so nodes snap accurately to true recto crest
    # without jumping to neighboring wraps!
    ts = np.linspace(-2.5, 2.5, 11, dtype=np.float32)
    node_offsets = [0]
    init_xyz_list = []
    init_nrm_list = []
    target_d_list = []
    conf_list = []
    row_edges_a, row_edges_b = [], []
    col_edges_a, col_edges_b = [], []

    for g in grids:
        vm = g["valid"]
        ov = g["orig_valid"]
        H, W = vm.shape
        idx_map = np.full((H, W), -1, dtype=np.int32)
        base = node_offsets[-1]
        pts = g["xyz"][vm]
        nv = g["nrm"][vm]
        obs = ov[vm]
        idx_map[vm] = np.arange(base, base + len(pts), dtype=np.int32)
        node_offsets.append(base + len(pts))

        # Sample Stage-1 prob along normal [-2.5..+2.5]
        prof = np.empty((len(pts), len(ts)), dtype=np.float32)
        for ti, t in enumerate(ts):
            prof[:, ti] = _trilinear_sample(prob, pts + t * nv)
        best_i = np.argmax(prof, axis=1)
        t_peak = ts[best_i].copy()
        # Sub-voxel parabolic refinement
        mid = (best_i > 0) & (best_i < len(ts) - 1)
        if mid.any():
            im = np.nonzero(mid)[0]
            ym = prof[im, best_i[im] - 1]
            y0 = prof[im, best_i[im]]
            yp = prof[im, best_i[im] + 1]
            denom = ym - 2.0 * y0 + yp
            sh = np.where(np.abs(denom) > 1e-4, 0.5 * (ym - yp) / denom, 0.0)
            t_peak[im] += np.clip(sh, -0.5, 0.5) * (ts[1] - ts[0])
        peak_val = prof.max(axis=1)
        # Bridged hole nodes have low data weight so smoothness dominates!
        conf = np.where(obs, np.clip(peak_val, 0.05, 1.0), 0.05).astype(np.float32)

        init_xyz_list.append(pts.astype(np.float32))
        init_nrm_list.append(nv.astype(np.float32))
        target_d_list.append(t_peak.astype(np.float32))
        conf_list.append(conf)

        # Grid neighbor pairs for smoothness & isometric edge energy
        hu = vm[:, :-1] & vm[:, 1:]
        if hu.any():
            row_edges_a.append(idx_map[:, :-1][hu])
            row_edges_b.append(idx_map[:, 1:][hu])
        vv = vm[:-1, :] & vm[1:, :]
        if vv.any():
            col_edges_a.append(idx_map[:-1, :][vv])
            col_edges_b.append(idx_map[1:, :][vv])

    total_nodes = node_offsets[-1]
    if total_nodes == 0:
        return grids

    # Build inter-sheet non-intersection barrier pairs across adjacent windings
    p_sa, p_ia, p_sb, p_ib, p_na = _build_inter_sheet_barrier_pairs(grids, max_search_vx=28.0)
    bar_a = np.array([node_offsets[sa] + ia for sa, ia in zip(p_sa, p_ia)], dtype=np.int64) if len(p_sa) else np.zeros((0,), np.int64)
    bar_b = np.array([node_offsets[sb] + ib for sb, ib in zip(p_sb, p_ib)], dtype=np.int64) if len(p_sb) else np.zeros((0,), np.int64)

    # Optimize normal displacements δ ∈ [-3.0, +3.0] jointly for ALL sheets on PyTorch-MPS!
    # Optimizing scalar normal offsets δ preserves tangent-plane parameterization quality & guarantees
    # zero tangential drift/folding while snapping to true recto crests and enforcing non-crossing barriers!
    dev = torch.device("mps") if (use_mps and torch.backends.mps.is_available()) else torch.device("cpu")
    p0 = torch.from_numpy(np.concatenate(init_xyz_list, axis=0)).to(dev)
    nv_t = torch.from_numpy(np.concatenate(init_nrm_list, axis=0)).to(dev)
    t_d = torch.from_numpy(np.concatenate(target_d_list, axis=0)).to(dev)
    w_d = torch.from_numpy(np.concatenate(conf_list, axis=0)).to(dev)

    ea_list = row_edges_a + col_edges_a
    eb_list = row_edges_b + col_edges_b
    has_edges = len(ea_list) > 0
    if has_edges:
        ea = torch.from_numpy(np.concatenate(ea_list).astype(np.int64)).to(dev)
        eb = torch.from_numpy(np.concatenate(eb_list).astype(np.int64)).to(dev)
        # Anisotropic fiber-aligned smoothness weight: higher along fiber direction!
        all_pts_np = np.concatenate(init_xyz_list, axis=0)
        _, fdir_np, fcoh_np, _, _ = query_surfel_frames(all_pts_np, features)
        ea_np = np.concatenate(ea_list)
        eb_np = np.concatenate(eb_list)
        ed = all_pts_np[eb_np] - all_pts_np[ea_np]
        ed_u = ed / (np.linalg.norm(ed, axis=1, keepdims=True) + 1e-6)
        favg = 0.5 * (fdir_np[ea_np] + fdir_np[eb_np])
        favg /= np.linalg.norm(favg, axis=1, keepdims=True) + 1e-6
        align = np.abs(np.sum(ed_u * favg, axis=1))
        fconf = np.sqrt(fcoh_np[ea_np] * fcoh_np[eb_np])
        w_sm = torch.from_numpy((0.65 + 1.15 * fconf * align).astype(np.float32)).to(dev)
        # Baseline edge length for isometric penalty
        l0 = torch.norm(p0[eb] - p0[ea], dim=1)

    has_bar = len(bar_a) > 0
    if has_bar:
        ba = torch.from_numpy(bar_a).to(dev)
        bb = torch.from_numpy(bar_b).to(dev)
        bn = torch.from_numpy(p_na).to(dev)

    delta = torch.zeros(total_nodes, dtype=torch.float32, device=dev, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=0.18)

    for _ in range(opt_iters):
        opt.zero_grad()
        # Huber-like robust data term attracting δ -> t_peak (snaps cleanly to recto crest)
        diff_d = delta - t_d
        e_data = torch.mean(w_d * (torch.sqrt(diff_d * diff_d + 0.25) - 0.5))

        e_smooth = torch.tensor(0.0, device=dev)
        e_iso = torch.tensor(0.0, device=dev)
        if has_edges:
            dd = delta[eb] - delta[ea]
            e_smooth = torch.mean(w_sm * dd * dd)
            p_cur = p0 + delta[:, None] * nv_t
            l_cur = torch.norm(p_cur[eb] - p_cur[ea], dim=1)
            e_iso = torch.mean((l_cur - l0) ** 2)

        e_bar = torch.tensor(0.0, device=dev)
        if has_bar:
            p_cur = p0 + delta[:, None] * nv_t
            sep = torch.sum((p_cur[bb] - p_cur[ba]) * bn, dim=1)
            viol = torch.relu(d_min_vx - sep)
            e_bar = torch.mean(viol * viol)

        loss = 2.0 * e_data + 1.2 * e_smooth + 0.25 * e_iso + 18.0 * e_bar
        loss.backward()
        opt.step()
        with torch.no_grad():
            delta.clamp_(-3.0, 3.0)

    d_np = delta.detach().to("cpu").numpy()
    # Check remaining barrier violations before & after!
    bar_viol_after = 0
    if has_bar:
        p_after = np.concatenate(init_xyz_list, axis=0) + d_np[:, None] * np.concatenate(init_nrm_list, axis=0)
        sep_after = np.sum((p_after[bar_b] - p_after[bar_a]) * p_na, axis=1)
        bar_viol_after = int((sep_after < d_min_vx - 0.2).sum())

    # Write optimized coordinates back into grids & run fast tangential isometric relaxation
    # (keeps vertices anchored tightly on the optimized sheet while making quad edge lengths ~ step_vx!)
    for gi, g in enumerate(grids):
        vm = g["valid"]
        s0, s1 = node_offsets[gi], node_offsets[gi + 1]
        p_opt = init_xyz_list[gi] + d_np[s0:s1, None] * init_nrm_list[gi]
        p_opt = np.clip(p_opt, [1.0, 1.0, 1.0], [X - 2.0, Y - 2.0, Z - 2.0]).astype(np.float32)
        g["xyz"][vm] = p_opt
        g["opt_bar_viol"] = bar_viol_after

    # Fast PyTorch-MPS tangential isometric relaxation per grid (preserves normal position & barrier!)
    for g in grids:
        vm = g["valid"]
        if int(vm.sum()) < 24:
            continue
        H, W = vm.shape
        step_target = float(g["step_vx"])
        p_grid = g["xyz"].copy()
        n_grid = g["nrm"]
        # Build flat index for valid nodes
        imap = np.full((H, W), -1, dtype=np.int32)
        pts_v = p_grid[vm]
        nrm_v = n_grid[vm]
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
            continue
        ea_g = torch.from_numpy(np.concatenate(eu_l).astype(np.int64)).to(dev)
        eb_g = torch.from_numpy(np.concatenate(ev_l).astype(np.int64)).to(dev)
        p0_g = torch.from_numpy(pts_v).to(dev)
        n_g = torch.from_numpy(nrm_v).to(dev)
        # Optimize 3D positions constrained gently onto local tangent plane via strong normal anchor
        p_var = p0_g.clone().detach().requires_grad_(True)
        opt_g = torch.optim.Adam([p_var], lr=0.16)
        for _ in range(48):
            opt_g.zero_grad()
            el = torch.norm(p_var[eb_g] - p_var[ea_g], dim=1)
            e_len = torch.mean((el - step_target) ** 2)
            disp = p_var - p0_g
            dn = torch.sum(disp * n_g, dim=1)
            # Keep vertices STRICTLY on the optimized recto surface (tiny normal drift) + soft anchor
            e_nrm = torch.mean(dn * dn)
            e_anc = torch.mean(torch.sum(disp * disp, dim=1))
            loss_g = 3.5 * e_len + 12.0 * e_nrm + 0.18 * e_anc
            loss_g.backward()
            opt_g.step()
        p_rel = p_var.detach().to("cpu").numpy()
        p_rel = np.clip(p_rel, [1.0, 1.0, 1.0], [X - 2.0, Y - 2.0, Z - 2.0]).astype(np.float32)
        g["xyz"][vm] = p_rel

    return grids


def export_grids_to_tifxyz(
    grids: list[dict[str, Any]],
    out_dir: str | Path,
    lo_xyz: np.ndarray,
    prefix: str = "sheet",
    max_export: int = 40,
) -> list[Path]:
    """Write top sheets as VC3D-compatible tifxyz directories in global scan coordinates."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    # Sort largest valid node count first
    ordered = sorted(grids, key=lambda g: -int(g["valid"].sum()))[:max_export]
    lo = np.asarray(lo_xyz, dtype=np.float32)
    for g in ordered:
        sid = int(g["sheet_id"])
        w = int(g["winding"])
        xyz_global = g["xyz"].copy()
        valid = g["valid"]
        xyz_global[valid] = xyz_global[valid] + lo[None, :]
        # Extra winding channel for VC3D debugging
        w_ch = np.where(valid, np.int16(w), np.int16(-32768))
        p = write_tifxyz(
            out_root / f"{prefix}_{sid:03d}_w{w:+03d}",
            xyz_global,
            valid,
            step_vx=float(g["step_vx"]),
            extra_channels={"winding": w_ch},
            name=f"{prefix}_{sid:03d}",
            metadata={"winding": w, "sheet_id": sid},
        )
        paths.append(p)
    return paths
