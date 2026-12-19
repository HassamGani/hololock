"""Stage 3: Coupled Multi-Sheet Elastic tifxyz Mesh Optimization & Gap Bridging.

Given solved jump-free surfel sheets `(pos, normal, fiber_dir, sheet_id, winding)`:
1. Parameterizes each sheet into an isometric regular `(u, v)` quadmesh aligned to
   (scroll axis `z`, unwrapped spiral azimuth `θ`) preserving true 3D arc lengths.
2. Bridges small cracks/holes cleanly via fiber-aligned interpolation on the `(u, v)` grid.
3. Jointly optimizes ALL adjacent sheets simultaneously with C++20 under:
   - Robust Huber attraction to the Stage-1 recto crest peak along local normal,
   - Anisotropic fiber-aligned membrane smoothness,
   - Isometric edge-length preservation,
   - Squared-hinge inter-sheet barrier discouraging adjacent wraps
     from crossing or collapsing closer than `d_min_vx` (~35-38 µm minimum papyrus thickness)!
4. Exports VC3D-compatible `tifxyz` directories in global scan coordinates (`Z > 0`).
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import hololock_core
from .stage1_crest import project_fibers
from .tifxyz_io import write_tifxyz


def _parameterize_sheet_to_grid(
    s_pos: np.ndarray,
    s_nrm: np.ndarray,
    umb_xy_at_z: np.ndarray,
    lo_xyz: np.ndarray,
    step_vx: float = 4.0,
    bridge_holes: bool = True,
    support=None,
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

    centered = s_pos - s_pos.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    pu_pca = centered @ vt[0]
    pv_pca = centered @ vt[1]
    pca = np.std(centered @ vt[2]) < 14.0
    if not pca:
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
        pca_diag = math.hypot(float(np.ptp(pu_pca)), float(np.ptp(pv_pca))) + 1e-6
        cyl_diag = math.hypot(u_max - u_min, v_max - v_min) + 1e-6
        pca = cyl_diag > 1.15 * pca_diag
    if pca:
        u_phys = pu_pca.astype(np.float64)
        v_phys = pv_pca.astype(np.float64)
        u_min, u_max = float(u_phys.min()), float(u_phys.max())
        v_min, v_max = float(v_phys.min()), float(v_phys.max())

    W = int(math.ceil((u_max - u_min) / step_vx)) + 1
    H = int(math.ceil((v_max - v_min) / step_vx)) + 1
    if W < 2 or H < 2 or W > 400 or H > 260:
        pca = True
        u_phys = pu_pca.astype(np.float64)
        v_phys = pv_pca.astype(np.float64)
        u_min, u_max = float(u_phys.min()), float(u_phys.max())
        v_min, v_max = float(v_phys.min()), float(v_phys.max())
        W = min(256, max(2, int(math.ceil((u_max - u_min) / step_vx)) + 1))
        H = min(256, max(2, int(math.ceil((v_max - v_min) / step_vx)) + 1))

    pad = min(8, int(20 / step_vx)) if support is not None else 0
    W += 2 * pad
    H += 2 * pad
    u_min -= pad * step_vx
    v_min -= pad * step_vx

    # Map every target grid coordinate (r, c) using local Gaussian kernel regression (Shepard) over surfels
    uv_pts = np.stack([u_phys, v_phys], axis=1)
    uv_tree = cKDTree(uv_pts)

    gu = u_min + np.arange(W, dtype=np.float64) * step_vx
    gv = v_min + np.arange(H, dtype=np.float64) * step_vx
    uu, vv = np.meshgrid(gu, gv)
    q_uv = np.stack([uu.ravel(), vv.ravel()], axis=1)

    max_dist_direct = max(step_vx * 2.3, 12.0 if bridge_holes else 7.2)
    search = max(max_dist_direct, 20.) if support is not None else max_dist_direct
    k_nn = min(6, len(s_pos))
    dists, idxs = uv_tree.query(q_uv, k=k_nn, distance_upper_bound=search)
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
        wsum = wt.sum(axis=1, keepdims=True)
        wsum = wsum.clip(min=1e-20) if bridge_holes else wsum + 1e-9
        jv_safe = np.where(fin, jv, 0)
        xyz_flat[iv] = np.sum(wt[..., None] * s_pos[jv_safe], axis=1) / wsum
        navg = np.sum(wt[..., None] * s_nrm[jv_safe], axis=1) / wsum
        navg /= np.linalg.norm(navg, axis=1, keepdims=True) + 1e-9
        nrm_flat[iv] = navg
        if bridge_holes:
            # Correct the Shepard centroid bias in the tangent plane. Near a
            # dropout the surviving samples can all lie on one side of the query.
            shift = q_uv[iv] - np.sum(wt[..., None] * uv_pts[jv_safe], axis=1) / wsum
            if pca:
                delta = shift @ vt[:2]
                delta -= np.sum(delta * navg, axis=1, keepdims=True) * navg
            else:
                tu = np.column_stack((-navg[:, 1], navg[:, 0], np.zeros(len(navg))))
                tu /= np.linalg.norm(tu, axis=1, keepdims=True) + 1e-9
                delta = shift[:, :1] * tu + shift[:, 1:] * np.cross(navg, tu)
            xyz_flat[iv] += delta

    xyz = xyz_flat.reshape(H, W, 3)
    nrm = nrm_flat.reshape(H, W, 3)
    valid = valid_flat.reshape(H, W)

    if support is not None:
        interior = np.ones_like(valid)
        if pad:
            interior[:] = False
            interior[pad:-pad, pad:-pad] = True
        extra = valid & (~interior | (dists[:, 0].reshape(H, W) > max_dist_direct))
        if extra.any():
            q, nv = xyz[extra], nrm[extra]
            ridge = hololock_core.sample_rays(support["ct_smooth"], q, nv, [[-3, -1, 0, 1, 3]])
            mask = hololock_core.sample_rays(support["prob"], q, nv, [[-1, 0, 1]])
            good = (mask.max(1) > .18) & (ridge[:, 1:4].max(1) > .5 * (ridge[:, 0] + ridge[:, 4]))
            valid[extra] = good
            valid = ndimage.binary_propagation(valid & ~extra, mask=valid)
        bounds = np.array(support["prob"].shape[::-1]) - 1
        valid &= ((xyz >= -step_vx / 2) & (xyz <= bounds + step_vx / 2)).all(axis=2)
        labels, pieces = ndimage.label(valid)
        if pieces > 1:
            valid = labels == (np.bincount(labels.ravel())[1:].argmax() + 1)
        xyz[~valid] = -1
        nrm[~valid] = 0

    # Smooth hole bridging: ONLY fill small interior holes (<= 36 px = tiny cracks/dropouts)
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
    orig_valid = valid_flat.reshape(H, W) & valid
    return {
        "xyz": xyz,
        "nrm": nrm,
        "valid": valid,
        "orig_valid": orig_valid,
        "step_vx": float(step_vx),
        "r_med": r_med,
        "th_range": (float(th_u.min()), float(th_u.max())),
    }


def _build_inter_sheet_barrier_pairs(grids, points, normals, offsets, max_search_vx=28.0):
    groups = {}
    for i, grid in enumerate(grids):
        groups.setdefault(grid["winding"], []).append(i)
    trees = [cKDTree(pts) for pts in points]

    def contacts(a):
        g = grids[a]
        left, right = [], []
        for b in groups.get(g["winding"] + 1, []):
            if (np.any(trees[a].mins - trees[b].maxes > max_search_vx)
                    or np.any(trees[b].mins - trees[a].maxes > max_search_vx)):
                continue
            lower = trees[b].mins - max_search_vx
            upper = trees[b].maxes + max_search_vx
            candidates = np.flatnonzero(((points[a] >= lower) & (points[a] <= upper)).all(axis=1))
            if not len(candidates):
                continue
            d, nn = trees[b].query(points[a][candidates], k=1, distance_upper_bound=max_search_vx)
            hit = np.isfinite(d)
            ia = candidates[hit]
            if not len(ia):
                continue
            ib = nn[hit]
            diff = points[b][ib] - points[a][ia]
            proj = np.sum(diff * normals[a][ia], axis=1)
            perp = np.sqrt(np.maximum(0.0, d[hit] ** 2 - proj**2))
            ncos = np.sum(normals[a][ia] * normals[b][ib], axis=1)
            ok = (proj > -2.0) & (proj < max_search_vx) & (perp <= g["step_vx"] * 1.6) & (ncos >= 0.72)
            if ok.any():
                left.append((ia[ok] + offsets[a]).astype(np.int32))
                right.append((ib[ok] + offsets[b]).astype(np.int32))
        return left, right

    left, right = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for first, second in pool.map(contacts, range(len(grids))):
            left.extend(first)
            right.extend(second)
    if not left:
        return np.empty(0, np.int32), np.empty(0, np.int32)
    return np.concatenate(left), np.concatenate(right)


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
    use_ct_refine=True,
    use_intrinsic_flatten: bool = True,
    slim_iters: int = 8,
    max_solve_verts: int = 16000,
    flatten_min_shear_deg: float = 4.0,
    flatten_max_iso10: float = 0.92,
) -> list[dict[str, Any]]:
    """Build and jointly optimize coupled multi-sheet tifxyz quadmeshes."""
    pos = surfels["pos"]
    nrm = surfels["normal"]
    prob = features["prob"]
    umb = features["umb_xy_at_z"]
    lo = features["lo_xyz"]

    unique_sids = sorted(int(s) for s in np.unique(sheet_id) if s >= 0)
    grids: list[dict[str, Any]] = []
    for sid in unique_sids:
        ms = sheet_id == sid
        g = _parameterize_sheet_to_grid(
            pos[ms], nrm[ms], umb, lo, step_vx=step_vx, bridge_holes=use_coupled_opt,
            support=features if use_coupled_opt and use_ct_refine else None,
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

    ts = np.linspace(-3.0, 3.0, 13, dtype=np.float32)
    node_offsets = [0]
    init_xyz_list = []
    init_nrm_list = []
    observed = []
    edges_a, edges_b = [], []
    edge_offsets = [0]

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

        init_xyz_list.append(pts)
        init_nrm_list.append(nv)
        observed.append(obs)

        # Grid neighbor pairs for smoothness & isometric edge energy
        hu = vm[:, :-1] & vm[:, 1:]
        vv = vm[:-1, :] & vm[1:, :]
        edges_a.extend((idx_map[:, :-1][hu], idx_map[:-1, :][vv]))
        edges_b.extend((idx_map[:, 1:][hu], idx_map[1:, :][vv]))
        edge_offsets.append(edge_offsets[-1] + len(edges_a[-2]) + len(edges_a[-1]))

    bar_a, bar_b = _build_inter_sheet_barrier_pairs(grids, init_xyz_list, init_nrm_list, node_offsets)
    pts = np.concatenate(init_xyz_list)
    nv = np.concatenate(init_nrm_list)
    obs = np.concatenate(observed)
    prof = hololock_core.sample_rays(prob, pts, nv, ts[None, :])
    peak_val = prof.max(axis=1)
    if use_ct_refine:
        # CT carries the local ridge even where the binary mask is flat.
        ct_profile = hololock_core.sample_rays(features["ct_smooth"], pts, nv, ts[None, :])
        prof += 8.0 * ct_profile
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
        sh = np.divide(0.5 * (ym - yp), denom, out=np.zeros_like(denom), where=np.abs(denom) > 1e-4)
        t_peak[im] += np.clip(sh, -0.5, 0.5) * (ts[1] - ts[0])
    t_peak[np.ptp(prof, axis=1) < 1e-6] = 0.0
    if use_ct_refine:
        contrast = np.ptp(ct_profile, axis=1)
        t_peak -= np.clip(2.0 * (contrast - .12), 0, .5)
    # Bridged hole nodes have low data weight so smoothness dominates!
    conf = np.where(obs, np.clip(peak_val, 0.05, 1.0), 0.05).astype(np.float32)
    ea = np.concatenate(edges_a)
    eb = np.concatenate(edges_b)
    if "wsm" in features:
        w_sm = np.full(len(ea), .65, np.float32)
    else:
        # Use the interpolated mesh tangent plane for the dense fiber projection.
        ix, iy, iz = np.clip(np.rint(pts).astype(np.int32), 0, np.array(prob.shape[::-1]) - 1).T
        fdir, fcoh = project_fibers(features, nv, iz, iy, ix)
        ed = pts[eb] - pts[ea]
        ed /= np.linalg.norm(ed, axis=1, keepdims=True) + 1e-6
        favg = 0.5 * (fdir[ea] + fdir[eb])
        favg /= np.linalg.norm(favg, axis=1, keepdims=True) + 1e-6
        align = np.abs(np.sum(ed * favg, axis=1))
        w_sm = 0.65 + 1.15 * np.sqrt(fcoh[ea] * fcoh[eb]) * align
    relaxed, violations = hololock_core.optimize_mesh(
        pts, nv, t_peak, conf,
        ea, eb, w_sm, bar_a, bar_b, node_offsets, edge_offsets, prob.shape, step_vx, d_min_vx, opt_iters,
    )
    for i, g in enumerate(grids):
        g["xyz"][g["valid"]] = relaxed[node_offsets[i]:node_offsets[i+1]]
        g["opt_bar_viol"] = violations
    if use_intrinsic_flatten:
        from .flatten import compute_grid_distortion, flatten_grid_intrinsic

        for g in grids:
            if int(g["valid"].sum()) < 64:
                continue
            step_f = float(g["step_vx"])
            dm = compute_grid_distortion(g["xyz"], g["valid"], step_f)
            needs_flat = (
                (np.isfinite(dm["shear_deg_med"]) and dm["shear_deg_med"] > flatten_min_shear_deg)
                or dm["iso10"] < flatten_max_iso10
                or (np.isfinite(dm["sym_dirichlet"]) and dm["sym_dirichlet"] > 4.10)
            )
            if not needs_flat:
                continue
            xyz_f, nrm_f, val_f, f_info = flatten_grid_intrinsic(
                g["xyz"],
                g["valid"],
                g["nrm"],
                step_vx=step_f,
                slim_iters=slim_iters,
                max_solve_verts=max_solve_verts,
            )
            if f_info.get("applied") and int(val_f.sum()) >= 16:
                g["xyz"] = xyz_f
                g["nrm"] = nrm_f
                g["valid"] = val_f
                g["flatten_metrics"] = f_info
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
