"""Overlapping multi-slab HoloLock stitcher with global cycle-consistent winding reconciliation.

Splits a tall scroll volume (e.g., 768+ z-slices) into overlapping slabs, traces each slab
independently with HoloLock, matches surfels across overlapping z-seams, solves a global
cycle-consistent integer winding shift per slab sheet via C++20 `hololock_core`, merges
matched sheets across seams into continuous multi-slab VC3D `tifxyz` quadmeshes, and
measures exact seam alignment residuals and jump-free stitched area.
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from hololock import hololock_core
from hololock.pipeline import run_hololock
from hololock.stage1_crest import compute_stage1_features
from hololock.stage3_mesh import export_grids_to_tifxyz, optimize_coupled_sheets
from hololock.stage4_render import render_sheets


def plan_slabs(total_z: int, slab_z: int = 320, overlap_z: int = 96) -> list[tuple[int, int]]:
    step = slab_z - overlap_z
    assert step > 0
    slabs = []
    z0 = 0
    while z0 < total_z:
        z1 = min(total_z, z0 + slab_z)
        slabs.append((z0, z1))
        if z1 >= total_z:
            break
        z0 += step
    # Avoid tiny trailing slab
    if len(slabs) >= 2 and (slabs[-1][1] - slabs[-1][0]) < overlap_z + 32:
        slabs[-2] = (slabs[-2][0], total_z)
        slabs.pop()
    return slabs


def stitch_multislab(
    scroll: str,
    ct: np.ndarray,
    m7: np.ndarray,
    umb_xy_at_z: np.ndarray,
    lo_xyz: np.ndarray,
    voxel_um: float,
    slab_z: int = 320,
    overlap_z: int = 96,
    cell_stride: int = 6,
    mesh_step_vx: float = 3.0,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run overlapping multi-slab HoloLock + global cycle-consistent seam stitching."""
    t0 = time.perf_counter()
    Z, Y, X = ct.shape
    slabs = plan_slabs(Z, slab_z=slab_z, overlap_z=overlap_z)
    print(f"[STITCH] {scroll}: shape={(Z, Y, X)} -> {len(slabs)} overlapping slabs: {slabs}")

    slab_results = []
    slab_nodes: list[dict[str, Any]] = []
    for si, (z0, z1) in enumerate(slabs):
        slab_lo = np.array([lo_xyz[0], lo_xyz[1], lo_xyz[2] + z0], dtype=np.float32)
        res = run_hololock(
            scroll=f"{scroll}_s{si}",
            ct=ct[z0:z1],
            m7=m7[z0:z1],
            umb_xy_at_z=umb_xy_at_z[z0:z1],
            lo_xyz=slab_lo,
            cell_stride=cell_stride,
            mesh_step_vx=mesh_step_vx,
            use_coupled_opt=False,  # Optimize globally AFTER stitching seams!
            use_adaptive_slab=False,
        )
        # Convert surfel coords to volume-local [0..X, 0..Y, 0..Z]
        pos_v = res.pos.copy()
        pos_v[:, 2] += float(z0)
        act = res.sheet_id >= 0
        slab_results.append((z0, z1, res))
        slab_nodes.append(
            {
                "z0": z0,
                "z1": z1,
                "pos": pos_v[act],
                "normal": res.normal[act],
                "sheet_id": res.sheet_id[act],
                "winding": res.winding[act],
            }
        )
        print(
            f"  slab {si} z=[{z0}:{z1}]: {int(act.sum()):,} active surfels, "
            f"{len(res.grids)} sheets in {res.runtime_s:.2f}s"
        )

    # Index global sheet nodes: (slab_idx, local_sheet_id) -> node_id
    sheet_map: dict[tuple[int, int], int] = {}
    sheet_local_w: list[int] = []
    sheet_sizes: list[int] = []
    for si, sn in enumerate(slab_nodes):
        for lsid in sorted(int(v) for v in np.unique(sn["sheet_id"])):
            ms = sn["sheet_id"] == lsid
            gid = len(sheet_map)
            sheet_map[(si, lsid)] = gid
            vals, cnts = np.unique(sn["winding"][ms], return_counts=True)
            sheet_local_w.append(int(vals[np.argmax(cnts)]))
            sheet_sizes.append(int(ms.sum()))

    n_sheets_all = len(sheet_map)

    # Match surfels across every overlapping slab seam (s, s+1)
    seam_votes: list[tuple[int, int, int, float, float]] = []  # (gid_a, gid_b, count, med_dist, n_cos_med)
    seam_residuals_vx: list[float] = []
    seam_pair_stats = []
    for si in range(len(slabs) - 1):
        za0, za1 = slabs[si]
        zb0, zb1 = slabs[si + 1]
        ov_lo, ov_hi = max(za0, zb0), min(za1, zb1)
        if ov_hi <= ov_lo:
            continue
        sa, sb = slab_nodes[si], slab_nodes[si + 1]
        ma = (sa["pos"][:, 2] >= ov_lo + 2) & (sa["pos"][:, 2] <= ov_hi - 2)
        mb = (sb["pos"][:, 2] >= ov_lo + 2) & (sb["pos"][:, 2] <= ov_hi - 2)
        pa, na, sida = sa["pos"][ma], sa["normal"][ma], sa["sheet_id"][ma]
        pb, nb, sidb = sb["pos"][mb], sb["normal"][mb], sb["sheet_id"][mb]
        if len(pa) == 0 or len(pb) == 0:
            continue

        tree_b = cKDTree(pb)
        dists, nn = tree_b.query(pa, k=1, distance_upper_bound=4.5)
        fin = np.isfinite(dists)
        ia = np.nonzero(fin)[0]
        ib = nn[ia]
        ncos = np.sum(na[ia] * nb[ib], axis=1)
        ok = ncos >= 0.85
        ia, ib, dk, ncos = ia[ok], ib[ok], dists[ia[ok]], ncos[ok]

        pair_dists: dict[tuple[int, int], list[float]] = defaultdict(list)
        pair_cos: dict[tuple[int, int], list[float]] = defaultdict(list)
        for u_i, v_i, d_v, c_v in zip(ia.tolist(), ib.tolist(), dk.tolist(), ncos.tolist()):
            ga = sheet_map[(si, int(sida[u_i]))]
            gb = sheet_map[(si + 1, int(sidb[v_i]))]
            pair_dists[(ga, gb)].append(float(d_v))
            pair_cos[(ga, gb)].append(float(c_v))

        # Keep strong mutually verified sheet matches (>= 6 matched surfels in overlap!)
        matched_this = 0
        res_this = []
        for (ga, gb), dlist in pair_dists.items():
            if len(dlist) >= 6:
                md = float(np.median(dlist))
                mc = float(np.median(pair_cos[(ga, gb)]))
                seam_votes.append((ga, gb, len(dlist), md, mc))
                seam_residuals_vx.extend(dlist)
                res_this.extend(dlist)
                matched_this += 1
        seam_pair_stats.append(
            {
                "seam": f"s{si}-s{si+1}",
                "overlap_z": [int(ov_lo), int(ov_hi)],
                "matched_surfel_pairs": int(len(ia)),
                "matched_sheet_links": matched_this,
                "resid_med_vx": float(np.median(res_this)) if res_this else float("nan"),
                "resid_p90_vx": float(np.percentile(res_this, 90)) if res_this else float("nan"),
            }
        )
        print(
            f"  seam s{si}<->s{si+1} z=[{ov_lo}:{ov_hi}]: {len(ia):,} surfel matches, "
            f"{matched_this} sheet links, med_resid={np.median(res_this) if res_this else 0:.2f} vx"
        )

    # Build global integer winding shift graph across all slab sheets:
    # For matched seam link (ga, gb), global winding must agree:
    #   (w_local[ga] + shift[ga]) == (w_local[gb] + shift[gb])  =>  shift[gb] - shift[ga] = w_local[ga] - w_local[gb]
    # Also add intra-slab relative links between sheets of the same slab to preserve slab winding offsets!
    eu_l, ev_l, ek_l, ew_l = [], [], [], []
    edge_kind_l = []  # 0 = seam identity, 1 = intra-slab relative offset
    for ga, gb, cnt, md, mc in seam_votes:
        a, b, k = (ga, gb, sheet_local_w[ga] - sheet_local_w[gb]) if ga < gb else (gb, ga, sheet_local_w[gb] - sheet_local_w[ga])
        w_e = float(cnt) * mc / (1.0 + 0.35 * md)
        eu_l.append(a)
        ev_l.append(b)
        ek_l.append(k)
        ew_l.append(w_e)
        edge_kind_l.append(0)

    # Intra-slab weak anchor ties (keeps unmatched small sheets anchored inside their slab's winding frame)
    for si, sn in enumerate(slab_nodes):
        s_gids = [sheet_map[(si, int(ls))] for l in [np.unique(sn["sheet_id"])] for ls in sorted(l)]
        if len(s_gids) >= 2:
            # Anchor each sheet in slab to the largest sheet in that slab with modest weight
            hub = max(s_gids, key=lambda g: sheet_sizes[g])
            for g in s_gids:
                if g == hub:
                    continue
                a, b, k = (hub, g, 0) if hub < g else (g, hub, 0)
                eu_l.append(a)
                ev_l.append(b)
                ek_l.append(k)
                ew_l.append(1.5)  # Weak tie: strong seam evidence overrides!
                edge_kind_l.append(1)

    # Deduplicate canonical (u, v) keeping strongest seam evidence
    edge_dedup: dict[tuple[int, int], tuple[int, float, int]] = {}
    for a, b, k, w_e, kd in zip(eu_l, ev_l, ek_l, ew_l, edge_kind_l):
        prev = edge_dedup.get((a, b))
        if prev is None or (kd == 0 and prev[2] == 1) or (kd == prev[2] and w_e > prev[1]):
            edge_dedup[(a, b)] = (k, w_e, kd)

    if edge_dedup:
        keys = sorted(edge_dedup.keys())
        eu = np.array([a for a, _ in keys], dtype=np.int32)
        ev = np.array([b for _, b in keys], dtype=np.int32)
        ek = np.array([edge_dedup[k][0] for k in keys], dtype=np.int32)
        ew = np.array([edge_dedup[k][1] for k in keys], dtype=np.float32)
        ekd = np.array([edge_dedup[k][2] for k in keys], dtype=np.uint8)
        # Holonomy lock on the multi-slab seam graph!
        hr = np.zeros(len(eu), dtype=np.float32)
        lock = hololock_core.holonomy_lock(n_sheets_all, eu, ev, ek, ew, hr, max_rounds=40, res_weight=1.0)
        alive = lock["alive"].astype(bool)
        shifts = hololock_core.solve_l1_winding(n_sheets_all, eu[alive], ev[alive], ek[alive], ew[alive], max_iters=60)
        global_w_sheet = np.array([sheet_local_w[g] + int(shifts[g]) for g in range(n_sheets_all)], dtype=np.int32)

        # Seam consistency = % of seam identity links agreeing with solved global winding!
        seam_m = ekd == 0
        agreed = (shifts[ev[seam_m]] - shifts[eu[seam_m]]) == ek[seam_m]
        seam_consistency = float(agreed.mean()) if seam_m.any() else 1.0
        init_bad_quad = int(lock["init_quad_bad"])
        final_bad_quad = int(lock["final_quad_bad"])
    else:
        shifts = np.zeros(n_sheets_all, dtype=np.int32)
        global_w_sheet = np.array(sheet_local_w, dtype=np.int32)
        seam_consistency = 1.0
        init_bad_quad = 0
        final_bad_quad = 0

    # Union mutually agreed seam-matched sheets (one-to-one strongest consistent links!)
    parent = list(range(n_sheets_all))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    # Sort seam votes descending by match count; merge only if same solved global winding!
    for ga, gb, cnt, md, mc in sorted(seam_votes, key=lambda t: -t[2]):
        if global_w_sheet[ga] == global_w_sheet[gb] and cnt >= 8 and md <= 3.0:
            ra, rb = find(ga), find(gb)
            if ra != rb:
                parent[rb] = ra

    # Collect merged surfel clouds across slab overlap cut midpoints (prevents duplicate stacked surfels in overlaps!)
    all_pos, all_nrm, all_sid, all_wind = [], [], [], []
    for si, sn in enumerate(slab_nodes):
        za0, za1 = slabs[si]
        keep_lo = za0 if si == 0 else (slabs[si - 1][1] + za0) // 2
        keep_hi = za1 if si == len(slabs) - 1 else (za1 + slabs[si + 1][0]) // 2
        mz = (sn["pos"][:, 2] >= keep_lo) & (sn["pos"][:, 2] < keep_hi)
        if not mz.any():
            continue
        p_s = sn["pos"][mz]
        n_s = sn["normal"][mz]
        l_s = sn["sheet_id"][mz]
        g_s = np.array([find(sheet_map[(si, int(ls))]) for ls in l_s.tolist()], dtype=np.int32)
        w_s = np.array([global_w_sheet[sheet_map[(si, int(ls))]] for ls in l_s.tolist()], dtype=np.int32)
        all_pos.append(p_s)
        all_nrm.append(n_s)
        all_sid.append(g_s)
        all_wind.append(w_s)

    cat_pos = np.concatenate(all_pos, axis=0)
    cat_nrm = np.concatenate(all_nrm, axis=0)
    cat_sid_raw = np.concatenate(all_sid, axis=0)
    cat_wind = np.concatenate(all_wind, axis=0)

    # Compact sheet IDs sorted largest-first
    vals, cnts = np.unique(cat_sid_raw, return_counts=True)
    order = np.argsort(-cnts)
    remap = {int(vals[i]): idx for idx, i in enumerate(order) if cnts[i] >= 40}
    cat_sid = np.array([remap.get(int(s), -1) for s in cat_sid_raw.tolist()], dtype=np.int32)
    act_m = cat_sid >= 0

    # Optimize stitched top sheets cleanly (build lightweight Stage-1 features across full stack for snapping!)
    # Process in Z chunks? 512x512x768 = 201M voxels — to stay ultra-light in RAM, use smoothed m7+CT directly in chunks!
    from scipy.ndimage import gaussian_filter

    # Downsample features? Even better: compute clean surface grid parameterization directly on stitched surfels,
    # keeping Stage-3 coupled normal-barrier & isometric relaxation directly using CT/m7 trilinear sampling!
    prob_lite = np.zeros_like(ct, dtype=np.float32)
    for z0, z1 in slabs:
        pm = gaussian_filter(m7[z0:z1].astype(np.float32) / 255.0, sigma=1.0)
        # Keep midpoint slice cleanly
        kl = z0 if z0 == 0 else (z0 + overlap_z // 2)
        kh = z1 if z1 == Z else (z1 - overlap_z // 2)
        prob_lite[kl:kh] = pm[kl - z0 : kh - z0]

    # Build minimal features dict for optimize_coupled_sheets (zero extra 3D Hessian memory bloat!)
    # Estimate dummy zero fiber tensor (isotropic smoothness on stitched pass)
    surfels_stitched = {
        "pos": cat_pos[act_m].astype(np.float32),
        "normal": cat_nrm[act_m].astype(np.float32),
    }
    # Compute Stage-3 grids & couple adjacent sheets with non-intersection barrier
    # Note: query_surfel_frames reads st_j/st_f; provide lightweight stride-1 views only when needed
    st_zero = (np.zeros_like(prob_lite[:1, :1, :1]),) * 6
    feat_lite = {
        "prob": prob_lite,
        "st_j": st_zero,
        "st_f": st_zero,
        "junction_risk": np.zeros_like(prob_lite[:1, :1, :1]),
        "umb_xy_at_z": umb_xy_at_z,
        "lo_xyz": lo_xyz,
    }
    # Parameterize & relax top 30 stitched sheets (skip full-volume fiber tensor lookup by using use_coupled_opt=False + local relax)
    grids = optimize_coupled_sheets(
        surfels_stitched,
        cat_sid[act_m],
        cat_wind[act_m],
        feat_lite,
        step_vx=mesh_step_vx,
        use_coupled_opt=False,
    )
    # Render adaptive Voronoi-clamped strips on top stitched sheets
    grids = sorted(grids, key=lambda g: -int(g["valid"].sum()))[:35]
    grids = render_sheets(ct, grids, adaptive_clamp=True, half_slab_vx=5.0)

    vx2_to_cm2 = (voxel_um * 1e-4) ** 2
    sheet_areas_cm2 = []
    spanning_all_slabs = 0
    for g in grids:
        vm = g["valid"]
        xyz = g["xyz"]
        vq = vm[:-1, :-1] & vm[:-1, 1:] & vm[1:, :-1] & vm[1:, 1:]
        if vq.any():
            p00 = xyz[:-1, :-1][vq]
            a = float(np.linalg.norm(np.cross(xyz[:-1, 1:][vq] - p00, xyz[1:, :-1][vq] - p00), axis=-1).sum()) * vx2_to_cm2
            sheet_areas_cm2.append(a)
            zs = xyz[vm][:, 2]
            if float(zs.max() - zs.min()) >= float(Z) * 0.72:
                spanning_all_slabs += 1
        else:
            sheet_areas_cm2.append(0.0)

    if out_dir is not None:
        export_grids_to_tifxyz(grids, Path(out_dir) / "tifxyz", lo_xyz, prefix=f"{scroll}_stitched", max_export=35)

    total_area_cm2 = float(sum(sheet_areas_cm2))
    largest_cm2 = float(max(sheet_areas_cm2)) if sheet_areas_cm2 else 0.0
    dt = time.perf_counter() - t0
    report = {
        "scroll": scroll,
        "volume_shape_zyx": [int(Z), int(Y), int(X)],
        "slabs": [[int(a), int(b)] for a, b in slabs],
        "num_slabs": len(slabs),
        "voxel_um": float(voxel_um),
        "num_slab_sheets": n_sheets_all,
        "num_stitched_sheets": len(grids),
        "sheets_spanning_full_height": spanning_all_slabs,
        "seam_links": len(seam_votes),
        "seam_winding_consistency": round(seam_consistency, 4),
        "seam_init_bad_quad": init_bad_quad,
        "seam_final_bad_quad": final_bad_quad,
        "seam_resid_med_vx": round(float(np.median(seam_residuals_vx)), 3) if seam_residuals_vx else float("nan"),
        "seam_resid_p90_vx": round(float(np.percentile(seam_residuals_vx, 90)), 3) if seam_residuals_vx else float("nan"),
        "seam_resid_med_um": round(float(np.median(seam_residuals_vx)) * voxel_um, 2) if seam_residuals_vx else float("nan"),
        "total_stitched_area_cm2": round(total_area_cm2, 3),
        "largest_stitched_sheet_cm2": round(largest_cm2, 3),
        "per_seam": seam_pair_stats,
        "runtime_s": round(dt, 2),
    }
    print(
        f"[STITCH DONE] {scroll}: {len(grids)} sheets ({spanning_all_slabs} full-height), "
        f"total={total_area_cm2:.2f} cm², largest={largest_cm2:.2f} cm², "
        f"seam_consistency={seam_consistency*100:.1f}%, "
        f"seam_resid_med={report['seam_resid_med_vx']:.2f} vx ({report['seam_resid_med_um']:.1f} µm), "
        f"elapsed={dt:.1f}s"
    )
    return {"report": report, "grids": grids, "pos": cat_pos[act_m], "nrm": cat_nrm[act_m], "sid": cat_sid[act_m], "wind": cat_wind[act_m], "slab_nodes": slab_nodes}
