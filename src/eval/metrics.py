"""Rigorous multi-scroll quantitative evaluator for surface tracing methods.

Scores reconstructed sheets & tifxyz exports against:
1. Human-verified ATLAS-15k recto ground-truth patches (distance, recall, cross-winding jumps).
2. Topological invariants (short-cycle holonomy defect rate, self-wrap radial violations).
3. Sheet continuity (largest jump-free sheet area in cm^2, fragmentation, hole fraction).
4. Isometric flattening distortion (edge stretch, % within 10%, area log error, angle error).
5. Downstream readability proxies (papyrus fiber coherence, FFT sharpness, slab bleed-through).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


@dataclass
class SheetResult:
    """Common output contract shared by Baseline A, Baseline B, and HoloLock."""

    method: str
    scroll: str
    # Surfel-level arrays (in local crop coordinates [x, y, z])
    pos: np.ndarray  # (N, 3) float32
    normal: np.ndarray  # (N, 3) float32 (unit, oriented outward from umbilicus)
    sheet_id: np.ndarray  # (N,) int32 (>=0 for assigned sheets, -1 dropped)
    winding: np.ndarray  # (N,) int32 (integer winding level)
    # Graph edges used by the method's final winding assignment
    edge_u: np.ndarray  # (M,) int32
    edge_v: np.ndarray  # (M,) int32
    edge_k: np.ndarray  # (M,) int32 (expected w[v] - w[u])
    edge_kind: np.ndarray  # (M,) uint8 (0=sheet link, 1=ray link)
    # Exported tifxyz grids in local crop coordinates (for eval) + optional disk paths
    grids: list[dict[str, Any]]  # each: {"xyz", "valid", "step_vx", "sheet_id", "winding", "strip", "bleed_frac", "recto_depth"}
    runtime_s: float
    diagnostics: dict[str, Any]


def cluster_gt_patches_into_wraps(
    gt_pts: np.ndarray,
    gt_patch_idx: np.ndarray,
    num_patches: int,
    same_wrap_dist_vx: float = 3.0,
    same_wrap_overlap_frac: float = 0.45,
) -> tuple[np.ndarray, int]:
    """Merge duplicate/adjacent ATLAS-15k patches that lie on the exact same physical wrap."""
    parent = list(range(num_patches))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    pts_by_p: list[np.ndarray] = []
    trees: list[cKDTree | None] = []
    for p in range(num_patches):
        mask = gt_patch_idx == p
        arr = gt_pts[mask]
        # Subsample for fast clustering
        if len(arr) > 1500:
            arr = arr[:: max(1, len(arr) // 1500)]
        pts_by_p.append(arr)
        trees.append(cKDTree(arr) if len(arr) >= 20 else None)

    for i in range(num_patches):
        if trees[i] is None:
            continue
        pi = pts_by_p[i]
        bmin_i = pi.min(0) - same_wrap_dist_vx * 2
        bmax_i = pi.max(0) + same_wrap_dist_vx * 2
        for j in range(i + 1, num_patches):
            if trees[j] is None:
                continue
            pj = pts_by_p[j]
            if np.any(pj.max(0) < bmin_i) or np.any(pj.min(0) > bmax_i):
                continue
            d_ij, _ = trees[j].query(pi, k=1, distance_upper_bound=same_wrap_dist_vx * 2)
            # Consider only mutually overlapping region (within 10 vx so non-overlapping extensions don't block merge)
            d_near, _ = trees[j].query(pi, k=1, distance_upper_bound=10.0)
            ov = np.isfinite(d_near)
            if ov.sum() >= 30:
                close_frac = float((d_near[ov] <= same_wrap_dist_vx).mean())
                if close_frac >= same_wrap_overlap_frac:
                    union(i, j)

    roots = {}
    wrap_ids = np.full(len(gt_patch_idx), -1, dtype=np.int32)
    nxt = 0
    for p in range(num_patches):
        r = find(p)
        if r not in roots:
            roots[r] = nxt
            nxt += 1
    for idx in range(len(gt_patch_idx)):
        wrap_ids[idx] = roots[find(int(gt_patch_idx[idx]))]
    return wrap_ids, nxt


def compute_cycle_holonomy_defect_rate(
    n_nodes: int,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    edge_k: np.ndarray,
    max_triangles_sample: int = 80000,
) -> dict[str, Any]:
    """Compute exact short-cycle (3-cycle and 4-cycle) holonomy defect rate.

    For every triangle (a,b,c) with signed edge weights w(a,b), w(b,c), w(c,a),
    holonomy H = w(a,b) + w(b,c) + w(c,a). Any H != 0 proves a topological
    sheet-jump / winding inconsistency inside that cycle.
    """
    if n_nodes == 0 or len(edge_u) == 0:
        return {"tri_total": 0, "tri_bad": 0, "tri_defect_rate": 0.0, "quad_bad": 0, "quad_total": 0, "cycle_defect_rate": 0.0}

    adj: list[dict[int, int]] = [{} for _ in range(n_nodes)]
    for u, v, k in zip(edge_u.tolist(), edge_v.tolist(), edge_k.tolist()):
        if u == v:
            continue
        adj[u][v] = int(k)
        adj[v][u] = -int(k)

    tri_total = 0
    tri_bad = 0
    for u in range(n_nodes):
        nu = adj[u]
        if len(nu) < 2:
            continue
        keys = [v for v in nu.keys() if v > u]
        for i in range(len(keys)):
            v = keys[i]
            nv = adj[v]
            kuv = nu[v]
            for j in range(i + 1, len(keys)):
                w = keys[j]
                if w in nv:
                    tri_total += 1
                    h = kuv + nv[w] - nu[w]
                    if h != 0:
                        tri_bad += 1
                    if tri_total >= max_triangles_sample:
                        break
            if tri_total >= max_triangles_sample:
                break
        if tri_total >= max_triangles_sample:
            break

    # Also check 4-cycles (critical for mixed sheet-ray-sheet-ray plaquettes!)
    quad_total = 0
    quad_bad = 0
    max_quads = 50000
    for u in range(n_nodes):
        if quad_total >= max_quads:
            break
        nu = adj[u]
        # Only inspect nodes that participate in a ray edge (k != 0) or mixed neighbors
        has_ray = any(k != 0 for k in nu.values())
        if not has_ray:
            continue
        nlist = list(nu.items())
        for i in range(len(nlist)):
            v, kuv = nlist[i]
            if v <= u:
                continue
            for j in range(i + 1, len(nlist)):
                w, kuw = nlist[j]
                if w <= u or w in adj[v]:
                    continue
                # Find common neighbor x > u, x != v, w
                nv = adj[v]
                nw = adj[w]
                if len(nv) > len(nw):
                    small, large, s_is_v = nw, nv, False
                else:
                    small, large, s_is_v = nv, nw, True
                for x, kx in small.items():
                    if x <= u or x == v or x == w:
                        continue
                    if x in large:
                        quad_total += 1
                        if s_is_v:
                            h = kuv + kx - large[x] - kuw
                        else:
                            h = kuw + kx - large[x] - kuv
                        if h != 0:
                            quad_bad += 1
                        if quad_total >= max_quads:
                            break
                if quad_total >= max_quads:
                    break
            if quad_total >= max_quads:
                break

    tot = tri_total + quad_total
    bad = tri_bad + quad_bad
    return {
        "tri_total": int(tri_total),
        "tri_bad": int(tri_bad),
        "tri_defect_rate": float(tri_bad / tri_total) if tri_total else 0.0,
        "quad_total": int(quad_total),
        "quad_bad": int(quad_bad),
        "quad_defect_rate": float(quad_bad / quad_total) if quad_total else 0.0,
        "cycle_defect_rate": float(bad / tot) if tot else 0.0,
    }


def compute_same_wrap_violations(
    pos: np.ndarray,
    normal: np.ndarray,
    sheet_id: np.ndarray,
    min_dist_vx: float = 4.5,
    max_dist_vx: float = 28.0,
    radial_cos: float = 0.85,
    sample_cap: int = 12000,
) -> float:
    """ScrollPrize neighbour_wrap_check-style violation rate.

    Fraction of active surfels whose normal ray (±n) hits another surfel belonging
    to the EXACT SAME sheet_id at distance [min_dist_vx, max_dist_vx] — proving a
    sheet folded/jumped across onto an adjacent wrap!
    """
    valid = sheet_id >= 0
    if valid.sum() < 10:
        return 0.0
    p = pos[valid]
    n = normal[valid]
    sid = sheet_id[valid]
    tree = cKDTree(p)

    idx_list = np.arange(len(p))
    if len(idx_list) > sample_cap:
        idx_list = idx_list[:: max(1, len(idx_list) // sample_cap)]

    violations = 0
    for i in idx_list:
        nbrs = tree.query_ball_point(p[i], r=max_dist_vx)
        if len(nbrs) <= 1:
            continue
        nbrs_arr = np.asarray(nbrs, dtype=np.int32)
        same = (sid[nbrs_arr] == sid[i]) & (nbrs_arr != i)
        if not same.any():
            continue
        cand = nbrs_arr[same]
        diff = p[cand] - p[i]
        dist = np.linalg.norm(diff, axis=-1)
        ok_d = (dist >= min_dist_vx) & (dist <= max_dist_vx)
        if not ok_d.any():
            continue
        u_diff = diff[ok_d] / (dist[ok_d, None] + 1e-9)
        proj = np.abs(u_diff @ n[i])
        # Normal alignment ensures it's an adjacent parallel wrap, not an in-sheet neighbor
        n_align = np.abs(n[cand[ok_d]] @ n[i])
        if np.any((proj >= radial_cos) & (n_align >= 0.70)):
            violations += 1
    return float(violations / max(1, len(idx_list)))


def compute_strip_quality(strip: np.ndarray, valid_mask: np.ndarray) -> dict[str, float]:
    """Compute fiber orientation coherence & FFT sharpness on a flattened recto strip."""
    if strip is None or strip.size < 256 or valid_mask.sum() < 64:
        return {"fiber_coherence": 0.0, "fft_sharpness": 0.0, "contrast_std": 0.0}
    img = np.asarray(strip, dtype=np.float32)
    m = np.asarray(valid_mask, dtype=bool)
    med = float(np.median(img[m]))
    filled = np.where(m, img, med)
    # Robust normalize
    lo, hi = np.percentile(img[m], [2, 98])
    norm = np.clip((filled - lo) / max(1e-3, hi - lo), 0.0, 1.0)

    # 2D structure tensor coherence (measures crisp directional papyrus fibers)
    gy = ndimage.sobel(norm, axis=0)
    gx = ndimage.sobel(norm, axis=1)
    jxx = ndimage.gaussian_filter(gx * gx, sigma=2.0)
    jyy = ndimage.gaussian_filter(gy * gy, sigma=2.0)
    jxy = ndimage.gaussian_filter(gx * gy, sigma=2.0)
    tr = jxx + jyy
    disc = np.sqrt(np.maximum(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy))
    coh = disc / (tr + 1e-6)
    # Erode mask slightly so boundary fill doesn't affect coherence
    m_inner = ndimage.binary_erosion(m, iterations=2)
    if m_inner.sum() < 32:
        m_inner = m
    fiber_coh = float(np.mean(coh[m_inner]))

    # High-frequency radial FFT sharpness ratio (power in [0.15..0.45] cycles/px vs total)
    win_y = np.hanning(norm.shape[0])
    win_x = np.hanning(norm.shape[1])
    w2 = np.outer(win_y, win_x)
    zm = (norm - float(norm[m].mean())) * m * w2
    fft = np.abs(np.fft.fftshift(np.fft.fft2(zm))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(norm.shape[0]))
    fx = np.fft.fftshift(np.fft.fftfreq(norm.shape[1]))
    rad = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    hf = (rad >= 0.12) & (rad <= 0.45)
    tot = rad >= 0.02
    sharp = float(fft[hf].sum() / (fft[tot].sum() + 1e-9))

    return {
        "fiber_coherence": fiber_coh,
        "fft_sharpness": sharp,
        "contrast_std": float(np.std(img[m])),
    }


def evaluate_result(
    res: SheetResult,
    gt_pts: np.ndarray,
    gt_patch_idx: np.ndarray,
    gt_wrap_ids: np.ndarray,
    num_gt_wraps: int,
    voxel_um: float,
    margin_vx: float = 8.0,
) -> dict[str, Any]:
    """Evaluate a SheetResult rigorously against ATLAS-15k GT and invariants."""
    vx2_to_cm2 = (voxel_um * 1e-4) ** 2

    # Build surface point cloud from dense reconstructed tifxyz grid nodes if available,
    # else fallback to surfel positions
    grid_pts_list = []
    grid_sid_list = []
    grid_area_by_sid: dict[int, float] = defaultdict(float)
    edge_errs = []
    area_log_errs = []
    ang_errs = []
    hole_fracs = []
    fiber_cohs = []
    fft_sharps = []
    strip_weights = []
    bleed_vals = []
    bleed_weights = []

    for g in res.grids:
        xyz = g["xyz"]
        val = g["valid"]
        step = float(g["step_vx"])
        sid = int(g["sheet_id"])
        if val.any():
            pts_g = xyz[val]
            grid_pts_list.append(pts_g)
            grid_sid_list.append(np.full(len(pts_g), sid, dtype=np.int32))
            # Hole fraction inside convex-ish bbox of valid mask
            filled = ndimage.binary_fill_holes(val)
            if filled.sum() > 0:
                hole_fracs.append(float((filled & ~val).sum() / filled.sum()))
        # Isometric distortion
        vu = val[:, :-1] & val[:, 1:]
        vv = val[:-1, :] & val[1:, :]
        if vu.any():
            du = np.linalg.norm(xyz[:, 1:][vu] - xyz[:, :-1][vu], axis=-1) / step
            edge_errs.append(np.abs(du - 1.0))
        if vv.any():
            dv = np.linalg.norm(xyz[1:, :][vv] - xyz[:-1, :][vv], axis=-1) / step
            edge_errs.append(np.abs(dv - 1.0))
        vq = val[:-1, :-1] & val[:-1, 1:] & val[1:, :-1] & val[1:, 1:]
        if vq.any():
            p00 = xyz[:-1, :-1][vq]
            e1 = xyz[:-1, 1:][vq] - p00
            e2 = xyz[1:, :-1][vq] - p00
            area = np.linalg.norm(np.cross(e1, e2), axis=-1)
            grid_area_by_sid[sid] += float(area.sum()) * vx2_to_cm2
            area_log_errs.append(np.abs(np.log((area + 1e-9) / (step * step))))
            cos_a = np.clip(
                np.sum(e1 * e2, axis=-1)
                / ((np.linalg.norm(e1, axis=-1) + 1e-9) * (np.linalg.norm(e2, axis=-1) + 1e-9)),
                -1.0,
                1.0,
            )
            ang_errs.append(np.abs(np.degrees(np.arccos(cos_a)) - 90.0))

        # Strip readability metrics
        if g.get("strip") is not None and val.sum() >= 64:
            sq = compute_strip_quality(g["strip"], val)
            w = float(val.sum())
            fiber_cohs.append(sq["fiber_coherence"] * w)
            fft_sharps.append(sq["fft_sharpness"] * w)
            strip_weights.append(w)
        if g.get("bleed_frac") is not None and val.sum() >= 16:
            w = float(val.sum())
            bleed_vals.append(float(g["bleed_frac"]) * w)
            bleed_weights.append(w)

    if grid_pts_list:
        pred_pts = np.concatenate(grid_pts_list, axis=0)
        pred_sid = np.concatenate(grid_sid_list, axis=0)
    else:
        vm = res.sheet_id >= 0
        pred_pts = res.pos[vm]
        pred_sid = res.sheet_id[vm]

    # Also evaluate surfel-level jump rate directly (comparable even if grids differ in density)
    active = res.sheet_id >= 0
    s_pos = res.pos[active]
    s_sid = res.sheet_id[active]

    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return {"method": res.method, "scroll": res.scroll, "error": "empty prediction or GT"}

    # Subsample GT if huge for deterministic fast KDTree
    gt_step = max(1, len(gt_pts) // 60000)
    gp = gt_pts[::gt_step]
    gw = gt_wrap_ids[::gt_step]

    # 1. Surface accuracy (GT -> Pred distance)
    pred_tree = cKDTree(pred_pts)
    gt_to_pred_d, _ = pred_tree.query(gp, k=1)
    surfel_tree = cKDTree(s_pos) if len(s_pos) > 0 else pred_tree
    gt_to_surfel_d, _ = surfel_tree.query(gp, k=1)

    # 2. Cross-winding sheet-jump / merger rate (Pred surfels & Grid nodes -> GT wrap IDs)
    gt_tree = cKDTree(gp)
    p_dist, p_nn = gt_tree.query(s_pos, k=1, distance_upper_bound=4.0)
    matched = np.isfinite(p_dist)
    total_matched = int(matched.sum())

    minority_matched = 0
    jump_free_area_cm2 = 0.0
    max_jump_free_area_cm2 = 0.0
    mergers_per_sheet = []
    sheet_purities = []
    if total_matched > 0:
        by_sheet: dict[int, Counter[int]] = defaultdict(Counter)
        for sid_v, gidx in zip(s_sid[matched].tolist(), p_nn[matched].tolist()):
            by_sheet[int(sid_v)][int(gw[gidx])] += 1
        for sid_v, cnt in by_sheet.items():
            tot_s = sum(cnt.values())
            if tot_s < 8:
                continue
            dom_wrap, dom_c = cnt.most_common(1)[0]
            # Significant wrap presence: >= 5 matched surfels AND >= 5% of matched surfels
            sig_wraps = [w for w, c in cnt.items() if c >= 5 and c / tot_s >= 0.05]
            mergers_per_sheet.append(max(1, len(sig_wraps)))
            minority_matched += tot_s - dom_c
            purity = dom_c / tot_s
            sheet_purities.append(purity)
            a_cm2 = grid_area_by_sid.get(sid_v, 0.0)
            # Jump-free credit: sheet has purity >= 0.90 (no cross-wrap merge)
            if purity >= 0.90:
                jump_free_area_cm2 += a_cm2
                max_jump_free_area_cm2 = max(max_jump_free_area_cm2, a_cm2)
        sheet_jump_rate = float(minority_matched / total_matched)
    else:
        sheet_jump_rate = 1.0

    # Also compute exact GT-to-Pred coverage AND multi-sheet jump rate at the dense grid level
    pg_dist, pg_nn = gt_tree.query(pred_pts, k=1, distance_upper_bound=4.0)
    pg_matched = np.isfinite(pg_dist)
    grid_minority = 0
    grid_total_m = int(pg_matched.sum())
    if grid_total_m > 0:
        by_g_sheet: dict[int, Counter[int]] = defaultdict(Counter)
        for sid_v, gidx in zip(pred_sid[pg_matched].tolist(), pg_nn[pg_matched].tolist()):
            by_g_sheet[int(sid_v)][int(gw[gidx])] += 1
        for sid_v, cnt in by_g_sheet.items():
            tot_s = sum(cnt.values())
            if tot_s >= 15:
                grid_minority += tot_s - cnt.most_common(1)[0][1]
        grid_jump_rate = float(grid_minority / grid_total_m)
    else:
        grid_jump_rate = 1.0

    # Pred-to-GT precision within GT-populated inner box
    g_lo = gp.min(0)
    g_hi = gp.max(0)
    in_gt_box = np.all((pred_pts >= g_lo + 4) & (pred_pts <= g_hi - 4), axis=1)
    if in_gt_box.any():
        p2g_d, _ = gt_tree.query(pred_pts[in_gt_box], k=1)
        p2g_med = float(np.median(p2g_d))
    else:
        p2g_med = float("nan")

    # 3. Topological invariants
    hol = compute_cycle_holonomy_defect_rate(
        len(res.pos), res.edge_u, res.edge_v, res.edge_k
    )
    dup_wrap_rate = compute_same_wrap_violations(
        res.pos, res.normal, res.sheet_id
    )

    all_edge_err = np.concatenate(edge_errs) if edge_errs else np.array([])
    all_area_err = np.concatenate(area_log_errs) if area_log_errs else np.array([])
    all_ang_err = np.concatenate(ang_errs) if ang_errs else np.array([])

    total_area_cm2 = float(sum(grid_area_by_sid.values()))
    w_strip = sum(strip_weights)
    w_bleed = sum(bleed_weights)

    return {
        "method": res.method,
        "scroll": res.scroll,
        "voxel_um": voxel_um,
        "num_gt_wraps": int(num_gt_wraps),
        "num_surfels": int(active.sum()),
        "num_sheets": int(len(grid_area_by_sid)),
        # Accuracy vs ATLAS-15k GT
        "gt_dist_med_vx": float(np.median(gt_to_pred_d)),
        "gt_dist_p90_vx": float(np.percentile(gt_to_pred_d, 90)),
        "gt_dist_med_um": float(np.median(gt_to_pred_d) * voxel_um),
        "gt_recall_2vx": float((gt_to_pred_d <= 2.0).mean()),
        "gt_recall_4vx": float((gt_to_pred_d <= 4.0).mean()),
        "surfel_dist_med_vx": float(np.median(gt_to_surfel_d)),
        "pred_to_gt_med_vx": p2g_med,
        # Sheet-jump / Merger rates
        "sheet_jump_rate": sheet_jump_rate,
        "grid_jump_rate": grid_jump_rate,
        "mean_gt_wraps_per_sheet": float(np.mean(mergers_per_sheet)) if mergers_per_sheet else 0.0,
        "mean_sheet_purity": float(np.mean(sheet_purities)) if sheet_purities else 0.0,
        # Topological invariants
        "dup_wrap_violation_rate": dup_wrap_rate,
        "cycle_holonomy_defect_rate": hol["cycle_defect_rate"],
        "tri_holonomy_bad": hol["tri_bad"],
        "tri_holonomy_total": hol["tri_total"],
        "quad_holonomy_bad": hol["quad_bad"],
        "quad_holonomy_total": hol["quad_total"],
        # Continuity
        "total_area_cm2": total_area_cm2,
        "jump_free_area_cm2": jump_free_area_cm2,
        "largest_jump_free_sheet_cm2": max_jump_free_area_cm2,
        "mean_hole_frac": float(np.mean(hole_fracs)) if hole_fracs else 0.0,
        # Isometric flattening distortion
        "edge_stretch_med": float(np.median(all_edge_err)) if all_edge_err.size else float("nan"),
        "edge_stretch_p90": float(np.percentile(all_edge_err, 90)) if all_edge_err.size else float("nan"),
        "edge_within_10pct": float((all_edge_err <= 0.10).mean()) if all_edge_err.size else 0.0,
        "area_log_err_med": float(np.median(all_area_err)) if all_area_err.size else float("nan"),
        "angle_err_deg_med": float(np.median(all_ang_err)) if all_ang_err.size else float("nan"),
        # Downstream readability / bleed-through
        "fiber_coherence": float(sum(fiber_cohs) / w_strip) if w_strip > 0 else 0.0,
        "fft_sharpness": float(sum(fft_sharps) / w_strip) if w_strip > 0 else 0.0,
        "slab_bleed_through_rate": float(sum(bleed_vals) / w_bleed) if w_bleed > 0 else 0.0,
        # Compute
        "runtime_s": float(res.runtime_s),
        "diagnostics": res.diagnostics,
    }
