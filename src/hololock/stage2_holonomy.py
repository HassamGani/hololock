"""Stage 2: Holonomy-Locked Topological Winding & Y-Junction Decoupling.

Builds a fiber- and junction-weighted surfel adjacency + normal-ray graph representing
the discrete winding 1-form ω(e) ∈ {0, +1, -1}, then:
1. Computes continuous Helmholtz-Hodge decomposition min_φ Σ w_e (φ_v - φ_u - ω_e)^2
   so the curl residual r_e concentrates cleanly on minimal Y-junction cut edges.
2. Runs C++20 exact short-cycle (3-cycle and ray-plaquette 4-cycle) holonomy enumeration
   & iterative minimal defect cutting until local cycle holonomy defects = 0.
3. Contracts clean, curl-free in-sheet surfels into single-sheet super-patches (splitting
   suspect high-Hodge-residual edges and self-overlapping patches before contraction!).
4. Solves exact global integer windings on the patch graph via C++20 Dinic submodular
   unit-step min-cut. Retaining edges with w[v] - w[u] == k gives zero curl around
   any cycle by telescoping.
5. Partitions uncut links into charts subject to layer and normal constraints.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree

from . import hololock_core
from .seams import _compact, continue_charts, defrag_charts, link_strength, precision_partition, stitch_charts


def build_surfel_graph(
    surfels: dict[str, np.ndarray],
    prob_vol: np.ndarray,
    ct_smooth: np.ndarray,
    cell_stride: int = 6,
    link_radius: float = 9.8,
    ray_min: float = 4.5,
    ray_max: float = 34.0,
    use_junction_gate: bool = True,
    use_fiber_weights: bool = True,
    fork_cut: bool = True,
) -> dict[str, np.ndarray]:
    """Build canonical undirected surfel graph with sheet links (k=0) and normal-ray links (k=+1)."""
    return hololock_core.build_surfel_graph(
        surfels["pos"], surfels["normal"], surfels["fiber_dir"], surfels["fiber_coh"],
        surfels["junction_risk"], surfels["score"], prob_vol, cell_stride,
        link_radius, ray_min, ray_max, use_junction_gate, use_fiber_weights, fork_cut,
    )


def compute_hodge_curl_residual(
    n_nodes: int,
    eu: np.ndarray,
    ev: np.ndarray,
    ek: np.ndarray,
    ew: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Continuous Helmholtz-Hodge decomposition of the winding 1-form ω = ek."""
    m = len(eu)
    if n_nodes <= 1 or m == 0:
        return np.zeros(n_nodes, np.float32), np.zeros(m, np.float32)

    w = np.maximum(ew.astype(np.float64), 1e-4)
    k = ek.astype(np.float64)
    row = np.concatenate([eu, ev, eu, ev])
    col = np.concatenate([eu, ev, ev, eu])
    val = np.concatenate([w, w, -w, -w])
    L = sp.coo_matrix((val, (row, col)), shape=(n_nodes, n_nodes)).tocsc()
    L = L + sp.eye(n_nodes, format="csc") * 1e-5
    b = np.zeros(n_nodes, dtype=np.float64)
    np.add.at(b, ev, w * k)
    np.add.at(b, eu, -w * k)

    phi, info = spla.cg(L, b, rtol=1e-5, maxiter=2000)
    if info != 0:
        phi = spla.spsolve(L, b)
    res = (phi[ev] - phi[eu]) - k
    return phi.astype(np.float32), np.abs(res).astype(np.float32)


def contract_to_patch_graph(
    n_nodes: int,
    eu: np.ndarray,
    ev: np.ndarray,
    ek: np.ndarray,
    ew: np.ndarray,
    ekind: np.ndarray,
    edge_merge_mask: np.ndarray,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Contract nodes linked by `edge_merge_mask` (k==0) into super-patches."""
    node_pid = hololock_core.components(n_nodes, eu, ev, edge_merge_mask & (ekind == 0))
    nxt = int(node_pid.max(initial=-1)) + 1

    agg: dict[tuple[int, int, int], float] = {}
    agg_kind: dict[tuple[int, int, int], int] = {}
    pa_all = node_pid[eu]
    pb_all = node_pid[ev]
    cross = pa_all != pb_all
    for a, b, k, w, kd in zip(
        pa_all[cross].tolist(),
        pb_all[cross].tolist(),
        ek[cross].tolist(),
        ew[cross].tolist(),
        ekind[cross].tolist(),
    ):
        key = (a, b, k) if a < b else (b, a, -k)
        agg[key] = agg.get(key, 0.0) + float(w)
        agg_kind[key] = int(kd)

    if not agg:
        ei = np.zeros((0,), np.int32)
        return node_pid, nxt, ei, ei, ei, np.zeros((0,), np.float32), np.zeros((0,), np.uint8)

    keys = sorted(agg.keys())
    pu = np.array([k[0] for k in keys], dtype=np.int32)
    pv = np.array([k[1] for k in keys], dtype=np.int32)
    pk = np.array([k[2] for k in keys], dtype=np.int32)
    pw = np.array([agg[k] for k in keys], dtype=np.float32)
    pkind = np.array([agg_kind[k] for k in keys], dtype=np.uint8)
    return node_pid, nxt, pu, pv, pk, pw, pkind


def _decouple_overlapping_patches_mincut(
    pos: np.ndarray,
    nrm: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    ew: np.ndarray,
    ekind: np.ndarray,
    hodge_res: np.ndarray,
    merge_mask: np.ndarray,
    max_rounds: int = 32,
    min_patch_size: int = 18,
) -> tuple[np.ndarray, int]:
    """Exact s-t min-cut Y-junction neck decoupler for self-overlapping patches.

    Whenever a single connected patch contains radially aligned overlapping surfels
    `(a, b)` with `4.2 <= (p_b - p_a)·n <= 26.0 vx`, `perp <= 3.6 vx`, `n_cos >= 0.72`,
    it solves an exact C++20 Dinic min-cut inside that patch separating inner wrap seeds
    from outer wrap seeds — with edge capacities damped by Hodge curl residual so the cut
    slices precisely through the Y-junction neck!
    """
    cap = (ew * np.exp(-3.5 * hodge_res)).astype(np.float32)
    return hololock_core.decouple_necks(
        pos, nrm, eu, ev, cap, merge_mask & (ekind == 0), max_rounds, min_patch_size
    )


def solve_hololock_stage2(
    surfels: dict[str, np.ndarray],
    graph: dict[str, np.ndarray],
    use_hodge_holonomy: bool = True,
    min_sheet_surfels: int = 16,
    consolidation_merge: bool = False,
    use_chart_partition=True,
    features=None,
    use_precision_cuts=True,
    use_stitching=True,
    use_defrag=True,
    min_chart_support=8,
) -> dict[str, Any]:
    """Run Stage 2 holonomy-locked winding solve and extract jump-free sheet IDs."""
    n = len(surfels["pos"])
    eu, ev, ek, ew, ekind = graph["u"], graph["v"], graph["k"], graph["w"], graph["kind"]
    if n == 0 or len(eu) == 0:
        return {
            "winding": np.zeros(n, np.int32),
            "sheet_id": np.full(n, -1, np.int32),
            "edge_u": eu,
            "edge_v": ev,
            "edge_k": ek,
            "edge_kind": ekind,
            "diagnostics": {},
        }

    diag: dict[str, Any] = {
        "init_edges": int(len(eu)),
        "init_sheet_edges": int((ekind == 0).sum()),
        "init_ray_edges": int((ekind == 1).sum()),
    }

    if use_hodge_holonomy:
        _, hodge_res = compute_hodge_curl_residual(n, eu, ev, ek, ew)
        diag["hodge_res_p90"] = float(np.percentile(hodge_res, 90))
        diag["hodge_res_max"] = float(hodge_res.max())

        lock_res = hololock_core.holonomy_lock(
            n, eu, ev, ek, ew, hodge_res, max_rounds=80, res_weight=4.5
        )
        alive = lock_res["alive"].astype(bool)
        diag.update(
            {
                "hol_rounds": int(lock_res["rounds"]),
                "hol_short_edges_cut": int(lock_res["edges_cut"]),
                "hol_init_tri_bad": int(lock_res["init_tri_bad"]),
                "hol_init_tri_total": int(lock_res["init_tri_total"]),
                "hol_init_quad_bad": int(lock_res["init_quad_bad"]),
                "hol_init_quad_total": int(lock_res["init_quad_total"]),
                "hol_final_tri_bad": int(lock_res["final_tri_bad"]),
                "hol_final_quad_bad": int(lock_res["final_quad_bad"]),
            }
        )

        # Sever suspect high-curl sheet edges before patch contraction
        curl_ok = alive & ~((ekind == 0) & (hodge_res >= 0.30))
        diag["hodge_curl_edges_cut"] = int((alive & ~curl_ok).sum())
        sub_eu, sub_ev, sub_ek, sub_ew, sub_ekind = (
            eu[curl_ok], ev[curl_ok], ek[curl_ok], ew[curl_ok], ekind[curl_ok]
        )
        sub_res = hodge_res[curl_ok]
        merge_mask = (sub_ekind == 0) & (sub_res < 0.20)

        # Exact s-t min-cut Y-junction neck decoupler on any remaining self-overlapping patch!
        merge_mask, mc_cuts = _decouple_overlapping_patches_mincut(
            surfels["pos"], surfels["normal"], sub_eu, sub_ev, sub_ew, sub_ekind, sub_res, merge_mask
        )
        diag["mincut_neck_edges_cut"] = int(mc_cuts)
    else:
        sub_eu, sub_ev, sub_ek, sub_ew, sub_ekind = eu, ev, ek, ew, ekind
        sub_res = None
        merge_mask = sub_ekind == 0

    node_pid, n_patches, pu, pv, pk, pw, pkind = contract_to_patch_graph(
        n, sub_eu, sub_ev, sub_ek, sub_ew, sub_ekind, merge_mask
    )

    diag["n_patches"] = int(n_patches)
    diag["n_patch_edges"] = int(len(pu))

    p_wind = hololock_core.solve_l1_winding(n_patches, pu, pv, pk, pw, max_iters=60)
    winding = p_wind[node_pid]

    consistent = (winding[sub_ev] - winding[sub_eu]) == sub_ek
    c_eu, c_ev, c_ek, c_ew, c_ekind = (
        sub_eu[consistent],
        sub_ev[consistent],
        sub_ek[consistent],
        sub_ew[consistent],
        sub_ekind[consistent],
    )
    diag["final_edges"] = int(len(c_eu))
    diag["inconsistent_dropped"] = int((~consistent).sum())

    labels = hololock_core.components(n, c_eu, c_ev, c_ekind == 0)

    # Fiber- & coplanarity-verified same-winding consolidation across small cracks
    if consolidation_merge and n > 0:
        pos = surfels["pos"]
        nrm = surfels["normal"]
        fdir = surfels["fiber_dir"]
        fcoh = surfels["fiber_coh"]
        comp_sizes = np.bincount(labels)
        parent = list(range(len(comp_sizes)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        tree = cKDTree(pos)
        pairs = tree.query_pairs(r=18.0, output_type="ndarray")
        merged_count = 0
        if len(pairs) > 0:
            for a, b in pairs.tolist():
                ra, rb = find(labels[a]), find(labels[b])
                if ra == rb or int(winding[a]) != int(winding[b]):
                    continue
                if comp_sizes[ra] < 6 or comp_sizes[rb] < 6:
                    continue
                if float(np.dot(nrm[a], nrm[b])) < 0.90:
                    continue
                diff = pos[b] - pos[a]
                dn = abs(float(np.dot(diff, 0.5 * (nrm[a] + nrm[b]))))
                if dn > 2.2:
                    continue
                if float(min(fcoh[a], fcoh[b])) > 0.35 and abs(float(np.dot(fdir[a], fdir[b]))) < 0.65:
                    continue
                parent[rb] = ra
                comp_sizes[ra] += comp_sizes[rb]
                merged_count += 1
        diag["consolidation_merges"] = merged_count
        roots = np.array([find(i) for i in range(len(parent))], dtype=np.int32)
        _, first, inv = np.unique(roots[labels], return_index=True, return_inverse=True)
        labels = np.argsort(np.argsort(first))[inv]

    sizes = np.bincount(labels)
    order = np.argsort(-sizes, kind="stable")
    order = order[sizes[order] >= min_sheet_surfels]
    nxt = len(order)
    ids = np.full(len(sizes), -1, np.int32)
    ids[order] = np.arange(nxt)
    sheet_id = ids[labels]
    if use_hodge_holonomy and use_chart_partition and not consolidation_merge:
        # A common winding does not guarantee a single-valued UV projection.
        # Grow charts on uncut links, limiting normal dispersion to about 20°.
        keep = merge_mask[consistent]
        sheet_id = hololock_core.partition_charts(
            surfels["pos"], surfels["normal"], sheet_id,
            c_eu[keep], c_ev[keep], c_ew[keep], min_sheet_surfels, 0.94,
        )
        diag["before_partition"] = nxt
        diag["partition_charts"] = int(sheet_id.max(initial=-1)) + 1
        if features is not None:
            original = sheet_id
            u, v = c_eu[keep], c_ev[keep]
            uncut_u, uncut_v = u, v
            interior = (original[u] >= 0) & (original[u] == original[v])
            strength = link_strength(surfels, u, v, c_ew[keep])
            uncut_strength = strength
            if use_precision_cuts:
                strong = interior & (strength >= .15)
                parts = hololock_core.components(n, u, v, strong)
                sheet_id = _compact(np.where(sheet_id >= 0, parts, -1), min(6, min_sheet_surfels))
            diag["before_stitch"] = int(sheet_id.max(initial=-1)) + 1
            blocked = (ekind == 0) & ~curl_ok
            cut = (sub_ekind == 0) & ~merge_mask
            cut_u = np.r_[eu[blocked], sub_eu[cut]]
            cut_v = np.r_[ev[blocked], sub_ev[cut]]
            if use_stitching:
                sheet_id, (a, b) = stitch_charts(
                    surfels, sheet_id, winding, features["prob"], features["ct_smooth"],
                    cut_u, cut_v)
                diag["seam_merges"] = len(a) // 2
                u, v = np.r_[u, a], np.r_[v, b]
                strength = np.r_[strength, link_strength(surfels, a, b, .3)]
                c_eu, c_ev = np.r_[c_eu, a], np.r_[c_ev, b]
                c_ek = np.r_[c_ek, np.zeros(len(a), c_ek.dtype)]
                c_ekind = np.r_[c_ekind, np.zeros(len(a), c_ekind.dtype)]
            sheet_id = _compact(sheet_id, min_sheet_surfels)
            if use_precision_cuts:
                sheet_id = precision_partition(surfels, sheet_id, u, v, strength, min_sheet_surfels, 32)
                before = int((sheet_id >= 0).sum())
                # Keep connected remnants of the original uncut chart separate from
                # the precision cores. They need independent support to form a grid.
                orphan = (sheet_id < 0) & (original >= 0)
                remnants = interior & orphan[uncut_u] & orphan[uncut_v]
                labels = hololock_core.components(n, uncut_u, uncut_v, remnants)
                islands = _compact(np.where(orphan, labels, -1), min_sheet_surfels)
                sheet_id = np.where(islands >= 0, islands + sheet_id.max() + 1, sheet_id)
                diag["independent_surfels"] = int((sheet_id >= 0).sum()) - before
            diag["before_support"] = int(len(np.unique(sheet_id[sheet_id >= 0])))
            support = min(min_chart_support, n // 256)
            diag["support_floor"] = support
            mass = np.bincount(sheet_id + 1, surfels["planarity"])
            diag["support_excluded"] = int(((sheet_id >= 0) & (mass[sheet_id + 1] < support)).sum())
            sheet_id = _compact(np.where(mass[sheet_id + 1] >= support, sheet_id, -1), min_sheet_surfels)
            if use_precision_cuts:
                before = int((sheet_id >= 0).sum())
                sheet_id = continue_charts(surfels, sheet_id, winding, uncut_u, uncut_v,
                                           uncut_strength, cut_u, cut_v)
                diag["fringe_recovered"] = int((sheet_id >= 0).sum()) - before
            if use_stitching and use_defrag:
                sheet_id, (da, db), n_defrag = defrag_charts(
                    surfels, sheet_id, winding, features["prob"], features["ct_smooth"],
                    cut_u, cut_v,
                )
                diag["defrag_merges"] = int(n_defrag)
                if len(da):
                    c_eu = np.r_[c_eu, da]
                    c_ev = np.r_[c_ev, db]
                    c_ek = np.r_[c_ek, np.zeros(len(da), c_ek.dtype)]
                    c_ekind = np.r_[c_ekind, np.zeros(len(da), c_ekind.dtype)]
                sheet_id = _compact(sheet_id, min_sheet_surfels)
            retained = (c_ekind != 0) | ((sheet_id[c_eu] >= 0) & (sheet_id[c_eu] == sheet_id[c_ev]))
            retained[:len(keep)] &= keep | (c_ekind[:len(keep)] != 0)
            c_eu, c_ev, c_ek, c_ekind = (x[retained] for x in (c_eu, c_ev, c_ek, c_ekind))
            diag["final_edges"] = len(c_eu)
        nxt = int(sheet_id.max(initial=-1)) + 1
    diag["num_sheets"] = nxt

    return {
        "winding": winding,
        "sheet_id": sheet_id,
        "edge_u": c_eu,
        "edge_v": c_ev,
        "edge_k": c_ek,
        "edge_kind": c_ekind,
        "diagnostics": diag,
    }
