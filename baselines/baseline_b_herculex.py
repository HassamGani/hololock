"""Baseline B: HerculeX-style patch-contracted surfel graph + 8-draw reweighted min-cut.

Faithful reproduction of the Nov 2026 Progress Prize winning architecture (`adambetka2/HerculeX`
`unroll/trace.c` + `unroll/winding/level_solver.c`):
- Uses smoothed m7 surface predictions (no CT Hessian fusion, no fiber weights, no junction-risk gating).
- Extracts one crest surfel per cell with outward normal from umbilicus.
- Links adjacent surfels with strong normal alignment, cuts forks where branches diverge.
- Casts normal rays voting +1 to the next wrap outward.
- Contracts connected in-sheet fork-cut surfels into patches (matching HerculeX `trace.c`!).
- Solves weighted L1 integer winding min Σ w |f_b - f_a - k| on the patch graph via exact C++20
  Dinic unit-step min-cut across **8 Gamma(2, 0.5) exponentially reweighted draws**, merging two
  patches only when >= 6 of 8 draws agree.
- Flattens pieces independently to tifxyz (no coupled barrier optimization) and samples fixed-depth CT slabs.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.ndimage import gaussian_filter

from eval.metrics import SheetResult
from hololock import hololock_core
from hololock.stage1_crest import compute_stage1_features, extract_crest_surfels
from hololock.stage2_holonomy import build_surfel_graph, contract_to_patch_graph
from hololock.stage3_mesh import optimize_coupled_sheets
from hololock.stage4_render import render_sheets


def run_baseline_b(
    scroll: str,
    ct: np.ndarray,
    m7: np.ndarray,
    umb_xy_at_z: np.ndarray,
    lo_xyz: np.ndarray,
    cell_stride: int = 6,
    link_radius: float = 9.8,
    mesh_step_vx: float = 3.0,
    draws: int = 8,
    min_votes: int = 6,
    min_sheet_surfels: int = 16,
    half_slab_vx: float = 5.0,
) -> SheetResult:
    t0 = time.perf_counter()
    features = compute_stage1_features(
        ct, m7, umb_xy_at_z, lo_xyz, use_ct_enhance=False, use_junction_gate=False, use_mps=True
    )
    m7_smooth = gaussian_filter(features["m7_prob"], sigma=1.0).astype(np.float32)
    features["prob"] = m7_smooth

    surfels = extract_crest_surfels(
        features, cell_stride=cell_stride, prob_thresh=0.20, use_ct_peak_snap=True
    )
    n = len(surfels["pos"])

    graph = build_surfel_graph(
        surfels,
        m7_smooth,
        features["ct_smooth"],
        cell_stride=cell_stride,
        link_radius=link_radius,
        ray_min=4.5,
        ray_max=34.0,
        use_junction_gate=False,
        use_fiber_weights=False,
        fork_cut=True,
    )
    eu, ev, ek, ew, ekind = graph["u"], graph["v"], graph["k"], graph["w"], graph["kind"]

    if n == 0 or len(eu) == 0:
        return SheetResult(
            method="BaselineB_HerculeX_ReweightedMinCut",
            scroll=scroll,
            pos=surfels["pos"],
            normal=surfels["normal"],
            sheet_id=np.full(n, -1, np.int32),
            winding=np.zeros(n, np.int32),
            edge_u=eu,
            edge_v=ev,
            edge_k=ek,
            edge_kind=ekind,
            grids=[],
            runtime_s=time.perf_counter() - t0,
            diagnostics={"num_surfels": n},
        )

    # Patch contraction (matching HerculeX: form fork-cut in-sheet patches, then solve winding on patch graph!)
    node_pid, n_patches, pu, pv, pk, pw, pkind = contract_to_patch_graph(
        n, eu, ev, ek, ew, ekind, ekind == 0
    )

    sol = hololock_core.solve_herculex_reweighted(
        n_patches, pu, pv, pk, pw, draws=draws, max_iters=40, seed=20261118
    )
    p_wind = sol["winding"]
    votes = sol["votes"]
    winding = p_wind[node_pid]

    # Merge patches connected by k==0 edges when >= 6/8 draws agree
    p_parent = list(range(n_patches))

    def pfind(a: int) -> int:
        while p_parent[a] != a:
            p_parent[a] = p_parent[p_parent[a]]
            a = p_parent[a]
        return a

    kept_patch = votes >= min_votes
    for a, b, kd, kp in zip(pu.tolist(), pv.tolist(), pkind.tolist(), kept_patch.tolist()):
        if kd == 0 and kp:
            ra, rb = pfind(a), pfind(b)
            if ra != rb:
                p_parent[rb] = ra

    # Keep surfel-level edges that belong to same patch OR agreed across >= 6/8 draws
    agreed_pairs = set()
    for a, b, k, kp in zip(pu.tolist(), pv.tolist(), pk.tolist(), kept_patch.tolist()):
        if kp:
            agreed_pairs.add((a, b, k))
    pa_all = node_pid[eu]
    pb_all = node_pid[ev]
    keep_e = np.zeros(len(eu), dtype=bool)
    for i in range(len(eu)):
        pa, pb, k = int(pa_all[i]), int(pb_all[i]), int(ek[i])
        if pa == pb:
            keep_e[i] = True
        else:
            key = (pa, pb, k) if pa < pb else (pb, pa, -k)
            if key in agreed_pairs:
                keep_e[i] = True
    k_eu, k_ev, k_ek, k_ekind = eu[keep_e], ev[keep_e], ek[keep_e], ekind[keep_e]

    # Assign final sheet IDs by merged patch components
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(pfind(int(node_pid[i])), []).append(i)
    sheet_id = np.full(n, -1, dtype=np.int32)
    nxt = 0
    for _, mem in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(mem) >= min_sheet_surfels:
            sheet_id[mem] = nxt
            nxt += 1

    # Independent flattening (no coupled multi-sheet barrier optimization!)
    grids = optimize_coupled_sheets(
        surfels,
        sheet_id,
        winding,
        features,
        step_vx=mesh_step_vx,
        use_coupled_opt=False,
    )
    # Fixed-depth slab rendering (no adaptive inter-sheet Voronoi clamping!)
    grids = render_sheets(
        ct, grids, adaptive_clamp=False, half_slab_vx=half_slab_vx
    )

    return SheetResult(
        method="BaselineB_HerculeX_ReweightedMinCut",
        scroll=scroll,
        pos=surfels["pos"],
        normal=surfels["normal"],
        sheet_id=sheet_id,
        winding=winding,
        edge_u=k_eu,
        edge_v=k_ev,
        edge_k=k_ek,
        edge_kind=k_ekind,
        grids=grids,
        runtime_s=time.perf_counter() - t0,
        diagnostics={
            "num_surfels": n,
            "n_patches": int(n_patches),
            "n_patch_edges": int(len(pu)),
            "kept_edges": int(keep_e.sum()),
            "num_sheets": nxt,
        },
    )
