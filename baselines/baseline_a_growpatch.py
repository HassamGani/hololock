"""Baseline A: Standard m7 crest extraction + GrowPatch-style connected-component tracing.

Represents the classic naive baseline used before winding-consistency solvers:
- Uses published m7 surface mask smoothed slightly for crest extraction & normals.
- Connects adjacent surfels by Euclidean distance + moderate normal alignment (no fork-cutting,
  no Y-junction detection, no cycle holonomy, no winding solve).
- Projects each connected component independently to tifxyz and samples fixed-depth CT slabs.
Classic failure modes: merges touching wraps across Y-junctions, misses low-m7 zones, bleeds
through adjacent wraps during slab rendering.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from eval.metrics import SheetResult
from hololock.stage1_crest import compute_stage1_features, extract_crest_surfels
from hololock.stage3_mesh import optimize_coupled_sheets
from hololock.stage4_render import render_sheets


def run_baseline_a(
    scroll: str,
    ct: np.ndarray,
    m7: np.ndarray,
    umb_xy_at_z: np.ndarray,
    lo_xyz: np.ndarray,
    cell_stride: int = 6,
    link_radius: float = 9.8,
    mesh_step_vx: float = 3.0,
    min_sheet_surfels: int = 16,
    half_slab_vx: float = 5.0,
) -> SheetResult:
    t0 = time.perf_counter()
    # Smooth m7 only (no CT Hessian enhancement, no junction risk)
    features = compute_stage1_features(
        ct, m7, umb_xy_at_z, lo_xyz, use_ct_enhance=False, use_junction_gate=False, use_mps=True
    )
    # Apply gentle Gaussian smoothing to binary m7 so crest extraction gets continuous normals
    from scipy.ndimage import gaussian_filter

    m7_smooth = gaussian_filter(features["m7_prob"], sigma=1.0).astype(np.float32)
    features["prob"] = m7_smooth

    surfels = extract_crest_surfels(
        features, cell_stride=cell_stride, prob_thresh=0.20, use_ct_peak_snap=False
    )
    pos = surfels["pos"]
    nrm = surfels["normal"]
    n = len(pos)

    if n == 0:
        ei = np.zeros((0,), np.int32)
        return SheetResult(
            method="BaselineA_m7_GrowPatch",
            scroll=scroll,
            pos=pos,
            normal=nrm,
            sheet_id=np.zeros((0,), np.int32),
            winding=np.zeros((0,), np.int32),
            edge_u=ei,
            edge_v=ei,
            edge_k=ei,
            edge_kind=np.zeros((0,), np.uint8),
            grids=[],
            runtime_s=time.perf_counter() - t0,
            diagnostics={"num_surfels": 0},
        )

    # Naive GrowPatch adjacency (no fork cutting, moderate normal threshold)
    Z, Y, X = m7_smooth.shape
    tree = cKDTree(pos)
    pairs = tree.query_pairs(r=link_radius, output_type="ndarray")
    eu_list, ev_list = [], []
    if len(pairs) > 0:
        u = pairs[:, 0].astype(np.int32)
        v = pairs[:, 1].astype(np.int32)
        diff = pos[v] - pos[u]
        dist = np.linalg.norm(diff, axis=1) + 1e-9
        ncos = np.sum(nrm[u] * nrm[v], axis=1)
        navg = nrm[u] + nrm[v]
        navg /= np.linalg.norm(navg, axis=1, keepdims=True) + 1e-9
        oop = np.abs(np.sum(diff * navg, axis=1))
        # Midpoint m7 bridge check (permissive — typical GrowPatch leaps across touching blobs!)
        mid = 0.5 * (pos[u] + pos[v])
        mx = np.clip(np.rint(mid[:, 0]).astype(np.int32), 0, X - 1)
        my = np.clip(np.rint(mid[:, 1]).astype(np.int32), 0, Y - 1)
        mz = np.clip(np.rint(mid[:, 2]).astype(np.int32), 0, Z - 1)
        mp = m7_smooth[mz, my, mx]
        ok = (ncos >= 0.65) & (oop <= 4.5) & (mp >= 0.14)
        eu_list = u[ok]
        ev_list = v[ok]
    else:
        eu_list = np.zeros((0,), np.int32)
        ev_list = np.zeros((0,), np.int32)

    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in zip(eu_list.tolist(), ev_list.tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    sheet_id = np.full(n, -1, dtype=np.int32)
    nxt = 0
    for _, mem in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(mem) >= min_sheet_surfels:
            sheet_id[mem] = nxt
            nxt += 1

    winding = np.zeros(n, dtype=np.int32)
    ek = np.zeros(len(eu_list), dtype=np.int32)
    ekind = np.zeros(len(eu_list), dtype=np.uint8)

    grids = optimize_coupled_sheets(
        surfels,
        sheet_id,
        winding,
        features,
        step_vx=mesh_step_vx,
        use_coupled_opt=False,
    )
    grids = render_sheets(
        ct, grids, adaptive_clamp=False, half_slab_vx=half_slab_vx
    )

    return SheetResult(
        method="BaselineA_m7_GrowPatch",
        scroll=scroll,
        pos=pos,
        normal=nrm,
        sheet_id=sheet_id,
        winding=winding,
        edge_u=eu_list,
        edge_v=ev_list,
        edge_k=ek,
        edge_kind=ekind,
        grids=grids,
        runtime_s=time.perf_counter() - t0,
        diagnostics={"num_surfels": n, "num_sheets": nxt, "num_edges": int(len(eu_list))},
    )
