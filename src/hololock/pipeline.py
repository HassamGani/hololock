"""End-to-end HoloLock pipeline (Stages 1–4) with clean ablation switches."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from eval.metrics import SheetResult
from .seams import ct_bridge_edges
from .stage1_crest import compute_stage1_features, extract_crest_surfels
from .stage2_holonomy import build_surfel_graph, solve_hololock_stage2
from .stage3_mesh import export_grids_to_tifxyz, optimize_coupled_sheets
from .stage4_render import render_sheets


def run_hololock(
    scroll: str,
    ct: np.ndarray | None,
    m7: np.ndarray | None,
    umb_xy_at_z: np.ndarray,
    lo_xyz: np.ndarray,
    cell_stride: int = 6,
    link_radius: float = 12.0,
    mesh_step_vx: float = 2.5,
    prob_thresh: float = 0.24,
    min_sheet_surfels: int = 16,
    half_slab_vx: float = 5.0,
    d_min_vx: float = 4.5,
    # Ablation switches
    use_ct_enhance: bool = True,
    use_junction_gate: bool = True,
    use_fiber_weights: bool = True,
    use_hodge_holonomy: bool = True,
    use_coupled_opt: bool = True,
    use_adaptive_slab: bool = True,
    consolidation_merge: bool = False,
    method_name: str = "HoloLock",
    export_tifxyz_dir: str | Path | None = None,
    use_mps: bool = True,
    use_chart_partition=True,
    use_ct_refine=True,
    use_precision_cuts=True,
    use_stitching=True,
    use_defrag=True,
    use_ct_bridge=True,
    fork_cut=False,
    min_chart_support=8,
    wsm=None,
    use_intrinsic_flatten: bool = True,
    slim_iters: int = 8,
) -> SheetResult:
    t0 = time.perf_counter()

    # Stage 1: Fiber-aware anisotropic crest & recto enhancement + Y-junction detection
    t1 = time.perf_counter()
    if wsm is not None:
        from .wsm import filter_wsm_links, wsm_features
        if m7 is not None or ct is not None:
            raise ValueError("Use a single WSM bundle with optional CT for rendering")
        features = wsm_features(wsm, umb_xy_at_z, lo_xyz)
        ct = wsm["ct"] if wsm["ct"] is not None else wsm["prob"]
        use_ct_enhance = use_fiber_weights = use_stitching = use_defrag = use_ct_bridge = False
        fork_cut = True
        method_name = "HoloLock_WSM"
    else:
        features = compute_stage1_features(
            ct,
            m7,
            umb_xy_at_z,
            lo_xyz,
            use_ct_enhance=use_ct_enhance,
            use_junction_gate=use_junction_gate,
            use_mps=use_mps,
            compact=True,
        )
    surfels = extract_crest_surfels(
        features,
        cell_stride=cell_stride,
        prob_thresh=prob_thresh,
        use_ct_peak_snap=True,
    )
    features.pop('st_j', None)
    s1_time = time.perf_counter() - t1

    # Stage 2: Holonomy-locked topological winding & Y-junction decoupling
    t2 = time.perf_counter()
    graph = build_surfel_graph(
        surfels,
        features["prob"],
        features["ct_smooth"],
        cell_stride=cell_stride,
        link_radius=link_radius,
        ray_min=4.5,
        ray_max=34.0,
        use_junction_gate=use_junction_gate,
        use_fiber_weights=use_fiber_weights,
        fork_cut=fork_cut,
    )
    if use_ct_bridge and wsm is None:
        graph = ct_bridge_edges(
            surfels,
            graph,
            features["ct_smooth"],
            d_min=max(2.0, link_radius - 0.5),
        )
    if wsm is not None:
        graph = filter_wsm_links(graph, surfels["pos"], wsm)
    s2 = solve_hololock_stage2(
        surfels,
        graph,
        use_hodge_holonomy=use_hodge_holonomy,
        min_sheet_surfels=min_sheet_surfels,
        consolidation_merge=consolidation_merge,
        use_chart_partition=use_chart_partition,
        features=features,
        use_precision_cuts=use_precision_cuts,
        use_stitching=use_stitching,
        use_defrag=use_defrag,
        min_chart_support=min_chart_support,
    )
    s2_time = time.perf_counter() - t2

    # Stage 3: Coupled multi-sheet elastic tifxyz mesh optimization & gap bridging
    t3 = time.perf_counter()
    grids = optimize_coupled_sheets(
        surfels,
        s2["sheet_id"],
        s2["winding"],
        features,
        step_vx=mesh_step_vx,
        use_coupled_opt=use_coupled_opt,
        d_min_vx=d_min_vx,
        use_ct_refine=use_ct_refine and use_ct_enhance,
        use_mps=use_mps,
        use_intrinsic_flatten=use_intrinsic_flatten,
        slim_iters=slim_iters,
    )
    s3_time = time.perf_counter() - t3

    # Stage 4: Adaptive inter-sheet clamped slab rendering (zero bleed-through)
    t4 = time.perf_counter()
    grids = render_sheets(
        ct,
        grids,
        adaptive_clamp=use_adaptive_slab,
        half_slab_vx=half_slab_vx,
    )
    s4_time = time.perf_counter() - t4

    if export_tifxyz_dir is not None:
        export_grids_to_tifxyz(grids, export_tifxyz_dir, lo_xyz, prefix=f"{scroll}_hololock")

    diag = dict(s2["diagnostics"])
    if wsm is not None:
        diag.update(mode="wsm", render_source="ct" if wsm["ct"] is not None else "band_p")
    diag.update(
        {
            "num_surfels": int(len(surfels["pos"])),
            "stage1_s": round(s1_time, 3),
            "stage2_s": round(s2_time, 3),
            "stage3_s": round(s3_time, 3),
            "stage4_s": round(s4_time, 3),
            "device": features["device"],
        }
    )

    return SheetResult(
        method=method_name,
        scroll=scroll,
        pos=surfels["pos"],
        normal=surfels["normal"],
        sheet_id=s2["sheet_id"],
        winding=s2["winding"],
        edge_u=s2["edge_u"],
        edge_v=s2["edge_v"],
        edge_k=s2["edge_k"],
        edge_kind=s2["edge_kind"],
        grids=grids,
        runtime_s=time.perf_counter() - t0,
        diagnostics=diag,
    )
