"""Stage 4: Inter-sheet slab rendering.

The common bleed metric uses the original projected cone distances. Adaptive
sampling also checks all nearby other-sheet nodes for closer Voronoi bisectors.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from . import hololock_core


def render_sheets(
    ct: np.ndarray,
    grids: list[dict[str, Any]],
    adaptive_clamp: bool = True,
    half_slab_vx: float = 5.0,
    n_samples: int = 9,
    voronoi_alpha: float = 0.45,
) -> list[dict[str, Any]]:
    """Render flattened recto strips & compute the projected bleed-through fraction.

    Each grid dict is enriched in-place with:
    - `strip`: (H, W) float32 rendered recto intensity image
    - `bleed_frac`: fraction of slab sample offsets exceeding `0.5 * nearest_neighbor_sheet_dist`
    - `d_in`, `d_out`: projected cone distances for the shared bleed metric
    - `slab_lo`, `slab_hi`: actual nonnegative inward and outward sampling widths
    """
    if not grids:
        return grids
    if half_slab_vx <= 0 or not np.isfinite(half_slab_vx) or n_samples < 1:
        raise ValueError("Expected a positive finite slab width and at least one sample")
    if adaptive_clamp and not 0 <= voronoi_alpha < 0.5:
        raise ValueError("voronoi_alpha must be in [0, 0.5)")
    ct_f = ct.astype(np.float32, copy=False)
    pts_all = np.concatenate([g["xyz"][g["valid"]] for g in grids])
    nrm_all = np.concatenate([g["nrm"][g["valid"]] for g in grids])
    sizes = [int(g["valid"].sum()) for g in grids]
    ids = np.repeat(np.arange(len(grids), dtype=np.int32), sizes)
    bounds = np.empty((0, 4), dtype=np.float32)
    if len(pts_all):
        k = min(20, len(pts_all))
        idxs = cKDTree(pts_all).query(pts_all, k=k, distance_upper_bound=26.0, workers=4)[1]
        bounds = hololock_core.mesh_clearances(
            pts_all, nrm_all, ids, idxs.reshape(len(pts_all), k), half_slab_vx, adaptive_clamp
        )
        del idxs

    rel_u = np.linspace(-1.0, 1.0, n_samples, dtype=np.float32) if n_samples > 1 else np.zeros(1, np.float32)
    w_s = np.exp(-0.5 * (rel_u / 0.55) ** 2).astype(np.float32)
    w_s /= w_s.sum()
    d_in, d_out, safe_in, safe_out = bounds.T
    if adaptive_clamp:
        lo_t = np.minimum(half_slab_vx, voronoi_alpha * safe_in)
        hi_t = np.minimum(half_slab_vx, voronoi_alpha * safe_out)
    else:
        lo_t = hi_t = np.full(len(pts_all), half_slab_vx, dtype=np.float32)

    t_mat = rel_u[None, :] * np.where(rel_u[None, :] < 0, lo_t[:, None], hi_t[:, None])
    bleed = (t_mat < -0.5 * d_in[:, None]) | (t_mat > 0.5 * d_out[:, None])
    stack = hololock_core.sample_rays(ct_f, pts_all, nrm_all, t_mat)
    face = 0.55 * (stack @ w_s) + 0.45 * np.percentile(stack, 75, axis=1)
    offset = 0
    for g, n_v in zip(grids, sizes):
        vm = g["valid"]
        rows = slice(offset, offset + n_v)
        offset += n_v
        for name, values in (("strip", face), ("d_in", d_in), ("d_out", d_out),
                             ("slab_lo", lo_t), ("slab_hi", hi_t)):
            g[name] = np.zeros(vm.shape, dtype=np.float32)
            g[name][vm] = values[rows]
        g["bleed_frac"] = float(bleed[rows].mean()) if n_v else 0.0
        g["slab_half_width_med"] = float(np.median(0.5 * (lo_t[rows] + hi_t[rows]))) if n_v else 0.0
    return grids
