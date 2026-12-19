"""WSM v3 adapter (--mode wsm) for HoloLock.

Consumes pure dense predictions from `scrollprize/winding_surface_model_v3`
(or WSM v4 `AtlasWindingModel`): `(band_p, normal_zyx, embedding[32], phase)`
without mixing external `windcon`/`m7` rays on the same graph, and solves:
1. Arbitrary-depth (> 6 windings) cycle-consistent integer winding via
   Helmholtz-Hodge curl decomposition, C++20 `holonomy_lock`, Hodge-damped
   Dinic Y-junction neck decoupling, and patch-contracted L1 integer solve.
2. Coupled multi-sheet isometric `tifxyz` optimization with non-intersection
   barriers and adaptive Voronoi-clamped slab rendering.
3. Cross-slab WSM seam reconciliation using geometry + normals + 32-D embeddings.
"""

from .adapter import (
    WSMInput,
    build_wsm_surfel_graph,
    extract_wsm_surfels,
    load_wsm_npz,
    stitch_wsm_slabs,
    trace_wsm_cube,
)

__all__ = [
    "WSMInput",
    "build_wsm_surfel_graph",
    "extract_wsm_surfels",
    "load_wsm_npz",
    "stitch_wsm_slabs",
    "trace_wsm_cube",
]
