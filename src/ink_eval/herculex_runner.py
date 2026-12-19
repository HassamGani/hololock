"""Real upstream `adambetka2/HerculeX` `unroll-trace` C11+Metal runner and SheetResult adapter.

Runs the compiled upstream binary (`/tmp/herculex_ref/runtime/bin/unroll-trace`,
commit `d1d5c6cf2c4ebc9788efed03323bdba34d4bea52`) directly on a subvolume and parses
its exact `surfels.bin` + emitted `piece-NNNN/{x.tif, y.tif, z.tif, meta.json}` outputs
for apples-to-apples scoring inside `eval.metrics.evaluate_result`.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from eval.metrics import SheetResult
from hololock.stage4_render import render_sheets
from hololock.tifxyz_io import read_tifxyz

HERCULEX_BIN = Path(os.environ.get("HERCULEX_BIN", "/tmp/herculex_ref/runtime/bin/unroll-trace"))
HERCULEX_COMMIT = "d1d5c6cf2c4ebc9788efed03323bdba34d4bea52"


def parse_surfels_bin(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse HerculeX `surfels.bin`: 16-byte header (nodes, pieces) + 64-byte records per surfel."""
    with path.open("rb") as f:
        n_nodes, n_pieces = struct.unpack("=qq", f.read(16))
    raw_size = path.stat().st_size
    rec_size = (raw_size - 16) // max(1, n_nodes) if n_nodes > 0 else 64
    if n_nodes == 0:
        return (
            np.zeros((0, 3), np.float32),
            np.zeros((0, 3), np.float32),
            np.zeros((0,), np.int32),
            np.zeros((0,), np.int32),
        )
    # Per HerculeX unroll/README.md + trace_fixture.py:
    # 60-byte surfel (11 f32: x,y,z,nx,ny,nz,score,cos_w,sin_w,spacing,theta; 4 i32: cell,count,comp,winding)
    # + 4-byte piece_idx (total 64 bytes/record, OR trailing int32 piece array after 60*N bytes!)
    if raw_size == 16 + 64 * n_nodes:
        # Check whether records are interleaved 64B (trace_fixture.py) or 60B + 4B tail
        dt = np.dtype(
            [
                ("geom", "<f4", 11),
                ("cell", "<i4"),
                ("count", "<i4"),
                ("comp", "<i4"),
                ("winding", "<i4"),
                ("piece", "<i4"),
            ]
        )
        recs = np.fromfile(path, dtype=dt, count=n_nodes, offset=16)
        pos = recs["geom"][:, :3].copy()
        nrm = recs["geom"][:, 3:6].copy()
        wind = recs["winding"].copy()
        piece = recs["piece"].copy()
        # Sanity check: piece IDs should lie in [-1, n_pieces)
        if not (piece.min() >= -1 and piece.max() < max(1, n_pieces + 1)):
            dt60 = np.dtype(
                [("geom", "<f4", 11), ("cell", "<i4"), ("count", "<i4"), ("comp", "<i4"), ("winding", "<i4")]
            )
            recs60 = np.fromfile(path, dtype=dt60, count=n_nodes, offset=16)
            piece = np.fromfile(path, dtype="<i4", count=n_nodes, offset=16 + 60 * n_nodes)
            pos = recs60["geom"][:, :3].copy()
            nrm = recs60["geom"][:, 3:6].copy()
            wind = recs60["winding"].copy()
    else:
        raise ValueError(f"Unexpected surfels.bin size {raw_size} for {n_nodes} nodes (rec_size~{rec_size})")
    return pos, nrm, wind, piece


def run_real_herculex(
    scroll: str,
    ct: np.ndarray,
    m7: np.ndarray,
    umb_xy_at_z: np.ndarray,
    lo_xyz: np.ndarray,
    stride: int = 6,
    curl: int = 1,
    min_nodes: int = 16,
    bridge: float = 18.0,
    half_slab_vx: float = 5.0,
    voxel_um: float = 9.362,
) -> SheetResult:
    """Invoke the real upstream HerculeX `unroll-trace` C11+Metal binary."""
    if not HERCULEX_BIN.exists():
        raise FileNotFoundError(f"Upstream HerculeX binary missing at {HERCULEX_BIN}")

    Z, Y, X = m7.shape
    lo = np.asarray(lo_xyz, dtype=np.float64)
    axis = [[float(z), float(umb_xy_at_z[z, 0] - lo[0]), float(umb_xy_at_z[z, 1] - lo[1])] for z in range(0, Z, 16)]
    if axis[-1][0] != float(Z - 1):
        axis.append([float(Z - 1), float(umb_xy_at_z[Z - 1, 0] - lo[0]), float(umb_xy_at_z[Z - 1, 1] - lo[1])])

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Smooth binary m7 into continuous uint8 surface field (matches HerculeX m7 expectations)
        surf = np.clip(gaussian_filter(m7.astype(np.float32), sigma=1.0), 0, 255).astype(np.uint8)
        np.save(td_p / "surface.npy", surf)
        (td_p / "axis.json").write_text(json.dumps(axis))
        out_p = td_p / "out"
        graph_p = td_p / "graph"
        out_p.mkdir()
        graph_p.mkdir()

        cmd = [
            str(HERCULEX_BIN),
            "--surface", str(td_p / "surface.npy"),
            "--axis", str(td_p / "axis.json"),
            "--box", f"0:{Z},0:{Y},0:{X}",
            "--stride", str(stride),
            "--curl", str(curl),
            "--voxel", f"{voxel_um:.3f}",
            "--min-nodes", str(min_nodes),
            "--bridge", f"{bridge:.1f}",
            "--save-graph", str(graph_p),
            "--out", str(out_p),
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"unroll-trace failed ({proc.returncode}): {proc.stderr}\n{proc.stdout}")

        pos, nrm, wind, piece = parse_surfels_bin(graph_p / "surfels.bin")
        # Ensure normal vector is unit-length
        nlen = np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
        nrm = (nrm / nlen).astype(np.float32)

        # Load emitted tifxyz piece directories
        grids: list[dict[str, Any]] = []
        piece_dirs = sorted(d for d in out_p.iterdir() if d.is_dir() and (d / "meta.json").exists())
        for pd in piece_dirs:
            try:
                xyz, val, meta = read_tifxyz(pd)
            except Exception:
                continue
            if int(val.sum()) < 4:
                continue
            # Estimate unit normal on grid via cross product of tangent vectors
            H, W = val.shape
            n_grid = np.zeros((H, W, 3), dtype=np.float32)
            # Finite difference tangents
            du = np.zeros_like(xyz)
            dv = np.zeros_like(xyz)
            du[:, 1:-1] = xyz[:, 2:] - xyz[:, :-2]
            du[:, 0] = xyz[:, 1] - xyz[:, 0]
            du[:, -1] = xyz[:, -1] - xyz[:, -2]
            dv[1:-1, :] = xyz[2:, :] - xyz[:-2, :]
            dv[0, :] = xyz[1, :] - xyz[0, :]
            dv[-1, :] = xyz[-1, :] - xyz[-2, :]
            cr = np.cross(du, dv)
            cl = np.linalg.norm(cr, axis=-1, keepdims=True) + 1e-9
            n_grid = np.where(val[..., None], cr / cl, 0.0).astype(np.float32)
            # Orient outward from umbilicus
            iz = np.clip(np.rint(xyz[..., 2]).astype(np.int32), 0, Z - 1)
            ux = umb_xy_at_z[iz, 0] - lo[0]
            uy = umb_xy_at_z[iz, 1] - lo[1]
            dot = n_grid[..., 0] * (xyz[..., 0] - ux) + n_grid[..., 1] * (xyz[..., 1] - uy)
            n_grid[dot < 0] = -n_grid[dot < 0]

            step_vx = 1.0 / float(meta["scale"][0])
            sid_num = int(pd.name.split("-")[-1]) if pd.name.split("-")[-1].isdigit() else len(grids)
            w_val = int(meta.get("winding", 0))
            if w_val == 0 and (piece == sid_num).any():
                vals_w, cnts_w = np.unique(wind[piece == sid_num], return_counts=True)
                w_val = int(vals_w[np.argmax(cnts_w)])
            grids.append(
                {
                    "xyz": xyz.astype(np.float32),
                    "nrm": n_grid,
                    "valid": val,
                    "step_vx": step_vx,
                    "sheet_id": sid_num,
                    "winding": w_val,
                }
            )

        # Render fixed-depth CT slabs matching upstream HerculeX default sampling
        grids = render_sheets(ct, grids, adaptive_clamp=False, half_slab_vx=half_slab_vx)

    ei = np.zeros((0,), np.int32)
    return SheetResult(
        method="Upstream_HerculeX_C11",
        scroll=scroll,
        pos=pos,
        normal=nrm,
        sheet_id=piece.astype(np.int32),
        winding=wind.astype(np.int32),
        edge_u=ei,
        edge_v=ei,
        edge_k=ei,
        edge_kind=np.zeros((0,), np.uint8),
        grids=grids,
        runtime_s=dt,
        diagnostics={
            "herculex_commit": HERCULEX_COMMIT,
            "num_surfels": int(len(pos)),
            "num_pieces": len(grids),
            "stdout_tail": proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "",
        },
    )
