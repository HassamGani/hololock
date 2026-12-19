"""CLI entrypoint for WSM v3 adapter: `python -m wsm_adapter --mode wsm ...`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .adapter import load_wsm_npz, trace_wsm_cube


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run HoloLock C++20 holonomy lock + coupled tifxyz flattener in pure WSM v3 mode"
    )
    parser.add_argument("--mode", choices=["wsm"], default="wsm", help="Pure WSM v3 input mode (never mixes windcon/m7)")
    parser.add_argument("--wsm-npz", type=str, required=True, help="Path to .npz with band_p, normal_zyx, embedding, phase")
    parser.add_argument("--ct-npz", type=str, default=None, help="Optional CT .npz for Voronoi-clamped strip rendering")
    parser.add_argument("--meta-json", type=str, default=None, help="Optional metadata JSON with umbilicus_data and lo_xyz")
    parser.add_argument("--scroll", type=str, default="scroll")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--cell-stride", type=int, default=6)
    parser.add_argument("--mesh-step", type=float, default=3.0)
    parser.add_argument("--band-thresh", type=float, default=0.50)
    parser.add_argument("--d-min", type=float, default=4.5)
    parser.add_argument("--half-slab", type=float, default=5.0)
    parser.add_argument("--no-mps", action="store_true")
    args = parser.parse_args()

    wsm = load_wsm_npz(args.wsm_npz, ct_path=args.ct_npz)
    umb = None
    lo = None
    if args.meta_json:
        meta = json.loads(Path(args.meta_json).read_text())
        if "umbilicus_data" in meta and "local_xy_at_z" in meta["umbilicus_data"]:
            umb = np.asarray(meta["umbilicus_data"]["local_xy_at_z"], dtype=np.float64)
        if "lo_xyz" in meta:
            lo = np.asarray(meta["lo_xyz"], dtype=np.float32)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = trace_wsm_cube(
        scroll=args.scroll,
        wsm=wsm,
        umb_xy_at_z=umb,
        lo_xyz=lo,
        cell_stride=args.cell_stride,
        mesh_step_vx=args.mesh_step,
        band_thresh=args.band_thresh,
        d_min_vx=args.d_min,
        half_slab_vx=args.half_slab,
        export_tifxyz_dir=out / "tifxyz",
        use_mps=not args.no_mps,
    )
    report = {
        "scroll": args.scroll,
        "method": res.method,
        "runtime_s": round(res.runtime_s, 3),
        "num_sheets": len(res.grids),
        "diagnostics": res.diagnostics,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
