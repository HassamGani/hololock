"""Command-line interface for HoloLock."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .tifxyz_io import validate_tifxyz


def main() -> None:
    parser = argparse.ArgumentParser(
        description="HoloLock: Holonomy-locked topological winding & coupled multi-sheet tifxyz surface tracer"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("trace", help="Trace a cached .npz subvolume or live Vesuvius S3 OME-Zarr crop")
    p_run.add_argument("--mode", choices=("m7", "wsm"), default="m7", help="Source of surface evidence")
    p_run.add_argument("--wsm-npz", help="Dense WSM v3 band, normal, embedding and phase tensors")
    p_run.add_argument("--export-spiral", action="store_true",
                       help="Write villa spiral-fitting winding_inference crossings under --out-dir")
    p_run.add_argument("--input-npz", type=str, help="Local .npz containing 'ct' and 'm7' uint8 [Z,Y,X] arrays")
    p_run.add_argument("--meta-json", type=str, help="Metadata JSON containing umbilicus_data and lo_xyz")
    p_run.add_argument("--ct-zarr", type=str, help="S3 relative path to CT Zarr array level (e.g. PHerc0125/volumes/.../0)")
    p_run.add_argument("--m7-zarr", type=str, help="S3 relative path to m7 surface prediction Zarr array level")
    p_run.add_argument("--umbilicus", type=str, help="S3 relative path to umbilicus JSON")
    p_run.add_argument("--centre-xyz", type=int, nargs=3, help="Crop centre [x y z] in full-resolution voxels")
    p_run.add_argument("--size-xyz", type=int, nargs=3, default=[384, 384, 192], help="Crop size [sx sy sz]")
    p_run.add_argument("--scroll", type=str, default="scroll", help="Scroll identifier")
    p_run.add_argument("--out-dir", type=str, required=True, help="Output directory for VC3D tifxyz sheets & report.json")
    p_run.add_argument("--cell-stride", type=int, default=6)
    p_run.add_argument("--mesh-step", type=float, default=2.5)
    p_run.add_argument("--min-chart-support", type=int, default=8,
                       help="Minimum summed planarity per chart, capped at N/256 (0 disables)")
    p_run.add_argument("--d-min", type=float, default=4.5, help="Minimum inter-sheet barrier distance in voxels")
    p_run.add_argument("--half-slab", type=float, default=5.0, help="Max slab half-width in voxels before Voronoi clamp")
    p_run.add_argument("--no-mps", action="store_true", help=argparse.SUPPRESS)

    p_val = sub.add_parser("validate-tifxyz", help="Audit VC3D-format tifxyz directory integrity")
    p_val.add_argument("path", type=str, help="Path to a tifxyz directory or parent folder")

    p_ref = sub.add_parser(
        "refine",
        help="Refine any VC3D tifxyz directory with same-sheet MLS smoothing, optional CT recto-snap, and Voronoi anti-bleed stacks",
    )
    p_ref.add_argument("--tifxyz-dir", type=str, required=True, help="Input VC3D tifxyz directory or parent folder")
    p_ref.add_argument("--ct-npz", type=str, help="Local .npz containing 3D 'ct' array [Z,Y,X]")
    p_ref.add_argument("--meta-json", type=str, help="Optional metadata JSON providing lo_xyz for --ct-npz")
    p_ref.add_argument("--ct-zarr", type=str, help="S3 relative path to CT Zarr array level")
    p_ref.add_argument("--lo-xyz", type=float, nargs=3, help="Crop origin [x y z] in full-resolution voxels")
    p_ref.add_argument("--size-xyz", type=int, nargs=3, help="Crop size [sx sy sz] for --ct-zarr")
    p_ref.add_argument("--out-dir", type=str, required=True, help="Output directory for refined tifxyz/, stacks/, previews/, and refine_report.json")
    p_ref.add_argument("--recto-snap", action=argparse.BooleanOptionalAction, default=True, help="Enable CT recto-face snapping")
    p_ref.add_argument("--half-layers", type=int, default=8, help="Half-depth in voxels; extracts 2*half_layers+1 layers")
    p_ref.add_argument("--mls-k", type=int, default=12, help="Number of nearest same-sheet neighbors for MLS projection")
    p_ref.add_argument("--mls-sigma", type=float, default=4.5, help="Gaussian kernel width (voxels) for MLS weighting")

    args = parser.parse_args()

    if args.cmd == "validate-tifxyz":
        target = Path(args.path)
        dirs = sorted({f.parent for key in ("meta.json", "z.tif") for f in target.rglob(key)})
        reports = {}
        ok_cnt = 0
        for d in dirs:
            r = validate_tifxyz(d)
            reports[str(d.relative_to(target)) if d != target else target.name] = r
            ok_cnt += int(r["ok"])
        print(json.dumps({"valid_count": ok_cnt, "total": len(dirs), "sheets": reports}, indent=2))
        if not dirs or ok_cnt != len(dirs):
            raise SystemExit(1)
        return

    if args.cmd == "refine":
        from .refine import refine_tifxyz_directory

        if bool(args.ct_npz) == bool(args.ct_zarr):
            parser.error("Provide exactly one of --ct-npz or --ct-zarr")
        if args.ct_npz:
            with np.load(args.ct_npz) as data:
                ct = data["ct"]
            if args.lo_xyz is not None:
                lo_xyz = np.array(args.lo_xyz, dtype=np.float32)
            elif args.meta_json:
                meta = json.loads(Path(args.meta_json).read_text())
                lo_xyz = np.array(meta["lo_xyz"], dtype=np.float32)
            else:
                # Auto-detect sibling *_meta.json if present (e.g. X.npz -> X_meta.json)
                p_npz = Path(args.ct_npz)
                sib_meta = p_npz.with_name(f"{p_npz.stem}_meta.json")
                if sib_meta.exists():
                    meta = json.loads(sib_meta.read_text())
                    lo_xyz = np.array(meta["lo_xyz"], dtype=np.float32)
                else:
                    lo_xyz = np.zeros(3, dtype=np.float32)
        else:
            if args.lo_xyz is None or args.size_xyz is None:
                parser.error("--ct-zarr requires both --lo-xyz and --size-xyz")
            try:
                import numcodecs
                from .fetch_data import fetch_zarr_crop
            except ImportError:
                parser.error("Install hololock[s3] for S3 refinement")
            numcodecs.blosc.set_nthreads(1)
            lo_xyz = np.array(args.lo_xyz, dtype=np.float32)
            sx, sy, sz = args.size_xyz
            if min(sx, sy, sz) <= 0 or (lo_xyz < 0).any():
                parser.error("Expected positive dimensions and a non-negative crop origin")
            lo_zyx = (int(lo_xyz[2]), int(lo_xyz[1]), int(lo_xyz[0]))
            hi_zyx = (lo_zyx[0] + sz, lo_zyx[1] + sy, lo_zyx[2] + sx)
            ct = fetch_zarr_crop(args.ct_zarr, lo_zyx, hi_zyx)
        report = refine_tifxyz_directory(
            tifxyz_dir=args.tifxyz_dir,
            ct=ct,
            lo_xyz=lo_xyz,
            out_dir=args.out_dir,
            recto_snap=bool(args.recto_snap),
            half_layers=int(args.half_layers),
            mls_k=int(args.mls_k),
            mls_sigma=float(args.mls_sigma),
        )
        print(json.dumps(report, indent=2))
        return

    out = Path(args.out_dir)
    if args.export_spiral and (out / "winding_inference").exists():
        parser.error("Winding export already exists. Choose a fresh --out-dir")
    if not np.isfinite([args.mesh_step, args.d_min, args.half_slab]).all():
        parser.error("Geometry must be finite")
    if args.min_chart_support < 0 or args.cell_stride < 1 or args.mesh_step <= 0 or args.d_min < 0 or args.half_slab <= 0:
        parser.error("Invalid chart support, stride, spacing, barrier distance or slab width")
    wsm = None
    if args.mode == "wsm":
        if not args.wsm_npz or args.input_npz or args.ct_zarr or args.m7_zarr or args.umbilicus or args.centre_xyz:
            parser.error("--mode wsm requires --wsm-npz and excludes m7 and S3 inputs")
    elif args.wsm_npz:
        parser.error("--wsm-npz requires --mode wsm")
    if args.input_npz or args.wsm_npz:
        if not args.meta_json:
            parser.error("Local crops require --meta-json")
        if args.wsm_npz:
            from .wsm import load_wsm_npz
            try:
                wsm = load_wsm_npz(args.wsm_npz)
            except (ValueError, OSError) as exc:
                parser.error(str(exc))
            ct = m7 = None
        else:
            with np.load(args.input_npz) as data:
                ct, m7 = data["ct"], data["m7"]
        meta = json.loads(Path(args.meta_json).read_text())
        umb = np.array(meta["umbilicus_data"]["local_xy_at_z"], dtype=np.float64)
        lo = np.array(meta["lo_xyz"], dtype=np.float32)
        scroll = meta.get("scroll", args.scroll)
    else:
        if not (args.ct_zarr and args.m7_zarr and args.umbilicus and args.centre_xyz):
            parser.error("Provide either --input-npz + --meta-json OR --ct-zarr + --m7-zarr + --umbilicus + --centre-xyz")
        try:
            import numcodecs
            from .fetch_data import fetch_umbilicus, fetch_zarr_crop
        except ImportError:
            parser.error("Install hololock[s3] for S3 tracing")
        numcodecs.blosc.set_nthreads(1)
        cx, cy, cz = args.centre_xyz
        sx, sy, sz = args.size_xyz
        lo = np.array([cx - sx // 2, cy - sy // 2, cz - sz // 2], dtype=np.float32)
        if min(sx, sy, sz) <= 0 or (lo < 0).any():
            parser.error("Expected positive dimensions and a crop inside the scan")
        hi = lo + np.array([sx, sy, sz], dtype=np.float32)
        lo_zyx = (int(lo[2]), int(lo[1]), int(lo[0]))
        hi_zyx = (int(hi[2]), int(hi[1]), int(hi[0]))
        ct = fetch_zarr_crop(args.ct_zarr, lo_zyx, hi_zyx)
        if ct.shape != (sz, sy, sx):
            parser.error("Requested crop extends beyond the CT volume")
        m7 = fetch_zarr_crop(args.m7_zarr, lo_zyx, hi_zyx)
        umb_d = fetch_umbilicus(args.umbilicus, int(lo[2]), int(hi[2]))
        umb = np.array(umb_d["local_xy_at_z"], dtype=np.float64)
        scroll = args.scroll

    if not scroll or Path(scroll).name != scroll:
        parser.error("Expected a scroll name without path components")
    vol = ct if wsm is None else wsm["prob"]
    if (vol.ndim != 3 or not vol.size or (wsm is None and ct.shape != m7.shape)
            or umb.shape != (len(vol), 2) or lo.shape != (3,)
            or not np.isfinite(umb).all() or not np.isfinite(lo).all()):
        parser.error("Expected matching 3D volumes, one umbilicus point per slice and a 3D origin")
    from .pipeline import run_hololock

    out.mkdir(parents=True, exist_ok=True)
    res = run_hololock(
        scroll=scroll,
        ct=ct,
        m7=m7,
        wsm=wsm,
        prob_thresh=.5 if wsm is not None else .24,
        umb_xy_at_z=umb,
        lo_xyz=lo,
        cell_stride=args.cell_stride,
        mesh_step_vx=args.mesh_step,
        min_chart_support=args.min_chart_support,
        d_min_vx=args.d_min,
        half_slab_vx=args.half_slab,
        export_tifxyz_dir=out / "tifxyz",
        use_mps=not args.no_mps,
    )
    report = {
        "scroll": scroll,
        "method": res.method,
        "runtime_s": round(res.runtime_s, 3),
        "num_sheets": len(res.grids),
        "diagnostics": res.diagnostics,
    }
    if args.export_spiral:
        from .spiral import export_spiral
        try:
            report["spiral_rays"] = export_spiral(res, lo, out / "winding_inference")
        except (ValueError, FileExistsError) as exc:
            parser.error(str(exc))
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
