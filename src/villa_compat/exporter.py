"""Drop-in ScrollPrize/villa compatibility exporter & verifier.

Provides:
1. Direct validation against `ScrollPrize/villa` `lasagna/tifxyz_io.py` specification.
2. `spiral-fitting` export: converts HoloLock's solved winding sheets into
   - `surface_tracks.json` (ordered 3D polylines along constant-winding arcs, matching
     `extract_surface_tracks` input/output semantics),
   - `relative_winding_pairs.json` (verified inter-sheet radial pairs `(p_inner, p_outer, dw=+1)`
     ready for `winding_supervision.py` / `fit_spiral`),
   - `wrap_check_report.json` (`neighbour_wrap_check`-style duplicate-wrap audit across all sheets!).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from eval.metrics import SheetResult, compute_same_wrap_violations
from hololock.tifxyz_io import read_tifxyz, validate_tifxyz


def verify_with_villa_rules(tifxyz_dir: str | Path) -> dict[str, Any]:
    """Verify a tifxyz directory against VC3D + ScrollPrize/villa `lasagna/tifxyz_io.py` rules."""
    p = Path(tifxyz_dir)
    required = ["x.tif", "y.tif", "z.tif", "meta.json"]
    missing_files = [f for f in required if not (p / f).exists()]
    if missing_files:
        return {"ok": False, "path": str(p), "missing": missing_files}

    base = validate_tifxyz(p)
    meta = json.loads((p / "meta.json").read_text())
    sx, sy = float(meta["scale"][0]), float(meta["scale"][1])
    # villa convention: scale is reciprocal of spacing (0 < scale <= 1.0 typically for voxel spacing >= 1)
    scale_ok = (0.0 < sx <= 2.0) and (0.0 < sy <= 2.0)

    # Also test exact villa `lasagna/tifxyz_io.py` loader if present in /tmp/villa_tifxyz_io.py
    villa_loaded = None
    villa_path = Path("/tmp/villa_tifxyz_io.py")
    if villa_path.exists():
        import importlib.util

        spec = importlib.util.spec_from_file_location("villa_tifxyz_io", str(villa_path))
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(mod)
                if hasattr(mod, "load_tifxyz"):
                    out = mod.load_tifxyz(str(p))
                    villa_loaded = out is not None
                elif hasattr(mod, "read_tifxyz"):
                    out = mod.read_tifxyz(str(p))
                    villa_loaded = out is not None
            except Exception as exc:
                villa_loaded = f"error: {exc}"

    return {
        **base,
        "path": str(p),
        "scale_reciprocal_ok": scale_ok,
        "meta_format": meta.get("format"),
        "villa_loader_ok": villa_loaded,
        "ok": bool(base["ok"] and scale_ok and meta.get("format") == "tifxyz"),
    }


def export_spiral_fitting_bundle(
    res: SheetResult,
    lo_xyz: np.ndarray,
    out_dir: str | Path,
    max_tracks_per_sheet: int = 4,
    max_rel_pairs: int = 5000,
    track_stride: int = 2,
) -> dict[str, Any]:
    """Export spiral-fitting-ready surface tracks, relative winding pairs, and wrap-check report."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lo = np.asarray(lo_xyz, dtype=np.float64)

    tracks: list[dict[str, Any]] = []
    sheet_clouds: list[tuple[int, int, np.ndarray, np.ndarray]] = []  # (sid, winding, pts_global, nrm)

    for g in res.grids:
        xyz = g["xyz"]
        val = g["valid"]
        nrm = g["nrm"]
        sid = int(g["sheet_id"])
        w = int(g["winding"])
        H, W = val.shape
        if int(val.sum()) < 24:
            continue

        pts_local = xyz[val].astype(np.float64)
        nrm_v = nrm[val].astype(np.float64)
        sheet_clouds.append((sid, w, pts_local + lo[None, :], nrm_v))

        # Sample evenly spaced rows along constant-winding arc (u direction) as spiral-fitting tracks
        row_counts = val.sum(axis=1)
        good_rows = np.nonzero(row_counts >= 8)[0]
        if len(good_rows) == 0:
            continue
        pick_idx = np.linspace(0, len(good_rows) - 1, min(max_tracks_per_sheet, len(good_rows)), dtype=int)
        for ri in good_rows[pick_idx].tolist():
            cols = np.nonzero(val[ri])[0][::track_stride]
            if len(cols) < 5:
                continue
            pts_t = xyz[ri, cols].astype(np.float64) + lo[None, :]
            tracks.append(
                {
                    "sheet_id": sid,
                    "winding": w,
                    "row": int(ri),
                    "points_xyz": np.round(pts_t, 2).tolist(),
                    "length_vx": float(np.sum(np.linalg.norm(np.diff(pts_t, axis=0), axis=1))),
                }
            )

    # Extract verified relative-winding pairs (dw = +1 along outward normal between adjacent sheets)
    rel_pairs: list[dict[str, Any]] = []
    by_w: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = {}
    for sid, w, pts, nv in sheet_clouds:
        by_w.setdefault(w, []).append((sid, pts, nv))

    for w in sorted(by_w.keys()):
        if (w + 1) not in by_w:
            continue
        in_pts = np.concatenate([p for _, p, _ in by_w[w]], axis=0)
        in_nrm = np.concatenate([n for _, _, n in by_w[w]], axis=0)
        out_pts = np.concatenate([p for _, p, _ in by_w[w + 1]], axis=0)
        out_nrm = np.concatenate([n for _, _, n in by_w[w + 1]], axis=0)
        tree_out = cKDTree(out_pts)
        step = max(1, len(in_pts) // 300)
        d, nn = tree_out.query(in_pts[::step], k=1, distance_upper_bound=28.0)
        for i_sub, (di, ji) in enumerate(zip(d.tolist(), nn.tolist())):
            if not np.isfinite(di) or di < 4.0:
                continue
            ii = i_sub * step
            diff = out_pts[ji] - in_pts[ii]
            proj = float(np.dot(diff, in_nrm[ii]))
            perp = float(np.sqrt(max(0.0, di * di - proj * proj)))
            ncos = float(np.dot(in_nrm[ii], out_nrm[ji]))
            if proj >= 4.0 and perp <= 4.0 and ncos >= 0.80:
                rel_pairs.append(
                    {
                        "inner_xyz": [round(float(v), 2) for v in in_pts[ii]],
                        "outer_xyz": [round(float(v), 2) for v in out_pts[ji]],
                        "delta_winding": 1,
                        "inner_winding": int(w),
                        "outer_winding": int(w + 1),
                        "normal_dist_vx": round(proj, 2),
                        "normal_cos": round(ncos, 3),
                    }
                )
                if len(rel_pairs) >= max_rel_pairs:
                    break
        if len(rel_pairs) >= max_rel_pairs:
            break

    # neighbour_wrap_check-style duplicate-wrap report across the exported sheets
    dup_rate = compute_same_wrap_violations(res.pos, res.normal, res.sheet_id)
    per_sheet_audit = []
    for sid, w, pts, nv in sheet_clouds[:40]:
        local_sid = np.full(len(pts), sid, dtype=np.int32)
        sr = compute_same_wrap_violations(pts.astype(np.float32), nv.astype(np.float32), local_sid, sample_cap=600)
        per_sheet_audit.append({"sheet_id": sid, "winding": w, "nodes": int(len(pts)), "self_wrap_violation": round(sr, 5)})

    wrap_report = {
        "scroll": res.scroll,
        "method": res.method,
        "num_sheets": len(sheet_clouds),
        "global_surfel_dup_wrap_rate": round(dup_rate, 5),
        "clean_sheets_lt_5pct": sum(1 for s in per_sheet_audit if s["self_wrap_violation"] < 0.05),
        "audited_sheets": len(per_sheet_audit),
        "per_sheet": per_sheet_audit,
    }

    (out / "surface_tracks.json").write_text(json.dumps({"scroll": res.scroll, "tracks": tracks}, indent=2))
    (out / "relative_winding_pairs.json").write_text(
        json.dumps({"scroll": res.scroll, "count": len(rel_pairs), "pairs": rel_pairs}, indent=2)
    )
    (out / "wrap_check_report.json").write_text(json.dumps(wrap_report, indent=2))

    return {
        "num_tracks": len(tracks),
        "num_rel_pairs": len(rel_pairs),
        "wrap_check": wrap_report,
    }
