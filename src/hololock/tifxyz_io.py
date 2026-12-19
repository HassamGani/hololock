"""VC3D-compatible TIFXYZ reader, writer, and integrity validator.

Matches the specification in ScrollPrize/villa `lasagna/tifxyz_format.md`:
- Directory containing `x.tif`, `y.tif`, `z.tif` (single-channel float32) and `meta.json`
- Invalid points stored as (-1.0, -1.0, -1.0); valid points must satisfy Z > 0
- `meta.json` stores `format: "tifxyz"` and `scale: [sx, sy]` = 1 / vertex_spacing_vx
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import tifffile


def write_tifxyz(
    out_dir: str | Path,
    xyz: np.ndarray,
    valid: np.ndarray,
    step_vx: float,
    extra_channels: dict[str, np.ndarray] | None = None,
    name: str = "sheet",
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write a VC3D-compatible tifxyz directory.

    Parameters
    ----------
    xyz : (H, W, 3) float array in global scan coordinates (x, y, z)
    valid : (H, W) bool array
    step_vx : nominal spacing in voxels between neighboring grid vertices
    """
    out = Path(out_dir)
    xyz = np.asarray(xyz, dtype=np.float32)
    if xyz.ndim != 3 or xyz.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) xyz grid, got {xyz.shape}")

    if np.shape(valid) != xyz.shape[:2] or not np.isfinite(step_vx) or step_vx <= 0:
        raise ValueError("Expected a matching mask and positive finite vertex spacing")
    valid = np.asarray(valid, dtype=bool) & np.all(np.isfinite(xyz), axis=-1) & (xyz[..., 2] > 0.0)
    for key, channel in (extra_channels or {}).items():
        if key in ("x", "y", "z") or Path(key).name != key or np.shape(channel) != valid.shape:
            raise ValueError(f"Invalid extra channel {key!r}")
    out.mkdir(parents=True, exist_ok=True)
    x = np.where(valid, xyz[..., 0], np.float32(-1.0)).astype(np.float32)
    y = np.where(valid, xyz[..., 1], np.float32(-1.0)).astype(np.float32)
    z = np.where(valid, xyz[..., 2], np.float32(-1.0)).astype(np.float32)

    tifffile.imwrite(out / "x.tif", x, photometric="minisblack", compression="zlib")
    tifffile.imwrite(out / "y.tif", y, photometric="minisblack", compression="zlib")
    tifffile.imwrite(out / "z.tif", z, photometric="minisblack", compression="zlib")

    if extra_channels:
        for ch_name, arr in extra_channels.items():
            tifffile.imwrite(
                out / f"{ch_name}.tif",
                np.asarray(arr),
                photometric="minisblack",
                compression="zlib",
            )

    if valid.any():
        pts = xyz[valid]
        bbox = [
            [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 2].min())],
            [float(pts[:, 0].max()), float(pts[:, 1].max()), float(pts[:, 2].max())],
        ]
    else:
        bbox = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]

    sx = 1.0 / float(step_vx)
    meta: dict[str, Any] = {
        "format": "tifxyz",
        "uuid": f"{name}-{uuid.uuid4().hex[:12]}",
        "type": "seg",
        "scale": [sx, sx],
        "bbox": bbox,
        "shape_hw": [int(xyz.shape[0]), int(xyz.shape[1])],
        "valid_nodes": int(valid.sum()),
    }
    if metadata:
        meta = {**metadata, **meta}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return out


def read_tifxyz(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Read a VC3D-compatible tifxyz directory and validate core rules."""
    p = Path(path)
    meta = json.loads((p / "meta.json").read_text())
    if meta.get("format") != "tifxyz":
        raise ValueError(f"Invalid format in {p}/meta.json: {meta.get('format')}")
    scale = meta.get("scale")
    if not isinstance(scale, list) or len(scale) != 2 or not all(
        isinstance(v, (int, float)) and np.isfinite(v) and v > 0 for v in scale
    ):
        raise ValueError(f"Invalid scale in {p}/meta.json: {scale}")

    x, y, z = (tifffile.imread(p / f"{key}.tif") for key in "xyz")
    if any(a.dtype != np.float32 or not np.isfinite(a).all() for a in (x, y, z)):
        raise ValueError(f"Expected finite float32 coordinates in {p}")
    if not (x.shape == y.shape == z.shape and x.ndim == 2):
        raise ValueError(f"Mismatched TIFF shapes in {p}: {x.shape}, {y.shape}, {z.shape}")

    xyz = np.stack([x, y, z], axis=-1)
    # VC3D load-time rule: points with Z <= 0 are invalid
    valid = z > 0.0
    mask_path = p / "mask.tif"
    if mask_path.exists():
        mask = tifffile.imread(mask_path)
        if mask.ndim == 3:
            mask = mask[..., 0]
        if mask.shape == x.shape:
            valid &= mask >= 255
    xyz = np.where(valid[..., None], xyz, np.float32(-1.0))
    return xyz, valid, meta


def validate_tifxyz(path: str | Path) -> dict[str, Any]:
    """Strict integrity and isometric quality audit for one tifxyz directory."""
    try:
        xyz, valid, meta = read_tifxyz(path)
        if "shape_hw" in meta and meta["shape_hw"] != list(valid.shape):
            raise ValueError("Shape does not match metadata")
        if "valid_nodes" in meta and meta["valid_nodes"] != int(valid.sum()):
            raise ValueError("Node count does not match metadata")
        if "winding" in meta:
            w = tifffile.imread(Path(path) / "winding.tif")
            if w.shape != valid.shape or not np.all(w[valid] == meta["winding"]):
                raise ValueError("Invalid winding channel")
    except (ValueError, OSError, TypeError, KeyError, AttributeError) as exc:
        return {"ok": False, "reason": str(exc)}
    sx, sy = float(meta["scale"][0]), float(meta["scale"][1])
    step_u = 1.0 / sx
    step_v = 1.0 / sy

    if int(valid.sum()) == 0:
        return {"ok": False, "reason": "no valid nodes", "valid_nodes": 0}

    pts = xyz[valid]
    has_nan_inf = bool(not np.all(np.isfinite(pts)))
    min_z = float(pts[:, 2].min())

    # Horizontal & vertical edge lengths
    vu = valid[:, :-1] & valid[:, 1:]
    vv = valid[:-1, :] & valid[1:, :]
    du = np.linalg.norm(xyz[:, 1:][vu] - xyz[:, :-1][vu], axis=-1) if vu.any() else np.array([])
    dv = np.linalg.norm(xyz[1:, :][vv] - xyz[:-1, :][vv], axis=-1) if vv.any() else np.array([])

    all_edges = np.concatenate([du / step_u, dv / step_v]) if (du.size or dv.size) else np.array([])
    rel_err = np.abs(all_edges - 1.0) if all_edges.size else np.array([])

    # Quad area & angle distortion
    vq = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    if vq.any():
        p00 = xyz[:-1, :-1][vq]
        p10 = xyz[:-1, 1:][vq]
        p01 = xyz[1:, :-1][vq]
        e1 = p10 - p00
        e2 = p01 - p00
        l1 = np.linalg.norm(e1, axis=-1) + 1e-9
        l2 = np.linalg.norm(e2, axis=-1) + 1e-9
        area = np.linalg.norm(np.cross(e1, e2), axis=-1)
        nom_area = step_u * step_v
        area_log_err = np.abs(np.log((area + 1e-9) / nom_area))
        cos_ang = np.clip(np.sum(e1 * e2, axis=-1) / (l1 * l2), -1.0, 1.0)
        ang_err_deg = np.abs(np.degrees(np.arccos(cos_ang)) - 90.0)
        total_area_vx2 = float(area.sum())
    else:
        area_log_err = np.array([])
        ang_err_deg = np.array([])
        total_area_vx2 = 0.0

    return {
        "ok": bool((not has_nan_inf) and (min_z > 0.0)),
        "valid_nodes": int(valid.sum()),
        "valid_quads": int(vq.sum()),
        "area_vx2": total_area_vx2,
        "min_z": min_z,
        "has_nan_inf": has_nan_inf,
        "edge_stretch_med": float(np.median(rel_err)) if rel_err.size else float("nan"),
        "edge_stretch_p90": float(np.percentile(rel_err, 90)) if rel_err.size else float("nan"),
        "edge_within_10pct": float((rel_err <= 0.10).mean()) if rel_err.size else 0.0,
        "area_log_err_med": float(np.median(area_log_err)) if area_log_err.size else float("nan"),
        "angle_err_deg_med": float(np.median(ang_err_deg)) if ang_err_deg.size else float("nan"),
    }
