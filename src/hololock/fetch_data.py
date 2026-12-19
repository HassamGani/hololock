"""Stream compact Vesuvius OME-Zarr subvolumes, umbilici, and ATLAS-15k GT patches.

Downloads ONLY the intersecting Zarr chunks via HTTPS and ONLY the matching rows
from Qualzz20/ATLAS-15k parquet shards via HTTP byte-range requests (no full scan
or 8.6 GB dataset downloads).
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import math
import os
from pathlib import Path
from typing import Any

import numcodecs
import numpy as np
import requests

S3_BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
HF_BASE = "https://huggingface.co/datasets/Qualzz20/ATLAS-15k/resolve/main/data"

BENCHMARKS: list[dict[str, Any]] = [
    {
        "name": "PHerc0125",
        "scroll": "PHerc0125",
        "voxel_um": 9.362,
        "energy_keV": 113,
        "regime": "tight inner curvature (r≈586 vx)",
        "centre_xyz": [4306, 3756, 7001],
        "size_xyz": [384, 384, 192],
        "ct_zarr": "PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr/0",
        "m7_zarr": "PHerc0125/representations/predictions/surfaces/20250821151825-surface-20260413222639-surface-m7-L0-th0.2.zarr/0",
        "umbilicus": "PHerc0125/representations/umbilicus/20250821151825-umbilicus-20260808111524.json",
    },
    {
        "name": "PHerc0800",
        "scroll": "PHerc0800",
        "voxel_um": 8.640,
        "energy_keV": 116,
        "regime": "mid wraps, finer 8.64 µm scan (r≈997 vx)",
        "centre_xyz": [3843, 6310, 14028],
        "size_xyz": [384, 384, 192],
        "ct_zarr": "PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr/0",
        "m7_zarr": "PHerc0800/representations/predictions/surfaces/20250521135224-surface-20260413222639-surface-m7-L0-th0.2.zarr/0",
        "umbilicus": "PHerc0800/representations/umbilicus/20250521135224-umbilicus-20260924033751.json",
    },
    {
        "name": "PHerc1203",
        "scroll": "PHerc1203",
        "voxel_um": 9.362,
        "energy_keV": 113,
        "regime": "ultra-tight inner core (r≈455 vx)",
        "centre_xyz": [3281, 3597, 9880],
        "size_xyz": [384, 384, 192],
        "ct_zarr": "PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/0",
        "m7_zarr": "PHerc1203/representations/predictions/surfaces/20250820131727-surface-20260413222639-surface-m7-L0-th0.2.zarr/0",
        "umbilicus": "PHerc1203/representations/umbilicus/20250820131727-umbilicus-20260924035533.json",
    },
    {
        "name": "PHerc0358",
        "scroll": "PHerc0358",
        "voxel_um": 9.362,
        "energy_keV": 113,
        "regime": "outer compressed/fragmented wraps (r≈2368 vx)",
        "centre_xyz": [1859, 2482, 4106],
        "size_xyz": [384, 384, 192],
        "ct_zarr": "PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr/0",
        "m7_zarr": "PHerc0358/representations/predictions/surfaces/20250821151737-surface-20260413222639-surface-m7-L0-th0.2.zarr/0",
        "umbilicus": "PHerc0358/representations/umbilicus/20250821151737-umbilicus-20260922235631.json",
    },
]


def _fetch_zarr_chunk(
    session: requests.Session,
    base_url: str,
    coord: tuple[int, int, int],
    chunks: tuple[int, int, int],
    dtype: np.dtype,
    compressor_cfg: dict | None,
    fill_value: int,
    sep: str,
) -> tuple[tuple[int, int, int], np.ndarray]:
    key = sep.join(str(c) for c in coord)
    url = f"{base_url}/{key}"
    r = session.get(url, timeout=60)
    if r.status_code == 404:
        return coord, np.full(chunks, fill_value, dtype=dtype)
    r.raise_for_status()
    raw = r.content
    if compressor_cfg is not None:
        codec = numcodecs.get_codec(compressor_cfg)
        raw = codec.decode(raw)
    arr = np.frombuffer(raw, dtype=dtype).reshape(chunks)
    return coord, arr


def fetch_zarr_crop(
    zarr_rel_path: str,
    lo_zyx: tuple[int, int, int],
    hi_zyx: tuple[int, int, int],
    max_workers: int = 4,
) -> np.ndarray:
    """Fetch a [z0:z1, y0:y1, x0:x1] subvolume from a public Zarr v2 HTTP store."""
    base_url = f"{S3_BASE}/{zarr_rel_path.rstrip('/')}"
    meta = requests.get(f"{base_url}/.zarray", timeout=30).json()
    shape = tuple(int(v) for v in meta["shape"])
    chunks = tuple(int(v) for v in meta["chunks"])
    dtype = np.dtype(meta["dtype"])
    comp = meta.get("compressor")
    fill_val = int(meta.get("fill_value") or 0)
    sep = meta.get("dimension_separator", ".")

    z0, y0, x0 = (max(0, int(v)) for v in lo_zyx)
    z1, y1, x1 = (min(shape[i], int(hi_zyx[i])) for i in range(3))
    out = np.full((z1 - z0, y1 - y0, x1 - x0), fill_val, dtype=dtype)

    coords = [
        (cz, cy, cx)
        for cz in range(z0 // chunks[0], (z1 - 1) // chunks[0] + 1)
        for cy in range(y0 // chunks[1], (y1 - 1) // chunks[1] + 1)
        for cx in range(x0 // chunks[2], (x1 - 1) // chunks[2] + 1)
    ]
    print(f"  Fetching {len(coords)} chunks from {zarr_rel_path.split('/')[-2]}...")

    session = requests.Session()
    with cf.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [
            pool.submit(
                _fetch_zarr_chunk,
                session,
                base_url,
                c,
                chunks,
                dtype,
                comp,
                fill_val,
                sep,
            )
            for c in coords
        ]
        for fut in cf.as_completed(futs):
            (cz, cy, cx), blk = fut.result()
            bz0, by0, bx0 = cz * chunks[0], cy * chunks[1], cx * chunks[2]
            bz1, by1, bx1 = bz0 + chunks[0], by0 + chunks[1], bx0 + chunks[2]
            oz0, oy0, ox0 = max(z0, bz0), max(y0, by0), max(x0, bx0)
            oz1, oy1, ox1 = min(z1, bz1), min(y1, by1), min(x1, bx1)
            out[oz0 - z0 : oz1 - z0, oy0 - y0 : oy1 - y0, ox0 - x0 : ox1 - x0] = blk[
                oz0 - bz0 : oz1 - bz0, oy0 - by0 : oy1 - by0, ox0 - bx0 : ox1 - bx0
            ]
    return out


def fetch_umbilicus(umb_rel_path: str, z0: int, z1: int) -> dict[str, Any]:
    url = f"{S3_BASE}/{umb_rel_path}"
    data = requests.get(url, timeout=30).json()
    pts = data.get("control_points", data.get("points", []))
    arr = np.array([[float(p["x"]), float(p["y"]), float(p["z"])] for p in pts], dtype=np.float64)
    order = np.argsort(arr[:, 2])
    arr = arr[order]
    zs = np.arange(z0, z1, dtype=np.float64)
    ux = np.interp(zs, arr[:, 2], arr[:, 0])
    uy = np.interp(zs, arr[:, 2], arr[:, 1])
    return {
        "source": umb_rel_path,
        "control_points": arr.tolist(),
        "local_xy_at_z": np.stack([ux, uy], axis=1).tolist(),
    }


def fetch_atlas_gt_for_benchmarks(
    index_path: Path,
    cache_dir: Path,
    boxes: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    """Stream matching rows from ATLAS-15k parquet shards via HTTP range requests."""
    import fsspec
    import pyarrow.parquet as pq

    rows = json.loads(index_path.read_text())
    wanted_by_shard: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        sc = r["scroll"]
        if sc not in boxes or not r["allowed"]:
            continue
        lo, hi = boxes[sc]
        bmin = np.asarray(r["box_min_xyz"], dtype=np.int64)
        bmax = np.asarray(r["box_max_xyz"], dtype=np.int64)
        if np.all(bmax >= lo) and np.all(bmin < hi):
            wanted_by_shard.setdefault(int(r["shard"]), []).append(r)

    collected: dict[str, list[dict[str, Any]]] = {sc: [] for sc in boxes}
    fs = fsspec.filesystem("http")
    for shard, items in sorted(wanted_by_shard.items()):
        row_indices = [int(it["row"]) for it in items]
        url = f"{HF_BASE}/train-{shard:05d}-of-00018.parquet"
        r = requests.head(url, allow_redirects=True, timeout=20)
        cdn = r.url
        print(f"  Streaming {len(row_indices)} GT patches from ATLAS-15k shard {shard:02d}...")
        with fs.open(cdn, "rb", block_size=2 * 1024 * 1024) as f:
            pf = pq.ParquetFile(f)
            tbl = pf.read(columns=["id", "scroll", "area_cm2", "x", "y", "z"])
        sub = tbl.take(row_indices)
        for k in range(sub.num_rows):
            pid = sub["id"][k].as_py()
            sc = sub["scroll"][k].as_py()
            area = float(sub["area_cm2"][k].as_py())
            gx = np.asarray(sub["x"][k].as_py(), dtype=np.float32)
            gy = np.asarray(sub["y"][k].as_py(), dtype=np.float32)
            gz = np.asarray(sub["z"][k].as_py(), dtype=np.float32)
            lo, hi = boxes[sc]
            valid = (gx >= 0) & (gy >= 0) & (gz >= 0)
            lx = gx - float(lo[0])
            ly = gy - float(lo[1])
            lz = gz - float(lo[2])
            inside = (
                valid
                & (lx >= 0)
                & (lx < float(hi[0] - lo[0]))
                & (ly >= 0)
                & (ly < float(hi[1] - lo[1]))
                & (lz >= 0)
                & (lz < float(hi[2] - lo[2]))
            )
            if int(inside.sum()) < 50:
                continue
            collected[sc].append(
                {
                    "id": pid,
                    "area_cm2": area,
                    "lx": lx,
                    "ly": ly,
                    "lz": lz,
                    "inside": inside,
                    "valid": valid,
                }
            )

    for sc, plist in collected.items():
        # Save as compact flat arrays with patch boundaries + full grids for GT metric eval
        pts_list = []
        pids_list = []
        areas = []
        grid_dict: dict[str, np.ndarray] = {}
        for idx, p in enumerate(plist):
            ins = p["inside"]
            xyz = np.stack([p["lx"][ins], p["ly"][ins], p["lz"][ins]], axis=1).astype(np.float32)
            pts_list.append(xyz)
            pids_list.append(np.full(len(xyz), idx, dtype=np.int32))
            areas.append(p["area_cm2"])
            # Also store masked local grid for normal/continuity/spacing estimation
            gx = np.where(p["inside"], p["lx"], -1.0).astype(np.float32)
            gy = np.where(p["inside"], p["ly"], -1.0).astype(np.float32)
            gz = np.where(p["inside"], p["lz"], -1.0).astype(np.float32)
            grid_dict[f"gx_{idx}"] = gx
            grid_dict[f"gy_{idx}"] = gy
            grid_dict[f"gz_{idx}"] = gz
        out_path = cache_dir / f"{sc}_gt.npz"
        np.savez_compressed(
            out_path,
            points=np.concatenate(pts_list, axis=0) if pts_list else np.zeros((0, 3), np.float32),
            patch_idx=np.concatenate(pids_list, axis=0) if pids_list else np.zeros((0,), np.int32),
            patch_ids=np.array([p["id"] for p in plist], dtype=object),
            patch_areas=np.array(areas, dtype=np.float32),
            num_patches=np.array(len(plist), dtype=np.int32),
            **grid_dict,
        )
        print(
            f"  Saved {sc}_gt.npz: {len(plist)} patches, "
            f"{sum(len(a) for a in pts_list):,} inside GT nodes, "
            f"{out_path.stat().st_size / 1e6:.2f} MB"
        )


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    cache_dir = root / "data" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path = root / "data" / "meta" / "atlas_target_index.json"

    boxes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for cfg in BENCHMARKS:
        name = cfg["name"]
        cx, cy, cz = cfg["centre_xyz"]
        sx, sy, sz = cfg["size_xyz"]
        lo_xyz = np.array([cx - sx // 2, cy - sy // 2, cz - sz // 2], dtype=np.int64)
        hi_xyz = lo_xyz + np.array([sx, sy, sz], dtype=np.int64)
        boxes[cfg["scroll"]] = (lo_xyz, hi_xyz)

        vol_path = cache_dir / f"{name}.npz"
        meta_path = cache_dir / f"{name}_meta.json"
        if vol_path.exists() and meta_path.exists():
            print(f"[SKIP] {name} already cached ({vol_path.stat().st_size / 1e6:.1f} MB)")
            continue

        print(f"[FETCH] {name} ({cfg['regime']}) box={lo_xyz.tolist()}..{hi_xyz.tolist()}")
        lo_zyx = (int(lo_xyz[2]), int(lo_xyz[1]), int(lo_xyz[0]))
        hi_zyx = (int(hi_xyz[2]), int(hi_xyz[1]), int(hi_xyz[0]))
        ct = fetch_zarr_crop(cfg["ct_zarr"], lo_zyx, hi_zyx, max_workers=4)
        m7 = fetch_zarr_crop(cfg["m7_zarr"], lo_zyx, hi_zyx, max_workers=4)
        umb = fetch_umbilicus(cfg["umbilicus"], int(lo_xyz[2]), int(hi_xyz[2]))

        np.savez_compressed(vol_path, ct=ct, m7=m7)
        meta = {
            **cfg,
            "lo_xyz": lo_xyz.tolist(),
            "hi_xyz": hi_xyz.tolist(),
            "shape_zyx": list(ct.shape),
            "umbilicus_data": umb,
            "ct_stats": {
                "min": int(ct.min()),
                "max": int(ct.max()),
                "mean": float(ct.mean()),
                "std": float(ct.std()),
            },
            "m7_stats": {
                "min": int(m7.min()),
                "max": int(m7.max()),
                "mean": float(m7.mean()),
                "frac_gt_51": float((m7 >= 51).mean()),
            },
        }
        meta_path.write_text(json.dumps(meta, indent=2))
        print(
            f"  Saved {vol_path.name}: {vol_path.stat().st_size / 1e6:.2f} MB | "
            f"CT mean={ct.mean():.1f} std={ct.std():.1f} | m7>=51 frac={(m7>=51).mean():.3f}"
        )

    need_gt = any(not (cache_dir / f"{cfg['name']}_gt.npz").exists() for cfg in BENCHMARKS)
    if need_gt:
        print("[FETCH] ATLAS-15k GT patches via HTTP byte-range streaming...")
        fetch_atlas_gt_for_benchmarks(index_path, cache_dir, boxes)

    print("[DONE] Cache ready.")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    main()
