"""Fetch Phase-2 data strictly to Google Drive (zero local SSD bloat).

1. PHerc1545 & PHerc1447 384x384x192 benchmark crops (CT + m7 + ATLAS-15k GT + L4 radial umbilicus).
2. PHerc1447 w058 512x512x768 Greek-letter multi-slab ROI (strictly 3DINK_PRIZE_ALLOWED: z_max=14288 < 16198!)
   plus matching official published w058 surface-volume slice for independent Reader-V3 reference parity.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import fsspec
import numpy as np
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hololock.fetch_data import HF_BASE, S3_BASE, fetch_zarr_crop

DRIVE = Path("/Users/hassamgani/Library/CloudStorage/GoogleDrive-hassamgani880@gmail.com/My Drive/Comp0/vesuvius-dec-2026/data")
DRIVE.mkdir(parents=True, exist_ok=True)


def estimate_umbilicus_from_l4(ct_l4_rel: str, z0: int, z1: int) -> dict:
    """Pure-CT radial-gradient-symmetry umbilicus axis estimation from tiny L4 slices."""
    meta = requests.get(f"{S3_BASE}/{ct_l4_rel}/.zarray", timeout=30).json()
    Z4, H4, W4 = [int(v) for v in meta["shape"]]
    zl0 = max(0, z0 // 16)
    zl1 = min(Z4, (z1 - 1) // 16 + 2)
    slab = fetch_zarr_crop(ct_l4_rel, (zl0, 0, 0), (zl1, H4, W4), max_workers=4)

    ctrl = []
    for zi in range(zl0, zl1):
        sl = slab[zi - zl0].astype(np.float32)
        gy, gx = np.gradient(sl)
        mag = np.hypot(gx, gy)
        pos_m = mag > 0
        if not pos_m.any():
            continue
        thr = float(np.percentile(mag[pos_m], 85))
        mask = mag > thr
        yy, xx = np.nonzero(mask)
        if len(xx) < 200:
            continue
        step = max(1, len(xx) // 3500)
        xx = xx[::step].astype(np.float64)
        yy = yy[::step].astype(np.float64)
        gxx = (gx[mask] / mag[mask])[::step].astype(np.float64)
        gyy = (gy[mask] / mag[mask])[::step].astype(np.float64)
        tx, ty = -gyy, gxx
        A = np.array([[np.sum(tx * tx), np.sum(tx * ty)], [np.sum(tx * ty), np.sum(ty * ty)]])
        b = np.array([np.sum(tx * (tx * xx + ty * yy)), np.sum(ty * (tx * xx + ty * yy))])
        try:
            px, py = np.linalg.solve(A + 1e-6 * np.eye(2), b)
        except np.linalg.LinAlgError:
            ys, xs = np.nonzero(sl > 0)
            px, py = float(xs.mean()), float(ys.mean())
        ctrl.append([float(px * 16.0), float(py * 16.0), float(zi * 16.0)])

    arr = np.asarray(ctrl, dtype=np.float64)
    # Smooth control points gently if multiple z slices
    zs = np.arange(z0, z1, dtype=np.float64)
    ux = np.interp(zs, arr[:, 2], arr[:, 0])
    uy = np.interp(zs, arr[:, 2], arr[:, 1])
    return {
        "source": f"L4_radial_gradient_symmetry({ct_l4_rel})",
        "control_points": arr.tolist(),
        "local_xy_at_z": np.stack([ux, uy], axis=1).tolist(),
    }


def fetch_gt_for_box(scroll: str, lo_xyz: np.ndarray, hi_xyz: np.ndarray, out_path: Path) -> None:
    if out_path.exists():
        print(f"[SKIP] {out_path.name}")
        return
    rows = json.loads((ROOT / "data" / "meta" / "atlas_target_index.json").read_text())
    wanted: dict[int, list[dict]] = {}
    for r in rows:
        if r["scroll"] != scroll or not r["allowed"]:
            continue
        bmin = np.asarray(r["box_min_xyz"], dtype=np.int64)
        bmax = np.asarray(r["box_max_xyz"], dtype=np.int64)
        if np.all(bmax >= lo_xyz) and np.all(bmin < hi_xyz):
            wanted.setdefault(int(r["shard"]), []).append(r)

    fs = fsspec.filesystem("http")
    pts_list, pids_list, areas, ids = [], [], [], []
    idx = 0
    for shard, items in sorted(wanted.items()):
        ridx = [int(it["row"]) for it in items]
        url = f"{HF_BASE}/train-{shard:05d}-of-00018.parquet"
        cdn = requests.head(url, allow_redirects=True, timeout=20).url
        print(f"  Streaming {len(ridx)} GT patches for {scroll} from shard {shard:02d}...")
        with fs.open(cdn, "rb", block_size=2 * 1024 * 1024) as f:
            pf = pq.ParquetFile(f)
            tbl = pf.read(columns=["id", "area_cm2", "x", "y", "z"])
        sub = tbl.take(ridx)
        for k in range(sub.num_rows):
            gx = np.asarray(sub["x"][k].as_py(), dtype=np.float32)
            gy = np.asarray(sub["y"][k].as_py(), dtype=np.float32)
            gz = np.asarray(sub["z"][k].as_py(), dtype=np.float32)
            valid = (gx >= 0) & (gy >= 0) & (gz >= 0)
            lx, ly, lz = gx - float(lo_xyz[0]), gy - float(lo_xyz[1]), gz - float(lo_xyz[2])
            ins = (
                valid
                & (lx >= 0) & (lx < float(hi_xyz[0] - lo_xyz[0]))
                & (ly >= 0) & (ly < float(hi_xyz[1] - lo_xyz[1]))
                & (lz >= 0) & (lz < float(hi_xyz[2] - lo_xyz[2]))
            )
            if int(ins.sum()) < 50:
                continue
            xyz = np.stack([lx[ins], ly[ins], lz[ins]], axis=1).astype(np.float32)
            pts_list.append(xyz)
            pids_list.append(np.full(len(xyz), idx, dtype=np.int32))
            areas.append(float(sub["area_cm2"][k].as_py()))
            ids.append(sub["id"][k].as_py())
            idx += 1

    np.savez_compressed(
        out_path,
        points=np.concatenate(pts_list, axis=0) if pts_list else np.zeros((0, 3), np.float32),
        patch_idx=np.concatenate(pids_list, axis=0) if pids_list else np.zeros((0,), np.int32),
        patch_ids=np.array(ids, dtype=object),
        patch_areas=np.array(areas, dtype=np.float32),
        num_patches=np.array(idx, dtype=np.int32),
    )
    print(f"  Saved {out_path.name}: {idx} patches, {sum(len(a) for a in pts_list):,} GT nodes")


EXTRA_BENCH = [
    {
        "name": "PHerc1545",
        "scroll": "PHerc1545",
        "voxel_um": 9.362,
        "energy_keV": 113,
        "regime": "HerculeX showcase scroll, dense inner wraps (r≈758 vx)",
        "centre_xyz": [3076, 2670, 9169],
        "size_xyz": [384, 384, 192],
        "ct_zarr": "PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr/0",
        "ct_l4": "PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr/4",
        "m7_zarr": "PHerc1545/representations/predictions/surfaces/20250821151648-surface-20260413222639-surface-m7-L0-th0.2.zarr/0",
        "reserved_z_min": 13974,  # floor(2 * 20961 / 3)
    },
    {
        "name": "PHerc1447",
        "scroll": "PHerc1447",
        "voxel_um": 8.640,
        "energy_keV": 116,
        "regime": "dense multi-wrap ink scroll, 8.64 µm (r≈1284 vx)",
        "centre_xyz": [4831, 4879, 6507],
        "size_xyz": [384, 384, 192],
        "ct_zarr": "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0",
        "ct_l4": "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/4",
        "m7_zarr": "PHerc1447/representations/predictions/surfaces/20250521151220-surface-20260413222639-surface-m7-L0-th0.2.zarr/0",
        "reserved_z_min": 16198,  # floor(2 * 24297 / 3)
    },
]


def main() -> None:
    for cfg in EXTRA_BENCH:
        name = cfg["name"]
        cx, cy, cz = cfg["centre_xyz"]
        sx, sy, sz = cfg["size_xyz"]
        lo = np.array([cx - sx // 2, cy - sy // 2, cz - sz // 2], dtype=np.int64)
        hi = lo + np.array([sx, sy, sz], dtype=np.int64)
        assert hi[2] < cfg["reserved_z_min"], f"{name} violates reserved zone!"
        vol_p = DRIVE / f"{name}.npz"
        meta_p = DRIVE / f"{name}_meta.json"
        if not (vol_p.exists() and meta_p.exists()):
            print(f"[FETCH->DRIVE] {name} box={lo.tolist()}..{hi.tolist()}")
            ct = fetch_zarr_crop(cfg["ct_zarr"], (lo[2], lo[1], lo[0]), (hi[2], hi[1], hi[0]), max_workers=4)
            m7 = fetch_zarr_crop(cfg["m7_zarr"], (lo[2], lo[1], lo[0]), (hi[2], hi[1], hi[0]), max_workers=4)
            umb = estimate_umbilicus_from_l4(cfg["ct_l4"], int(lo[2]), int(hi[2]))
            np.savez_compressed(vol_p, ct=ct, m7=m7)
            meta = {**cfg, "lo_xyz": lo.tolist(), "hi_xyz": hi.tolist(), "shape_zyx": list(ct.shape), "umbilicus_data": umb}
            meta_p.write_text(json.dumps(meta, indent=2))
            print(f"  Saved {vol_p} ({vol_p.stat().st_size / 1e6:.2f} MB)")
        fetch_gt_for_box(cfg["scroll"], lo, hi, DRIVE / f"{name}_gt.npz")

    # Fetch PHerc1447 w058 512x512x768 Greek-letter multi-slab ROI (STRICTLY z_max=14288 < 16198!)
    w_name = "PHerc1447_w058_768"
    w_lo = np.array([2208, 2816, 13520], dtype=np.int64)
    w_hi = w_lo + np.array([512, 512, 768], dtype=np.int64)
    assert w_hi[2] < 16198, "PHerc1447 w058 violates reserved zone!"
    w_vol = DRIVE / f"{w_name}.npz"
    w_meta = DRIVE / f"{w_name}_meta.json"
    if not (w_vol.exists() and w_meta.exists()):
        print(f"[FETCH->DRIVE] {w_name} (MULTI-SLAB + GREEK LETTERS) box={w_lo.tolist()}..{w_hi.tolist()}")
        ct_z = "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0"
        m7_z = "PHerc1447/representations/predictions/surfaces/20250521151220-surface-20260413222639-surface-m7-L0-th0.2.zarr/0"
        l4_z = "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/4"
        ct = fetch_zarr_crop(ct_z, (w_lo[2], w_lo[1], w_lo[0]), (w_hi[2], w_hi[1], w_hi[0]), max_workers=4)
        m7 = fetch_zarr_crop(m7_z, (w_lo[2], w_lo[1], w_lo[0]), (w_hi[2], w_hi[1], w_hi[0]), max_workers=4)
        umb = estimate_umbilicus_from_l4(l4_z, int(w_lo[2]), int(w_hi[2]))
        np.savez_compressed(w_vol, ct=ct, m7=m7)
        w_meta.write_text(
            json.dumps(
                {
                    "name": w_name,
                    "scroll": "PHerc1447",
                    "voxel_um": 8.640,
                    "energy_keV": 116,
                    "lo_xyz": w_lo.tolist(),
                    "hi_xyz": w_hi.tolist(),
                    "shape_zyx": list(ct.shape),
                    "reserved_z_min": 16198,
                    "prize_allowed": True,
                    "umbilicus_data": umb,
                },
                indent=2,
            )
        )
        print(f"  Saved {w_vol} ({w_vol.stat().st_size / 1e6:.2f} MB)")

    # Fetch matching official w058 surface-volume slice (31 x 512 x 512) corresponding to ds8 (400:464, 96:160) -> (3200:3712, 768:1280)
    sv_p = DRIVE / "pherc1447_w058_ref_sv.npz"
    if not sv_p.exists():
        sv_z = "PHerc1447/segments/20260928183143-w058/surface-volumes/8.64um-1.2m-116keV-volume-20250521151220.zarr/0"
        print("[FETCH->DRIVE] PHerc1447 w058 official surface-volume crop (31x512x512)...")
        sv = fetch_zarr_crop(sv_z, (0, 3200, 768), (31, 3712, 1280), max_workers=4)
        np.savez_compressed(sv_p, sv=sv, r0=3200, r1=3712, c0=768, c1=1280)
        print(f"  Saved {sv_p} ({sv_p.stat().st_size / 1e6:.2f} MB)")

    print("[DONE] Phase 2 Drive data ready.")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    main()
