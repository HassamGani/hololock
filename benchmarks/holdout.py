import argparse
import json
from pathlib import Path

from run_benchmarks import ROOT, evaluate_result, load_scroll, np, run_hololock, summarize_row

SCANS = {
    "PHerc0813": ("20250821151723", "20260924033203"),
    "PHerc0826": ("20250821151701", "20260808113303"),
}


def fetch(cache):
    import numcodecs
    import pyarrow
    from hololock.fetch_data import fetch_atlas_gt_for_benchmarks, fetch_umbilicus, fetch_zarr_crop

    numcodecs.blosc.set_nthreads(1)
    pyarrow.set_cpu_count(1)
    pyarrow.set_io_thread_count(1)
    index = ROOT / "data" / "meta" / "atlas_target_index.json"
    rows = json.loads(index.read_text())
    half = np.array([192, 192, 96])
    cache.mkdir(exist_ok=True, parents=True)
    boxes = {}
    for sc, (scan, axis) in SCANS.items():
        centers = np.array([r["centre_xyz"] for r in rows if r["scroll"] == sc and r["allowed"]])
        counts = [np.all((centers >= c - half) & (centers < c + half), axis=1).sum() for c in centers]
        _, center = max(zip(counts, centers.tolist()))
        lo, hi = center - half, center + half
        print(sc, center, max(counts))
        if not (cache / f"{sc}_gt.npz").exists():
            boxes[sc] = (lo, hi)
        meta = cache / f"{sc}_meta.json"
        archive = cache / f"{sc}.npz"
        if meta.exists() and archive.exists():
            if json.loads(meta.read_text())["centre_xyz"] != center:
                raise ValueError("Holdout crop mismatch")
            continue
        ct = f"{sc}/volumes/{scan}-9.362um-1.2m-113keV-masked.zarr/0"
        mask = f"{sc}/representations/predictions/surfaces/{scan}-surface-20260413222639-surface-m7-L0-th0.2.zarr/0"
        umb = fetch_umbilicus(f"{sc}/representations/umbilicus/{scan}-umbilicus-{axis}.json", lo[2], hi[2])
        crop = [fetch_zarr_crop(path, tuple(lo[::-1]), tuple(hi[::-1]), max_workers=3) for path in (ct, mask)]
        if any(a.shape != (192, 384, 384) or not a.any() for a in crop):
            raise ValueError("Incomplete holdout crop")
        np.savez_compressed(archive, ct=crop[0], m7=crop[1])
        meta.write_text(json.dumps(dict(scroll=sc, centre_xyz=center, lo_xyz=lo.tolist(),
                                        voxel_um=9.362, umbilicus_data=umb, ct_zarr=ct, m7_zarr=mask)))
    if boxes:
        fetch_atlas_gt_for_benchmarks(index, cache, boxes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    cache = args.output_dir / "cache"
    if args.fetch:
        fetch(cache)
        return
    results = []
    for sc in SCANS:
        ct, m7, umb, lo, vox, gt, pid, wraps, count = load_scroll(sc, cache)
        result = run_hololock(sc, ct, m7, umb, lo)
        np.testing.assert_array_equal(result.winding[result.edge_v] - result.winding[result.edge_u], result.edge_k)
        row = evaluate_result(result, gt, pid, wraps, count, vox)
        row["centre_xyz"] = json.loads((cache / f"{sc}_meta.json").read_text())["centre_xyz"]
        row["gt_nodes"] = len(gt)
        print(sc, summarize_row(row))
        results.append(row)
    (args.output_dir / "holdout.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
