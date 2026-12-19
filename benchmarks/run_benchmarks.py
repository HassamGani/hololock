"""Multi-scroll benchmark & ablation runner: Baseline A vs Baseline B vs HoloLock."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from baselines.baseline_a_growpatch import run_baseline_a
from baselines.baseline_b_herculex import run_baseline_b
from eval.metrics import cluster_gt_patches_into_wraps, evaluate_result
from hololock.pipeline import run_hololock
from hololock.tifxyz_io import validate_tifxyz

SCROLLS = ["PHerc0125", "PHerc0800", "PHerc1203", "PHerc0358"]


def load_scroll(name: str, cache=ROOT / "data" / "cache"):
    d = np.load(cache / f"{name}.npz")
    ct, m7 = d["ct"], d["m7"]
    meta = json.loads((cache / f"{name}_meta.json").read_text())
    umb = np.array(meta["umbilicus_data"]["local_xy_at_z"], dtype=np.float64)
    lo = np.array(meta["lo_xyz"], dtype=np.float32)
    gt = np.load(cache / f"{name}_gt.npz", allow_pickle=True)
    gt_pts = gt["points"]
    gt_pid = gt["patch_idx"]
    n_p = int(gt["num_patches"])
    gt_wids, n_wraps = cluster_gt_patches_into_wraps(gt_pts, gt_pid, n_p)
    return ct, m7, umb, lo, float(meta["voxel_um"]), gt_pts, gt_pid, gt_wids, n_wraps


def summarize_row(m: dict) -> str:
    return (
        f"{m['method']:34s} | "
        f"med={m['gt_dist_med_vx']:4.2f}vx | "
        f"R@2={m['gt_recall_2vx']*100:5.1f}% | "
        f"R@4={m['gt_recall_4vx']*100:5.1f}% | "
        f"sJump={m['sheet_jump_rate']*100:5.2f}% | "
        f"dupW={m['dup_wrap_violation_rate']*100:5.2f}% | "
        f"hol={m['cycle_holonomy_defect_rate']*100:5.2f}% | "
        f"jfArea={m['jump_free_area_cm2']:5.2f}cm2 | "
        f"iso10={m['edge_within_10pct']*100:5.1f}% | "
        f"fCoh={m['fiber_coherence']:.3f} | "
        f"bleed={m['slab_bleed_through_rate']*100:5.2f}% | "
        f"t={m['runtime_s']:4.2f}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="Skip ablations")
    parser.add_argument("--output-dir", type=Path, help="Root for results, visualization cache and exports")
    args = parser.parse_args()
    out_dir = args.output_dir or ROOT / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    tif_root = (args.output_dir or ROOT / "outputs") / "tifxyz"
    tif_root.mkdir(parents=True, exist_ok=True)

    all_metrics = []
    # Also save compact slice & strip snapshots for visualization
    vis_dir = out_dir / "vis_cache"
    vis_dir.mkdir(parents=True, exist_ok=True)

    run_ablations = not args.fast

    for sc in SCROLLS:
        print(f"\n==================== {sc} ====================")
        ct, m7, umb, lo, v_um, gt_pts, gt_pid, gt_wids, n_wraps = load_scroll(sc)
        print(f"Shape={ct.shape} | voxel={v_um:.3f}um | GT wraps={n_wraps} ({len(gt_pts):,} nodes)")

        configs = [
            ("A", lambda: run_baseline_a(sc, ct, m7, umb, lo, cell_stride=6)),
            ("B", lambda: run_baseline_b(sc, ct, m7, umb, lo, cell_stride=6)),
            (
                "HoloLock",
                lambda: run_hololock(
                    sc,
                    ct,
                    m7,
                    umb,
                    lo,
                    cell_stride=6,
                    export_tifxyz_dir=tif_root / sc,
                ),
            ),
        ]
        if run_ablations:
            for tag, options in [
                ("Abl_no_Stitching", dict(use_stitching=False)),
                ("Abl_no_PrecisionCuts", dict(use_precision_cuts=False)),
                ("Abl_no_SupportFloor", dict(min_chart_support=0)),
                ("Abl_step_3vx", dict(mesh_step_vx=3.0)),
            ]:
                configs.append((tag, lambda tag=tag, options=options: run_hololock(
                    sc, ct, m7, umb, lo, cell_stride=6, method_name=tag, **options)))
            configs.extend(
                [
                    (
                        "Abl_no_ChartPartition",
                        lambda: run_hololock(
                            sc, ct, m7, umb, lo, cell_stride=6,
                            use_chart_partition=False, method_name="Abl_no_ChartPartition"
                        ),
                    ),
                    (
                        "Abl_no_CT_refine",
                        lambda: run_hololock(
                            sc, ct, m7, umb, lo, cell_stride=6,
                            use_ct_refine=False, method_name="Abl_no_CT_refine"
                        ),
                    ),
                    (
                        "Abl_no_CT_enhance",
                        lambda: run_hololock(
                            sc, ct, m7, umb, lo, cell_stride=6,
                            use_ct_enhance=False, method_name="Abl_no_CT_enhance"
                        ),
                    ),
                    (
                        "Abl_no_HodgeHolonomy",
                        lambda: run_hololock(
                            sc, ct, m7, umb, lo, cell_stride=6,
                            use_hodge_holonomy=False, method_name="Abl_no_HodgeHolonomy"
                        ),
                    ),
                    (
                        "Abl_no_JunctionGate",
                        lambda: run_hololock(
                            sc, ct, m7, umb, lo, cell_stride=6,
                            use_junction_gate=False, method_name="Abl_no_JunctionGate"
                        ),
                    ),
                    (
                        "Abl_no_CoupledOpt",
                        lambda: run_hololock(
                            sc, ct, m7, umb, lo, cell_stride=6,
                            use_coupled_opt=False, method_name="Abl_no_CoupledOpt"
                        ),
                    ),
                    (
                        "Abl_no_AdaptiveSlab",
                        lambda: run_hololock(
                            sc, ct, m7, umb, lo, cell_stride=6,
                            use_adaptive_slab=False, method_name="Abl_no_AdaptiveSlab"
                        ),
                    ),
                ]
            )

        vis_save = {}
        for tag, fn in configs:
            res = fn()
            if tag not in ("A", "B"):
                if not np.array_equal(res.winding[res.edge_v] - res.winding[res.edge_u], res.edge_k):
                    raise ValueError(f"{sc} inconsistent winding")
            if tag == "HoloLock":
                if any(label(g["valid"])[1] != 1 for g in res.grids):
                    raise ValueError(f"{sc} disconnected mesh")
            metrics = evaluate_result(res, gt_pts, gt_pid, gt_wids, n_wraps, v_um)
            all_metrics.append(metrics)
            print(" ", summarize_row(metrics))
            if tag in ("A", "B", "HoloLock"):
                # Save largest sheet strip + mid-slice surfel overlay for publication figures
                z_mid = ct.shape[0] // 2
                sl = (res.sheet_id >= 0) & (np.abs(res.pos[:, 2] - z_mid) <= 4.0)
                vis_save[f"{tag}_pos"] = res.pos[sl]
                vis_save[f"{tag}_sid"] = res.sheet_id[sl]
                vis_save[f"{tag}_wind"] = res.winding[sl]
                # Find best-overlapping grid strip for side-by-side comparison
                if res.grids:
                    best_g = max(res.grids, key=lambda g: int(g["valid"].sum()))
                    vis_save[f"{tag}_strip"] = best_g["strip"]
                    vis_save[f"{tag}_strip_valid"] = best_g["valid"]
                    vis_save[f"{tag}_strip_meta"] = np.array(
                        [best_g["sheet_id"], best_g["winding"], best_g["bleed_frac"]], dtype=np.float32
                    )
                    # Also save all grid nodes near z_mid for crisp smooth cross-section curve plotting
                    gpts, gsids = [], []
                    for g in res.grids:
                        vm = g["valid"]
                        pts_g = g["xyz"][vm]
                        mz = np.abs(pts_g[:, 2] - z_mid) <= 2.5
                        if mz.any():
                            gpts.append(pts_g[mz])
                            gsids.append(np.full(int(mz.sum()), int(g["sheet_id"]), dtype=np.int32))
                    if gpts:
                        vis_save[f"{tag}_gpts"] = np.concatenate(gpts, axis=0)
                        vis_save[f"{tag}_gsids"] = np.concatenate(gsids, axis=0)

        np.savez_compressed(vis_dir / f"{sc}_vis.npz", **vis_save)

        # Validate exported tifxyz integrity on HoloLock output
        sc_tifs = sorted((tif_root / sc).glob("*"))
        ok_cnt = 0
        min_z_all = float("inf")
        for td in sc_tifs:
            if (td / "meta.json").exists():
                chk = validate_tifxyz(td)
                if chk["ok"]:
                    ok_cnt += 1
                    min_z_all = min(min_z_all, chk["min_z"])
        if ok_cnt != 40 or len(sc_tifs) != 40:
            raise ValueError(f"{sc} expected 40 valid exports, found {ok_cnt}/{len(sc_tifs)}")
        print(f"  [tifxyz audit] {ok_cnt}/{len(sc_tifs)} valid VC3D dirs, min_Z={min_z_all:.1f} > 0")

    res_path = out_dir / "results.json"
    res_path.write_text(json.dumps(all_metrics, indent=2))
    print(f"\n[DONE] Saved {res_path}")


if __name__ == "__main__":
    main()
