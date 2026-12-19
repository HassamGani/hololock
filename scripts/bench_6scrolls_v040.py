"""6-Scroll Head-to-Head Benchmark: HoloLock v0.4.0 vs v0.3.0, b4c006c, and saved Upstream HerculeX.

Reads local crops (PHerc0125/0800/1203/0358) from the read-only cache and Drive crops
(PHerc1545/1447) in-place from Google Drive. Caps concurrency to 3 threads.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["HOLOLOCK_THREADS"] = "3"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

torch.set_num_threads(3)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from eval.metrics import cluster_gt_patches_into_wraps, evaluate_result
from hololock.pipeline import run_hololock
from scripts.bench_6scrolls_real_herculex import DRIVE_DATA, SCROLLS, fmt

LOCAL_CACHE = Path(
    os.environ.get(
        "HOLOLOCK_CACHE_DIR",
        "/Users/hassamgani/Desktop/proj/Comp0/vesuvius-dec-2026/data/cache",
    )
)


def load_scroll_ro(name: str):
    base = LOCAL_CACHE if (LOCAL_CACHE / f"{name}.npz").exists() else DRIVE_DATA
    d = np.load(base / f"{name}.npz")
    ct, m7 = d["ct"], d["m7"]
    meta = json.loads((base / f"{name}_meta.json").read_text())
    umb = np.array(meta["umbilicus_data"]["local_xy_at_z"], dtype=np.float64)
    lo = np.array(meta["lo_xyz"], dtype=np.float32)
    gt = np.load(base / f"{name}_gt.npz", allow_pickle=True)
    gt_pts = gt["points"]
    gt_pid = gt["patch_idx"]
    gt_wids, n_wraps = cluster_gt_patches_into_wraps(gt_pts, gt_pid, int(gt["num_patches"]))
    return ct, m7, umb, lo, float(meta["voxel_um"]), gt_pts, gt_pid, gt_wids, n_wraps


def _mean_dict(rows: list[dict], keys: list[str]) -> dict[str, float]:
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def main() -> None:
    prev_path = ROOT / "benchmarks" / "results_6scrolls_b4c006c.json"
    prev = json.loads(prev_path.read_text())
    prev_rows = prev["results"]
    v030_path = ROOT / "benchmarks" / "results_6scrolls_v030.json"
    v030_data = json.loads(v030_path.read_text())
    v030_hl = [r for r in v030_data["results"] if r["method"] == "HoloLock_v030"]

    metric_keys = [
        "gt_dist_med_vx",
        "gt_dist_med_um",
        "gt_recall_2vx",
        "gt_recall_4vx",
        "sheet_jump_rate",
        "dup_wrap_violation_rate",
        "cycle_holonomy_defect_rate",
        "jump_free_area_cm2",
        "num_sheets",
        "edge_within_10pct",
        "fiber_coherence",
        "slab_bleed_through_rate",
        "runtime_s",
    ]

    if "--plot-only" in sys.argv:
        data = json.loads((ROOT / "benchmarks" / "results_6scrolls_v040.json").read_text())
        combined = data["results"]
    else:
        new_hl_rows: list[dict] = []
        for sc in SCROLLS:
            ct, m7, umb, lo, v_um, gt_pts, gt_pid, gt_wids, n_wraps = load_scroll_ro(sc)
            print(f"\n=== {sc} (shape={ct.shape}, voxel={v_um:.3f} um, wraps={n_wraps}, gt={len(gt_pts):,}) ===")
            res_hl = run_hololock(
                sc,
                ct,
                m7,
                umb,
                lo,
                cell_stride=6,
                method_name="HoloLock_v040",
            )
            mhl = evaluate_result(res_hl, gt_pts, gt_pid, gt_wids, n_wraps, v_um)
            new_hl_rows.append(mhl)
            print(" ", fmt(mhl))
            d_info = res_hl.diagnostics
            print(
                f"  diag: bp={d_info.get('before_partition')} pc={d_info.get('partition_charts')} "
                f"sm={d_info.get('seam_merges')} defrag={d_info.get('defrag_merges', 0)} "
                f"sheets={mhl['num_sheets']} s1={d_info.get('stage1_s')}s s2={d_info.get('stage2_s')}s "
                f"s3={d_info.get('stage3_s')}s s4={d_info.get('stage4_s')}s"
            )

        combined = list(prev_rows) + list(v030_hl) + new_hl_rows
        hx3_rows = [r for r in prev_rows if r["method"] == "Upstream_HerculeX_3vx_interp"]
        b4_rows = [r for r in prev_rows if r["method"] == "HoloLock_v2_b4c006c"]
        hyb_rows = [r for r in prev_rows if r["method"] == "HerculeX_plus_HoloLock_S34"]

        mean_v040 = _mean_dict(new_hl_rows, metric_keys)
        mean_v030 = _mean_dict(v030_hl, metric_keys)
        mean_hx3 = _mean_dict(hx3_rows, metric_keys)
        mean_b4 = _mean_dict(b4_rows, metric_keys)
        mean_hyb = _mean_dict(hyb_rows, metric_keys)
        four_rows = [r for r in new_hl_rows if r["scroll"] in ("PHerc0125", "PHerc0800", "PHerc1203", "PHerc0358")]
        mean_4sc = _mean_dict(four_rows, metric_keys)
        delta_vs_v030 = {k: round(mean_v040[k] - mean_v030[k], 6) for k in metric_keys}

        print("\n================ 6-SCROLL MEAN SUMMARY ================")
        for label, d in [
            ("Upstream_HerculeX_3vx_interp (saved)", mean_hx3),
            ("HoloLock_v2_b4c006c (saved)", mean_b4),
            ("HerculeX_plus_HoloLock_S34 (saved)", mean_hyb),
            ("HoloLock_v030 (saved)", mean_v030),
            ("HoloLock_v040 (fresh)", mean_v040),
        ]:
            print(
                f"  {label:40s} | med={d['gt_dist_med_vx']:.3f} vx | R@2={d['gt_recall_2vx']*100:.2f}% "
                f"| R@4={d['gt_recall_4vx']*100:.2f}% | sJ={d['sheet_jump_rate']*100:.3f}% "
                f"| dupW={d['dup_wrap_violation_rate']*100:.4f}% | hol={d['cycle_holonomy_defect_rate']*100:.3f}% "
                f"| jfA={d['jump_free_area_cm2']:.3f} cm2 | pcs={d['num_sheets']:.1f} "
                f"| iso10={d['edge_within_10pct']*100:.2f}% | bleed={d['slab_bleed_through_rate']*100:.2f}% "
                f"| t={d['runtime_s']:.2f}s"
            )
        print(
            f"\n  4-scroll mean (v0.4.0): pcs={mean_4sc['num_sheets']:.2f} | "
            f"R@2={mean_4sc['gt_recall_2vx']*100:.2f}% | R@4={mean_4sc['gt_recall_4vx']*100:.2f}% | "
            f"sJ={mean_4sc['sheet_jump_rate']*100:.3f}% | dupW={mean_4sc['dup_wrap_violation_rate']*100:.4f}% | "
            f"hol={mean_4sc['cycle_holonomy_defect_rate']*100:.3f}% | bleed={mean_4sc['slab_bleed_through_rate']*100:.2f}% | "
            f"iso10={mean_4sc['edge_within_10pct']*100:.2f}% | jfA={mean_4sc['jump_free_area_cm2']:.3f} cm2"
        )
        print("  Delta (v0.4.0 - v0.3.0):", json.dumps(delta_vs_v030, indent=2))

        out_json = ROOT / "benchmarks" / "results_6scrolls_v040.json"
        out_json.write_text(
            json.dumps(
                {
                    "hololock_version": "0.4.0",
                    "reference_baseline_json": "benchmarks/results_6scrolls_b4c006c.json",
                    "herculex_commit": prev["herculex_commit"],
                    "threads": 3,
                    "means": {
                        "Upstream_HerculeX_3vx_interp": mean_hx3,
                        "HoloLock_v2_b4c006c": mean_b4,
                        "HerculeX_plus_HoloLock_S34": mean_hyb,
                        "HoloLock_v030": mean_v030,
                        "HoloLock_v040": mean_v040,
                    },
                    "means_4scroll_v040": mean_4sc,
                    "delta_v040_vs_v030": delta_vs_v030,
                    "results": combined,
                },
                indent=2,
            )
        )
        print(f"\nSaved {out_json}")

    by = {(m["scroll"], m["method"]): m for m in combined}
    methods = [
        ("BaselineA_m7_GrowPatch", "Baseline A\n(GrowPatch)", "#c94c4c"),
        ("Upstream_HerculeX_3vx_interp", "Upstream HerculeX\n(3-vx interp)", "#2c6fb3"),
        ("HoloLock_v030", "HoloLock v0.3.1\n(base 36d6921)", "#5a9a79"),
        ("HoloLock_v040", "HoloLock v0.4.0\n(CT-bridge + defrag)", "#0e5a3e"),
    ]
    panels = [
        ("gt_recall_2vx", "Surface Recall @ 2 vx (%) ↑", 100.0),
        ("gt_dist_med_vx", "Median Error vs ATLAS-15k (vx) ↓", 1.0),
        ("sheet_jump_rate", "Cross-Winding Sheet-Jump (%) ↓", 100.0),
        ("dup_wrap_violation_rate", "Same-Wrap Violations (%) ↓", 100.0),
        ("slab_bleed_through_rate", "Inter-Sheet Bleed-Through (%) ↓", 100.0),
        ("num_sheets", "Output Sheet Pieces ↓", 1.0),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18.2, 10.0), dpi=150)
    xlabs = [s.replace("PHerc", "") for s in SCROLLS] + ["Mean"]
    x = np.arange(len(xlabs))
    w = 0.20
    for ax, (key, title, scale) in zip(axes.ravel(), panels):
        ymax = 0.0
        for mi, (mk, ml, col) in enumerate(methods):
            vals = [by[(sc, mk)][key] * scale for sc in SCROLLS]
            vals.append(float(np.mean(vals)))
            ymax = max(ymax, max(vals) if vals else 0.0)
            bars = ax.bar(
                x + (mi - 1.5) * w,
                vals,
                width=w,
                label=ml,
                color=col,
                edgecolor="white",
                linewidth=0.5,
            )
            for bi, b in enumerate(bars):
                show_all_mean = bi == len(vals) - 1
                show_scroll = (key in ("gt_recall_2vx", "gt_dist_med_vx", "num_sheets")) and (bi % 2 == 0)
                if show_all_mean or show_scroll:
                    h = b.get_height()
                    if key in ("dup_wrap_violation_rate", "slab_bleed_through_rate"):
                        fmt_s = f"{h:.2f}"
                    elif key == "num_sheets":
                        fmt_s = f"{h:.0f}" if not show_all_mean else f"{h:.1f}"
                    else:
                        fmt_s = f"{h:.2f}" if h < 10 else f"{h:.1f}"
                    y_off = 0.0
                    if key in ("gt_recall_2vx", "gt_dist_med_vx", "num_sheets"):
                        if mi == 2:
                            y_off = ymax * 0.028
                        elif mi == 3:
                            y_off = ymax * 0.002
                    if show_all_mean and key in ("sheet_jump_rate", "dup_wrap_violation_rate", "slab_bleed_through_rate"):
                        y_off = ymax * (0.012 if mi == 3 else (0.048 if mi == 2 else 0.012))
                    ax.text(
                        b.get_x() + b.get_width() / 2,
                        h + y_off,
                        fmt_s,
                        ha="center",
                        va="bottom",
                        fontsize=5.2 if not show_all_mean else 5.5,
                        fontweight="bold" if mi == 3 else "normal",
                    )
        ax.set_ylim(0, max(ymax * 1.18, 0.5))
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabs, fontsize=8.8)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=10.5,
        bbox_to_anchor=(0.5, 0.948),
    )
    fig.suptitle(
        "6-Scroll Benchmark (143 Verified Wraps): HoloLock v0.4.0 vs v0.3.1 & Saved Upstream HerculeX (d1d5c6cf)",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.895])
    out_png = ROOT / "docs" / "figures_v2" / "benchmark_6scrolls_v040.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
