"""6-Scroll Head-to-Head Benchmark: Final HoloLock 0.3.0 (030fb3f) vs saved b4c006c & Real Upstream HerculeX.

Reads local crops (PHerc0125/0800/1203/0358) from `data/cache/` and Drive crops
(PHerc1545/1447) in-place from Google Drive without copying large files locally.
Limits CPU concurrency to 2 threads.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["HOLOLOCK_NUM_THREADS"] = "2"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from eval.metrics import evaluate_result
from hololock.pipeline import run_hololock
from scripts.bench_6scrolls_real_herculex import SCROLLS, fmt, load_scroll_any


def _mean_dict(rows: list[dict], keys: list[str]) -> dict[str, float]:
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def main() -> None:
    prev_path = ROOT / "benchmarks" / "results_6scrolls_b4c006c.json"
    prev = json.loads(prev_path.read_text())
    prev_rows = prev["results"]

    new_hl_rows: list[dict] = []
    if "--plot-only" in sys.argv:
        data = json.loads((ROOT / "benchmarks" / "results_6scrolls_v030.json").read_text())
        combined = data["results"]
    else:
        for sc in SCROLLS:
            ct, m7, umb, lo, v_um, gt_pts, gt_pid, gt_wids, n_wraps = load_scroll_any(sc)
            print(f"\n=== {sc} (shape={ct.shape}, voxel={v_um:.3f} um, wraps={n_wraps}, gt={len(gt_pts):,}) ===")
            res_hl = run_hololock(
                sc,
                ct,
                m7,
                umb,
                lo,
                cell_stride=6,
                method_name="HoloLock_v030",
            )
            mhl = evaluate_result(res_hl, gt_pts, gt_pid, gt_wids, n_wraps, v_um)
            new_hl_rows.append(mhl)
            print(" ", fmt(mhl))

        # Combine saved reference rows (BaselineA, HerculeX raw/3vx, b4c006c, Hybrid) with fresh HoloLock 0.3.0
        combined = list(prev_rows) + new_hl_rows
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
        b4_rows = [r for r in prev_rows if r["method"] == "HoloLock_v2_b4c006c"]
        hx3_rows = [r for r in prev_rows if r["method"] == "Upstream_HerculeX_3vx_interp"]
        hyb_rows = [r for r in prev_rows if r["method"] == "HerculeX_plus_HoloLock_S34"]

        mean_v030 = _mean_dict(new_hl_rows, metric_keys)
        mean_b4 = _mean_dict(b4_rows, metric_keys)
        mean_hx3 = _mean_dict(hx3_rows, metric_keys)
        mean_hyb = _mean_dict(hyb_rows, metric_keys)
        delta_vs_b4 = {k: round(mean_v030[k] - mean_b4[k], 6) for k in metric_keys}

        print("\n================ 6-SCROLL MEAN SUMMARY ================")
        for label, d in [
            ("Upstream_HerculeX_3vx_interp (saved)", mean_hx3),
            ("HoloLock_v2_b4c006c (saved, step=3.0)", mean_b4),
            ("HerculeX_plus_HoloLock_S34 (saved)", mean_hyb),
            ("HoloLock_v030 (030fb3f, step=2.5)", mean_v030),
        ]:
            print(
                f"  {label:40s} | med={d['gt_dist_med_vx']:.3f} vx ({d['gt_dist_med_um']:.2f} um) "
                f"| R@2={d['gt_recall_2vx']*100:.2f}% | R@4={d['gt_recall_4vx']*100:.2f}% "
                f"| sJ={d['sheet_jump_rate']*100:.2f}% | dupW={d['dup_wrap_violation_rate']*100:.4f}% "
                f"| hol={d['cycle_holonomy_defect_rate']*100:.3f}% | jfA={d['jump_free_area_cm2']:.3f} cm2 "
                f"| pcs={d['num_sheets']:.1f} | iso10={d['edge_within_10pct']*100:.2f}% "
                f"| fCoh={d['fiber_coherence']:.3f} | bleed={d['slab_bleed_through_rate']*100:.2f}% "
                f"| t={d['runtime_s']:.2f}s"
            )
        print("\n  Delta (v0.3.0 - b4c006c):", json.dumps(delta_vs_b4, indent=2))

        out_json = ROOT / "benchmarks" / "results_6scrolls_v030.json"
        out_json.write_text(
            json.dumps(
                {
                    "hololock_version": "0.3.0",
                    "hololock_commit": "030fb3f",
                    "reference_baseline_json": "benchmarks/results_6scrolls_b4c006c.json",
                    "herculex_commit": prev["herculex_commit"],
                    "threads": 2,
                    "hololock_v030_defaults": {"cell_stride": 6, "mesh_step_vx": 2.5},
                    "b4c006c_defaults": {"cell_stride": 6, "mesh_step_vx": 3.0},
                    "means": {
                        "Upstream_HerculeX_3vx_interp": mean_hx3,
                        "HoloLock_v2_b4c006c": mean_b4,
                        "HerculeX_plus_HoloLock_S34": mean_hyb,
                        "HoloLock_v030": mean_v030,
                    },
                    "delta_v030_vs_b4c006c": delta_vs_b4,
                    "results": combined,
                },
                indent=2,
            )
        )
        print(f"\nSaved {out_json}")

    # Plot 6-scroll summary bar figure comparing Baseline A | Upstream HerculeX (3-vx) | HoloLock v2 (b4c006c) | HoloLock 0.3.0
    by = {(m["scroll"], m["method"]): m for m in combined}
    methods = [
        ("BaselineA_m7_GrowPatch", "Baseline A\n(GrowPatch)", "#c94c4c"),
        ("Upstream_HerculeX_3vx_interp", "Upstream HerculeX\n(3-vx interp)", "#2c6fb3"),
        ("HoloLock_v2_b4c006c", "HoloLock v2\n(b4c006c)", "#5a9a79"),
        ("HoloLock_v030", "HoloLock 0.3.0\n(030fb3f)", "#0e5a3e"),
    ]
    panels = [
        ("gt_recall_2vx", "Surface Recall @ 2 vx (%) ↑", 100.0),
        ("gt_dist_med_vx", "Median Error vs ATLAS-15k (vx) ↓", 1.0),
        ("sheet_jump_rate", "Cross-Winding Sheet-Jump (%) ↓", 100.0),
        ("dup_wrap_violation_rate", "Same-Wrap Violations (%) ↓", 100.0),
        ("slab_bleed_through_rate", "Inter-Sheet Bleed-Through (%) ↓", 100.0),
        ("edge_within_10pct", "Isometric Edge ≤ 10% (%) ↑", 100.0),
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
                # Label Mean cleanly on every panel, plus key per-scroll groups on non-cluttered panels
                show_all_mean = (bi == len(vals) - 1)
                show_scroll = (key in ("gt_recall_2vx", "gt_dist_med_vx", "edge_within_10pct")) and (bi % 2 == 0)
                if show_all_mean or show_scroll:
                    h = b.get_height()
                    fmt_s = f"{h:.2f}" if (key == "dup_wrap_violation_rate" or key == "slab_bleed_through_rate") else (f"{h:.2f}" if h < 10 else f"{h:.1f}")
                    y_off = 0.0
                    if show_all_mean and key in ("sheet_jump_rate", "dup_wrap_violation_rate", "slab_bleed_through_rate"):
                        y_off = ymax * (0.015 if mi % 2 == 0 else 0.055)
                    ax.text(
                        b.get_x() + b.get_width() / 2,
                        h + y_off,
                        fmt_s,
                        ha="center",
                        va="bottom",
                        fontsize=5.6 if not show_all_mean else 6.0,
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
        "6-Scroll Benchmark (143 Verified Wraps): HoloLock 0.3.0 (030fb3f) vs b4c006c & Real Upstream HerculeX (d1d5c6cf)",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.895])
    out_png = ROOT / "docs" / "figures_v2" / "benchmark_6scrolls_v030.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
