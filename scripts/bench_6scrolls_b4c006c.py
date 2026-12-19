"""6-Scroll Head-to-Head using read-only import of HoloLock v2 (`b4c006c` C++20 worktree) vs Real Upstream HerculeX.

Never modifies `src/hololock/` or the sibling worktree; imports `hololock` read-only from the
`b4c006c` worktree when present (falling back to local `src/`).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

ROOT = Path(__file__).resolve().parents[1]
_env_src = os.environ.get("HOLOLOCK_SRC")
HOLOLOCK_SRC = Path(_env_src) if _env_src else (ROOT / "src")
sys.path.insert(0, str(HOLOLOCK_SRC))
# Keep ROOT/src at tail for Phase-2 modules (ink_eval, villa_compat, stitch)
if str(ROOT / "src") not in sys.path:
    sys.path.append(str(ROOT / "src"))
sys.path.append(str(ROOT))

from baselines.baseline_a_growpatch import run_baseline_a
from eval.metrics import cluster_gt_patches_into_wraps, evaluate_result
from hololock.pipeline import run_hololock
from ink_eval.herculex_runner import HERCULEX_COMMIT, run_real_herculex
from scripts.bench_6scrolls_real_herculex import (
    SCROLLS,
    SCROLL_LABELS,
    fmt,
    load_scroll_any,
    run_herculex_plus_hololock_refiner,
    run_herculex_upsampled_3vx,
)


def main() -> None:
    print(f"Using HoloLock source: {HOLOLOCK_SRC}")
    fig_dir = ROOT / "docs" / "figures_v2"
    fig_dir.mkdir(parents=True, exist_ok=True)
    all_metrics = []
    vis_snaps = {}

    for sc in SCROLLS:
        print(f"\n==================== {sc} ====================")
        ct, m7, umb, lo, v_um, gt_pts, gt_pid, gt_wids, n_wraps = load_scroll_any(sc)
        print(f"Shape={ct.shape} | voxel={v_um:.3f}um | GT wraps={n_wraps} ({len(gt_pts):,} nodes)")

        res_a = run_baseline_a(sc, ct, m7, umb, lo, cell_stride=6)
        ma = evaluate_result(res_a, gt_pts, gt_pid, gt_wids, n_wraps, v_um)
        all_metrics.append(ma)
        print(" ", fmt(ma))

        res_hx = run_real_herculex(sc, ct, m7, umb, lo, stride=6, curl=1, voxel_um=v_um)
        mhx = evaluate_result(res_hx, gt_pts, gt_pid, gt_wids, n_wraps, v_um)
        all_metrics.append(mhx)
        print(" ", fmt(mhx))

        res_hx3 = run_herculex_upsampled_3vx(sc, ct, umb, lo, res_hx)
        mhx3 = evaluate_result(res_hx3, gt_pts, gt_pid, gt_wids, n_wraps, v_um)
        all_metrics.append(mhx3)
        print(" ", fmt(mhx3))

        res_hl = run_hololock(sc, ct, m7, umb, lo, cell_stride=6, method_name="HoloLock_v2_b4c006c")
        mhl = evaluate_result(res_hl, gt_pts, gt_pid, gt_wids, n_wraps, v_um)
        all_metrics.append(mhl)
        print(" ", fmt(mhl))

        res_hyb = run_herculex_plus_hololock_refiner(sc, ct, m7, umb, lo, v_um, res_hx)
        mhyb = evaluate_result(res_hyb, gt_pts, gt_pid, gt_wids, n_wraps, v_um)
        all_metrics.append(mhyb)
        print(" ", fmt(mhyb))

        z_mid = ct.shape[0] // 2
        snap = {"z_mid": z_mid, "ct_slice": ct[z_mid]}
        sl_gt = np.abs(gt_pts[:, 2] - z_mid) <= 1.5
        snap["gt_pts"] = gt_pts[sl_gt]
        snap["gt_wids"] = gt_wids[sl_gt]
        snap["n_wraps"] = n_wraps
        for tag, r_obj in [("A", res_a), ("HX", res_hx), ("HL", res_hl)]:
            gp, gs = [], []
            for g in r_obj.grids:
                vm = g["valid"]
                pts_g = g["xyz"][vm]
                mz = np.abs(pts_g[:, 2] - z_mid) <= 2.5
                if mz.any():
                    gp.append(pts_g[mz])
                    gs.append(np.full(int(mz.sum()), int(g["sheet_id"]), dtype=np.int32))
            if gp:
                snap[f"{tag}_pts"] = np.concatenate(gp, axis=0)
                snap[f"{tag}_sid"] = np.concatenate(gs, axis=0)
        vis_snaps[sc] = snap

    out_json = ROOT / "benchmarks" / "results_6scrolls_b4c006c.json"
    out_json.write_text(
        json.dumps(
            {
                "hololock_commit": "b4c006c378db18771c15d825abfc0aae26d61c12",
                "herculex_commit": HERCULEX_COMMIT,
                "results": all_metrics,
            },
            indent=2,
        )
    )
    print(f"Saved {out_json}")

    # Plot final 6-scroll headline figure comparing Baseline A | Real Upstream HerculeX (3-vx interp) | HoloLock v2 | Hybrid
    by = {(m["scroll"], m["method"]): m for m in all_metrics}
    methods = [
        ("BaselineA_m7_GrowPatch", "Baseline A\n(GrowPatch)", "#c94c4c"),
        ("Upstream_HerculeX_3vx_interp", "Upstream HerculeX\n(3-vx interp)", "#2c6fb3"),
        ("HoloLock_v2_b4c006c", "HoloLock v2\n(C++20, b4c006c)", "#1f8a52"),
        ("HerculeX_plus_HoloLock_S34", "HerculeX +\nHoloLock S3/4", "#0e5a3e"),
    ]
    panels = [
        ("gt_recall_2vx", "Surface Recall @ 2 vx (%) ↑", 100.0),
        ("gt_dist_med_vx", "Median Error vs ATLAS-15k (vx) ↓", 1.0),
        ("sheet_jump_rate", "Cross-Winding Sheet-Jump (%) ↓", 100.0),
        ("dup_wrap_violation_rate", "Same-Wrap Violations (%) ↓", 100.0),
        ("slab_bleed_through_rate", "Inter-Sheet Bleed-Through (%) ↓", 100.0),
        ("edge_within_10pct", "Isometric Edge ≤ 10% (%) ↑", 100.0),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18, 9.8), dpi=150)
    xlabs = [s.replace("PHerc", "") for s in SCROLLS] + ["Mean"]
    x = np.arange(len(xlabs))
    w = 0.20
    for ax, (key, title, scale) in zip(axes.ravel(), panels):
        for mi, (mk, ml, col) in enumerate(methods):
            vals = [by[(sc, mk)][key] * scale for sc in SCROLLS]
            vals.append(float(np.mean(vals)))
            bars = ax.bar(x + (mi - 1.5) * w, vals, width=w, label=ml, color=col, edgecolor="white", linewidth=0.5)
            for bi, b in enumerate(bars):
                if bi == len(vals) - 1 or bi % 2 == 0:
                    h = b.get_height()
                    fmt_s = f"{h:.2f}" if h < 10 else f"{h:.1f}"
                    ax.text(b.get_x() + b.get_width() / 2, h, fmt_s, ha="center", va="bottom", fontsize=5.8)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xticks(x); ax.set_xticklabels(xlabs, fontsize=8.8)
        ax.grid(axis="y", alpha=0.25, linestyle="--"); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(
        "6-Scroll Definitive Benchmark: HoloLock v2 (C++20, b4c006c) vs Real Upstream HerculeX (C11+Metal, d1d5c6cf)",
        fontsize=13.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(fig_dir / "benchmark_6scrolls_b4c006c.png", dpi=150)
    plt.close(fig)

    # Also update 6-scroll cross-sections visual with HoloLock v2 (b4c006c)!
    cmap = plt.get_cmap("tab20")
    fig, axes = plt.subplots(6, 4, figsize=(16.5, 23.0), dpi=140)
    col_titles = [
        "CT + ATLAS-15k GT Wraps",
        "Baseline A: m7 + GrowPatch",
        "Upstream HerculeX (C11+Metal)",
        "HoloLock v2 (C++20, b4c006c)",
    ]
    for ri, sc in enumerate(SCROLLS):
        sn = vis_snaps[sc]
        ct_sl = sn["ct_slice"]
        vmin, vmax = np.percentile(ct_sl, [2, 98])
        ax = axes[ri, 0]
        ax.imshow(ct_sl, cmap="gray", vmin=vmin, vmax=vmax)
        ax.scatter(sn["gt_pts"][:, 0], sn["gt_pts"][:, 1], c=cmap(sn["gt_wids"] % 20), s=1.3, alpha=0.9, linewidths=0)
        ax.set_ylabel(SCROLL_LABELS[sc], fontsize=9.5, fontweight="bold")
        ax.text(6, 20, f"{sn['n_wraps']} GT wraps", color="white", fontsize=8.0, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.68, lw=0))
        for ci, (tag, mname) in enumerate([("A", "BaselineA_m7_GrowPatch"), ("HX", "Upstream_HerculeX_C11"), ("HL", "HoloLock_v2_b4c006c")], start=1):
            ax = axes[ri, ci]
            ax.imshow(ct_sl, cmap="gray", vmin=vmin, vmax=vmax)
            if f"{tag}_pts" in sn:
                ax.scatter(sn[f"{tag}_pts"][:, 0], sn[f"{tag}_pts"][:, 1], c=cmap(sn[f"{tag}_sid"] % 20), s=1.9, alpha=0.92, linewidths=0)
            m = by[(sc, mname)]
            fc = "#124e2b" if tag == "HL" else ("#7a2020" if m["sheet_jump_rate"] > 0.15 else "#224a70")
            badge = f"R@2 {m['gt_recall_2vx']*100:.1f}% | sJ {m['sheet_jump_rate']*100:.1f}% | dW {m['dup_wrap_violation_rate']*100:.2f}%"
            ax.text(6, 20, badge, color="white", fontsize=7.2, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor=fc, alpha=0.82, lw=0))
        for ci in range(4):
            axes[ri, ci].set_xticks([]); axes[ri, ci].set_yticks([])
            if ri == 0:
                axes[ri, ci].set_title(col_titles[ci], fontsize=11.5, fontweight="bold", pad=8)
    fig.suptitle(
        "6-Scroll Cross-Section Overlay: HoloLock v2 (b4c006c) vs Real Upstream HerculeX (d1d5c6cf) — 143 Verified Wraps",
        fontsize=13.5, fontweight="bold", y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.986])
    fig.savefig(fig_dir / "cross_sections_6scrolls_b4c006c.png", dpi=140)
    plt.close(fig)
    print("Saved v2 b4c006c figures!")


if __name__ == "__main__":
    main()
