"""Generate publication-grade side-by-side comparison visuals for Vesuvius Progress Prizes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCROLLS = ["PHerc0125", "PHerc0800", "PHerc1203", "PHerc0358"]
SCROLL_LABELS = {
    "PHerc0125": "PHerc0125 (9.36 µm, r≈586 vx)",
    "PHerc0800": "PHerc0800 (8.64 µm, r≈997 vx)",
    "PHerc1203": "PHerc1203 (9.36 µm, r≈455 vx)",
    "PHerc0358": "PHerc0358 (9.36 µm, r≈2368 vx)",
}


def make_cross_sections(metrics_by: dict, results_dir: Path) -> None:
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from eval.metrics import cluster_gt_patches_into_wraps

    fig, axes = plt.subplots(4, 4, figsize=(17.5, 16.5), dpi=150)
    cmap = plt.get_cmap("tab20")
    col_titles = [
        "CT + ATLAS-15k GT Wraps",
        "Baseline A: m7 + GrowPatch",
        "Baseline B: HerculeX-style",
        "HoloLock (Ours)",
    ]

    for r, sc in enumerate(SCROLLS):
        d = np.load(ROOT / "data" / "cache" / f"{sc}.npz")
        ct = d["ct"]
        z_mid = ct.shape[0] // 2
        vmin, vmax = np.percentile(ct, [2, 98])
        gt = np.load(ROOT / "data" / "cache" / f"{sc}_gt.npz", allow_pickle=True)
        pts, pid, np_ = gt["points"], gt["patch_idx"], int(gt["num_patches"])
        wids, n_wraps = cluster_gt_patches_into_wraps(pts, pid, np_)
        sl_gt = np.abs(pts[:, 2] - z_mid) <= 1.5

        vis = np.load(results_dir / "vis_cache" / f"{sc}_vis.npz")

        ax = axes[r, 0]
        ax.imshow(ct[z_mid], cmap="gray", vmin=vmin, vmax=vmax)
        ax.scatter(pts[sl_gt, 0], pts[sl_gt, 1], c=cmap(wids[sl_gt] % 20), s=1.4, alpha=0.9, linewidths=0)
        ax.set_ylabel(SCROLL_LABELS[sc], fontsize=10, fontweight="bold")
        ax.text(
            6, 20, f"{n_wraps} GT wraps", color="white", fontsize=8.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="black", alpha=0.65, lw=0),
        )

        for c, (tag, mname) in enumerate(
            [
                ("A", "BaselineA_m7_GrowPatch"),
                ("B", "BaselineB_HerculeX_ReweightedMinCut"),
                ("HoloLock", "HoloLock"),
            ],
            start=1,
        ):
            ax = axes[r, c]
            ax.imshow(ct[z_mid], cmap="gray", vmin=vmin, vmax=vmax)
            key_g = f"{tag}_gpts"
            if key_g in vis:
                gp = vis[key_g]
                gs = vis[f"{tag}_gsids"]
                ax.scatter(gp[:, 0], gp[:, 1], c=cmap(gs % 20), s=2.2, alpha=0.92, linewidths=0)
            elif f"{tag}_pos" in vis:
                sp = vis[f"{tag}_pos"]
                ss = vis[f"{tag}_sid"]
                ax.scatter(sp[:, 0], sp[:, 1], c=cmap(ss % 20), s=2.2, alpha=0.92, linewidths=0)

            m = metrics_by.get((sc, mname))
            if m:
                badge = (
                    f"sJump {m['sheet_jump_rate']*100:.1f}% | "
                    f"R@2 {m['gt_recall_2vx']*100:.1f}% | "
                    f"jfA {m['jump_free_area_cm2']:.2f} cm²"
                )
                fc = "#124e2b" if tag == "HoloLock" else ("#7a2020" if m["sheet_jump_rate"] > 0.15 else "#333333")
                ax.text(
                    6, 20, badge, color="white", fontsize=7.6, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor=fc, alpha=0.80, lw=0),
                )

        for c in range(4):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=12, fontweight="bold", pad=8)

    fig.suptitle(
        "Cross-Section Sheet Tracing Comparison Across 4 Herculaneum Scrolls (XY slice z=96, color = traced sheet ID)",
        fontsize=14, fontweight="bold", y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out = ROOT / "docs" / "figures" / "cross_sections_4scrolls.png"
    plt.savefig(out, dpi=110)
    plt.close(fig)
    print(f"Saved {out}")


def make_flattened_strips(metrics_by: dict, results_dir: Path) -> None:
    fig, axes = plt.subplots(4, 3, figsize=(14.5, 13.5), dpi=150)
    col_titles = [
        "Baseline A: m7 + GrowPatch (Fixed Slab)",
        "Baseline B: HerculeX-style (Fixed Slab)",
        "HoloLock (Ours, Voronoi-Clamped Slab)",
    ]
    for r, sc in enumerate(SCROLLS):
        vis = np.load(results_dir / "vis_cache" / f"{sc}_vis.npz")
        for c, (tag, mname) in enumerate(
            [
                ("A", "BaselineA_m7_GrowPatch"),
                ("B", "BaselineB_HerculeX_ReweightedMinCut"),
                ("HoloLock", "HoloLock"),
            ]
        ):
            ax = axes[r, c]
            sk = f"{tag}_strip"
            if sk in vis:
                strip = vis[sk]
                valid = vis[f"{tag}_strip_valid"].astype(bool)
                if valid.any():
                    lo, hi = np.percentile(strip[valid], [2, 98])
                    disp = np.clip((strip - lo) / max(1e-3, hi - lo), 0.0, 1.0)
                    disp[~valid] = 0.08
                    ax.imshow(disp, cmap="gray", vmin=0.0, vmax=1.0, aspect="auto")
                    meta = vis[f"{tag}_strip_meta"]
                    m = metrics_by.get((sc, mname))
                    if m:
                        txt = (
                            f"fCoh {m['fiber_coherence']:.3f} | "
                            f"bleed {m['slab_bleed_through_rate']*100:.1f}% | "
                            f"sheet #{int(meta[0])} (w={int(meta[1]):+d})"
                        )
                        fc = "#124e2b" if tag == "HoloLock" else "#2b2b2b"
                        ax.text(
                            4, 4, txt, color="white", fontsize=7.6, va="top", fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.22", facecolor=fc, alpha=0.80, lw=0),
                        )
            else:
                ax.text(0.5, 0.5, "No strip", ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[c], fontsize=10.5, fontweight="bold", pad=8)
            if c == 0:
                ax.set_ylabel(sc, fontsize=10.5, fontweight="bold")

    fig.suptitle(
        "Flattened Recto CT Strips (Largest Sheet per Method): Papyrus Fiber Contrast & Bleed-Through Control",
        fontsize=13.5, fontweight="bold", y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.982])
    out = ROOT / "docs" / "figures" / "flattened_strips_4scrolls.png"
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def make_summary_bars(all_metrics: list[dict]) -> None:
    metrics_by = {(m["scroll"], m["method"]): m for m in all_metrics}
    methods = [
        ("BaselineA_m7_GrowPatch", "Baseline A\n(GrowPatch)", "#c94c4c"),
        ("BaselineB_HerculeX_ReweightedMinCut", "Baseline B\n(HerculeX-style)", "#d9822b"),
        ("HoloLock", "HoloLock\n(Ours)", "#1f8a52"),
    ]
    panels = [
        ("sheet_jump_rate", "Cross-Winding Sheet-Jump Rate (%) ↓", 100.0),
        ("dup_wrap_violation_rate", "Same-Wrap Radial Violation (%) ↓", 100.0),
        ("gt_recall_2vx", "Surface Recall @ 2 vx (%) ↑", 100.0),
        ("jump_free_area_cm2", "Jump-Free Sheet Area (cm²) ↑", 1.0),
        ("slab_bleed_through_rate", "Slab Bleed-Through Rate (%) ↓", 100.0),
        ("fiber_coherence", "Flattened Fiber Coherence ↑", 1.0),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.2), dpi=150)
    x_labels = SCROLLS + ["Mean"]
    x = np.arange(len(x_labels))
    w = 0.25

    for ax, (key, title, scale) in zip(axes.ravel(), panels):
        for mi, (mkey, mlabel, color) in enumerate(methods):
            vals = [metrics_by[(sc, mkey)][key] * scale for sc in SCROLLS]
            vals.append(float(np.mean(vals)))
            bars = ax.bar(x + (mi - 1) * w, vals, width=w, label=mlabel, color=color, edgecolor="white", linewidth=0.6)
            for b in bars:
                h = b.get_height()
                fmt = f"{h:.2f}" if scale == 1.0 and h < 1.0 else (f"{h:.1f}" if h >= 10 else f"{h:.2f}")
                ax.text(b.get_x() + b.get_width() / 2, h, fmt, ha="center", va="bottom", fontsize=6.4, rotation=0)
        ax.margins(y=0.14)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=9)
        ax.grid(axis="y", alpha=0.28, linestyle="--")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(
        "Multi-Scroll Quantitative Benchmark Against Human-Verified ATLAS-15k Ground Truth (4 Scrolls, 91 Wraps)",
        fontsize=13.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    out = ROOT / "docs" / "figures" / "benchmark_summary.png"
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def make_ablation_chart(all_metrics: list[dict]) -> None:
    metrics_by = {(m["scroll"], m["method"]): m for m in all_metrics}
    variants = [
        ("HoloLock", "Full HoloLock", "#1f8a52"),
        ("Abl_no_Stitching", "w/o Stitches", "#11778a"),
        ("Abl_no_PrecisionCuts", "w/o Precision Cuts", "#31638b"),
        ("Abl_no_SupportFloor", "w/o Support Floor", "#2c7bba"),
        ("Abl_step_3vx", "3 vx Step", "#945274"),
        ("Abl_no_ChartPartition", "w/o Chart\nPartition", "#20639b"),
        ("Abl_no_CT_refine", "w/o CT Peak\nRefinement", "#985db2"),
        ("Abl_no_CT_enhance", "w/o CT Hessian\nEnhance", "#5b8fa8"),
        ("Abl_no_JunctionGate", "w/o Junction\nRisk Gate", "#8b6fa8"),
        ("Abl_no_HodgeHolonomy", "w/o Hodge+Cycle\nHolonomy", "#c95b4c"),
        ("Abl_no_CoupledOpt", "w/o Coupled\nBarrier Opt", "#d9922b"),
        ("Abl_no_AdaptiveSlab", "w/o Adaptive\nVoronoi Slab", "#7f8c8d"),
    ]
    present = [(k, lbl, c) for k, lbl, c in variants if (SCROLLS[0], k) in metrics_by]
    if len(present) < 3:
        return

    fig, axes = plt.subplots(1, 4, figsize=(23, 6.1), dpi=150)
    panels = [
        ("sheet_jump_rate", "Sheet-Jump Rate (%) ↓", 100.0),
        ("gt_recall_2vx", "GT Recall @ 2 vx (%) ↑", 100.0),
        ("jump_free_area_cm2", "Jump-Free Area (cm²) ↑", 1.0),
        ("slab_bleed_through_rate", "Bleed-Through Rate (%) ↓", 100.0),
    ]
    x = np.arange(len(present))
    for ax, (key, title, scale) in zip(axes, panels):
        means = [np.mean([metrics_by[(sc, k)][key] * scale for sc in SCROLLS]) for k, _, _ in present]
        colors = [c for _, _, c in present]
        bars = ax.bar(x, means, color=colors, edgecolor="white", linewidth=0.7)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in present], fontsize=7.3, rotation=55, ha="right")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.28, linestyle="--")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Component Ablation Study — Mean Across All 4 Herculaneum Scrolls", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = ROOT / "docs" / "figures" / "ablation_chart.png"
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=ROOT / "benchmarks")
    args = parser.parse_args()
    results_path = args.results_dir / "results.json"
    all_metrics = json.loads(results_path.read_text())
    metrics_by = {(m["scroll"], m["method"]): m for m in all_metrics}
    (ROOT / "docs" / "figures").mkdir(parents=True, exist_ok=True)
    make_cross_sections(metrics_by, args.results_dir)
    make_flattened_strips(metrics_by, args.results_dir)
    make_summary_bars(all_metrics)
    make_ablation_chart(all_metrics)


if __name__ == "__main__":
    main()
