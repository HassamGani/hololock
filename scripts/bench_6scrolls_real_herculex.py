"""Phase-2 6-Scroll Benchmark: Baseline A vs Real Upstream HerculeX (C11+Metal) vs HoloLock vs Hybrid.

Evaluates 6 diverse Herculaneum scrolls (140+ human-verified ATLAS-15k physical wraps, strictly
3DINK_PRIZE_ALLOWED == True):
  - Local cache: PHerc0125, PHerc0800, PHerc1203, PHerc0358
  - Google Drive cache: PHerc1545, PHerc1447
Also exports ScrollPrize/villa spiral-fitting compatibility bundles and verifies tifxyz dirs.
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
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from baselines.baseline_a_growpatch import run_baseline_a
from eval.metrics import SheetResult, cluster_gt_patches_into_wraps, evaluate_result
from hololock.pipeline import run_hololock
from hololock.stage1_crest import compute_stage1_features
from hololock.stage3_mesh import optimize_coupled_sheets
from hololock.stage4_render import render_sheets
from ink_eval.herculex_runner import HERCULEX_COMMIT, run_real_herculex
from villa_compat.exporter import export_spiral_fitting_bundle, verify_with_villa_rules

DRIVE_DATA = Path("/Users/hassamgani/Library/CloudStorage/GoogleDrive-hassamgani880@gmail.com/My Drive/Comp0/vesuvius-dec-2026/data")
DRIVE_OUT = Path("/Users/hassamgani/Library/CloudStorage/GoogleDrive-hassamgani880@gmail.com/My Drive/Comp0/vesuvius-dec-2026/outputs")
SCROLLS = ["PHerc0125", "PHerc0800", "PHerc1203", "PHerc0358", "PHerc1545", "PHerc1447"]
SCROLL_LABELS = {
    "PHerc0125": "PHerc0125\n(9.36µm, r≈586)",
    "PHerc0800": "PHerc0800\n(8.64µm, r≈997)",
    "PHerc1203": "PHerc1203\n(9.36µm, r≈455)",
    "PHerc0358": "PHerc0358\n(9.36µm, r≈2368)",
    "PHerc1545": "PHerc1545\n(9.36µm, r≈758)",
    "PHerc1447": "PHerc1447\n(8.64µm, r≈1284)",
}


def load_scroll_any(name: str):
    local_dir = ROOT / "data" / "cache"
    base = local_dir if (local_dir / f"{name}.npz").exists() else DRIVE_DATA
    d = np.load(base / f"{name}.npz")
    ct, m7 = d["ct"], d["m7"]
    meta = json.loads((base / f"{name}_meta.json").read_text())
    umb = np.array(meta["umbilicus_data"]["local_xy_at_z"], dtype=np.float64)
    lo = np.array(meta["lo_xyz"], dtype=np.float32)
    gt = np.load(base / f"{name}_gt.npz", allow_pickle=True)
    gt_pts = gt["points"]
    gt_pid = gt["patch_idx"]
    n_p = int(gt["num_patches"])
    gt_wids, n_wraps = cluster_gt_patches_into_wraps(gt_pts, gt_pid, n_p)
    return ct, m7, umb, lo, float(meta["voxel_um"]), gt_pts, gt_pid, gt_wids, n_wraps


def run_herculex_upsampled_3vx(
    scroll: str, ct: np.ndarray, umb: np.ndarray, lo: np.ndarray, hx_res: SheetResult
) -> SheetResult:
    """Zero-confound control: exact bilinear upsample of Upstream HerculeX pieces from 6-vx to 3-vx (NO CT snap, NO Voronoi clamp)."""
    from scipy.ndimage import map_coordinates

    up_grids = []
    for g in hx_res.grids:
        xyz, val = g["xyz"], g["valid"]
        H, W = val.shape
        if H < 2 or W < 2 or int(val.sum()) < 4:
            continue
        # Double grid resolution only where all 4 parent corners are valid
        nh, nw = (H - 1) * 2 + 1, (W - 1) * 2 + 1
        rr, cc = np.meshgrid(np.linspace(0, H - 1, nh), np.linspace(0, W - 1, nw), indexing="ij")
        v_f = val.astype(np.float32)
        v_up = map_coordinates(v_f, [rr, cc], order=1, mode="constant", cval=0.0) >= 0.999
        if int(v_up.sum()) < 4:
            continue
        xyz_up = np.full((nh, nw, 3), -1.0, dtype=np.float32)
        for c_i in range(3):
            # Safe bilinear over valid corners (masked out by v_up)
            xyz_up[..., c_i] = np.where(v_up, map_coordinates(xyz[..., c_i], [rr, cc], order=1, mode="nearest"), -1.0)
        # Recompute unit normal oriented outward
        du = np.zeros_like(xyz_up); dv = np.zeros_like(xyz_up)
        du[:, 1:-1] = xyz_up[:, 2:] - xyz_up[:, :-2]; du[:, 0] = xyz_up[:, 1] - xyz_up[:, 0]; du[:, -1] = xyz_up[:, -1] - xyz_up[:, -2]
        dv[1:-1, :] = xyz_up[2:, :] - xyz_up[:-2, :]; dv[0, :] = xyz_up[1, :] - xyz_up[0, :]; dv[-1, :] = xyz_up[-1, :] - xyz_up[-2, :]
        cr = np.cross(du, dv)
        cl = np.linalg.norm(cr, axis=-1, keepdims=True) + 1e-9
        n_up = np.where(v_up[..., None], cr / cl, 0.0).astype(np.float32)
        Z = ct.shape[0]
        iz = np.clip(np.rint(xyz_up[..., 2]).astype(np.int32), 0, Z - 1)
        dot = n_up[..., 0] * (xyz_up[..., 0] - (umb[iz, 0] - lo[0])) + n_up[..., 1] * (xyz_up[..., 1] - (umb[iz, 1] - lo[1]))
        n_up[dot < 0] = -n_up[dot < 0]
        up_grids.append({"xyz": xyz_up, "nrm": n_up, "valid": v_up, "step_vx": g["step_vx"] * 0.5, "sheet_id": g["sheet_id"], "winding": g["winding"]})
    up_grids = render_sheets(ct, up_grids, adaptive_clamp=False, half_slab_vx=5.0)
    return SheetResult(
        method="Upstream_HerculeX_3vx_interp",
        scroll=scroll,
        pos=hx_res.pos,
        normal=hx_res.normal,
        sheet_id=hx_res.sheet_id,
        winding=hx_res.winding,
        edge_u=hx_res.edge_u,
        edge_v=hx_res.edge_v,
        edge_k=hx_res.edge_k,
        edge_kind=hx_res.edge_kind,
        grids=up_grids,
        runtime_s=hx_res.runtime_s,
        diagnostics={"herculex_commit": HERCULEX_COMMIT, "num_pieces": len(up_grids)},
    )


def run_herculex_plus_hololock_refiner(
    scroll: str, ct: np.ndarray, m7: np.ndarray, umb: np.ndarray, lo: np.ndarray, v_um: float, hx_res: SheetResult
) -> SheetResult:
    """Drop-in hybrid: Upstream HerculeX C11+Metal topology + HoloLock Stage-1/3/4 CT snap, barrier & Voronoi clamp."""
    import time

    t0 = time.perf_counter()
    feat = compute_stage1_features(ct, m7, umb, lo, use_ct_enhance=True, use_junction_gate=False, use_mps=True)
    surfels = {"pos": hx_res.pos, "normal": hx_res.normal}
    grids = optimize_coupled_sheets(
        surfels, hx_res.sheet_id, hx_res.winding, feat, step_vx=3.0, use_coupled_opt=True, d_min_vx=4.5, use_mps=True
    )
    grids = render_sheets(ct, grids, adaptive_clamp=True, half_slab_vx=5.0)
    dt = hx_res.runtime_s + (time.perf_counter() - t0)
    return SheetResult(
        method="HerculeX_plus_HoloLock_S34",
        scroll=scroll,
        pos=hx_res.pos,
        normal=hx_res.normal,
        sheet_id=hx_res.sheet_id,
        winding=hx_res.winding,
        edge_u=hx_res.edge_u,
        edge_v=hx_res.edge_v,
        edge_k=hx_res.edge_k,
        edge_kind=hx_res.edge_kind,
        grids=grids,
        runtime_s=dt,
        diagnostics={"herculex_commit": HERCULEX_COMMIT, "num_sheets": len(grids)},
    )


def fmt(m: dict) -> str:
    return (
        f"{m['method']:28s} | med={m['gt_dist_med_vx']:4.2f}vx | R@2={m['gt_recall_2vx']*100:5.1f}% | "
        f"R@4={m['gt_recall_4vx']*100:5.1f}% | sJ={m['sheet_jump_rate']*100:5.2f}% | "
        f"dupW={m['dup_wrap_violation_rate']*100:5.2f}% | jfA={m['jump_free_area_cm2']:4.2f}cm2 | "
        f"pcs={m['num_sheets']:3d} | iso10={m['edge_within_10pct']*100:5.1f}% | "
        f"fCoh={m['fiber_coherence']:.3f} | bleed={m['slab_bleed_through_rate']*100:4.2f}% | t={m['runtime_s']:5.2f}s"
    )


def main() -> None:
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

        res_hl = run_hololock(sc, ct, m7, umb, lo, cell_stride=6)
        mhl = evaluate_result(res_hl, gt_pts, gt_pid, gt_wids, n_wraps, v_um)
        all_metrics.append(mhl)
        print(" ", fmt(mhl))

        res_hyb = run_herculex_plus_hololock_refiner(sc, ct, m7, umb, lo, v_um, res_hx)
        mhyb = evaluate_result(res_hyb, gt_pts, gt_pid, gt_wids, n_wraps, v_um)
        all_metrics.append(mhyb)
        print(" ", fmt(mhyb))

        # Export ScrollPrize/villa spiral-fitting compatibility bundle for HoloLock on Drive
        villa_out = DRIVE_OUT / "villa_compat" / sc
        bundle_info = export_spiral_fitting_bundle(res_hl, lo, villa_out)
        print(f"  [villa_compat] {bundle_info['num_tracks']} tracks, {bundle_info['num_rel_pairs']} rel_pairs, clean_sheets={bundle_info['wrap_check']['clean_sheets_lt_5pct']}/{bundle_info['wrap_check']['audited_sheets']}")

        z_mid = ct.shape[0] // 2
        snap = {"z_mid": z_mid, "ct_slice": ct[z_mid]}
        sl_gt = np.abs(gt_pts[:, 2] - z_mid) <= 1.5
        snap["gt_pts"] = gt_pts[sl_gt]
        snap["gt_wids"] = gt_wids[sl_gt]
        snap["n_wraps"] = n_wraps
        for tag, r_obj in [("A", res_a), ("HX", res_hx), ("HL", res_hl), ("HYB", res_hyb)]:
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

    # Verify exported Phase-1 tifxyz directories against villa rules
    villa_audits = {}
    tif_root = ROOT / "outputs" / "tifxyz"
    for sc in ["PHerc0125", "PHerc0800", "PHerc1203", "PHerc0358"]:
        sc_dir = tif_root / sc
        if sc_dir.exists():
            dirs = sorted(d for d in sc_dir.iterdir() if (d / "meta.json").exists())
            ok = sum(1 for d in dirs if verify_with_villa_rules(d)["ok"])
            villa_audits[sc] = f"{ok}/{len(dirs)}"
    print("\n[VC3D/villa tifxyz audit]:", villa_audits)

    out_json = ROOT / "benchmarks" / "results_6scrolls_v2.json"
    out_json.write_text(json.dumps({"herculex_commit": HERCULEX_COMMIT, "villa_audits": villa_audits, "results": all_metrics}, indent=2))
    print(f"Saved {out_json}")

    # ---- Figure 1: 6-Scroll Cross-Sections (CT+GT | Baseline A | REAL Upstream HerculeX | HoloLock | Hybrid) ----
    by = {(m["scroll"], m["method"]): m for m in all_metrics}
    cmap = plt.get_cmap("tab20")
    fig, axes = plt.subplots(6, 4, figsize=(16.5, 23.0), dpi=140)
    col_titles = [
        "CT + ATLAS-15k GT Wraps",
        "Baseline A: m7 + GrowPatch",
        "Upstream HerculeX (C11+Metal)",
        "HoloLock (Ours, Standalone)",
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

        for ci, (tag, mname) in enumerate([("A", "BaselineA_m7_GrowPatch"), ("HX", "Upstream_HerculeX_C11"), ("HL", "HoloLock")], start=1):
            ax = axes[ri, ci]
            ax.imshow(ct_sl, cmap="gray", vmin=vmin, vmax=vmax)
            if f"{tag}_pts" in sn:
                ax.scatter(sn[f"{tag}_pts"][:, 0], sn[f"{tag}_pts"][:, 1], c=cmap(sn[f"{tag}_sid"] % 20), s=1.9, alpha=0.92, linewidths=0)
            m = by[(sc, mname)]
            fc = "#124e2b" if tag == "HL" else ("#7a2020" if m["sheet_jump_rate"] > 0.15 else "#224a70")
            badge = f"R@2 {m['gt_recall_2vx']*100:.1f}% | sJ {m['sheet_jump_rate']*100:.1f}% | bl {m['slab_bleed_through_rate']*100:.1f}%"
            ax.text(6, 20, badge, color="white", fontsize=7.3, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor=fc, alpha=0.82, lw=0))
        for ci in range(4):
            axes[ri, ci].set_xticks([]); axes[ri, ci].set_yticks([])
            if ri == 0:
                axes[ri, ci].set_title(col_titles[ci], fontsize=11.5, fontweight="bold", pad=8)

    fig.suptitle(
        "6-Scroll Cross-Section Benchmark vs REAL Upstream adambetka2/HerculeX (C11+Metal, d1d5c6cf) — 140+ Verified Wraps",
        fontsize=13.5, fontweight="bold", y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.986])
    fig.savefig(fig_dir / "cross_sections_6scrolls_real_herculex.png", dpi=140)
    plt.close(fig)

    # ---- Figure 2: 6-Scroll Summary Bars (A | Upstream HerculeX | HoloLock | HerculeX+HoloLock S3/4) ----
    methods = [
        ("BaselineA_m7_GrowPatch", "Baseline A\n(GrowPatch)", "#c94c4c"),
        ("Upstream_HerculeX_3vx_interp", "Upstream HerculeX\n(3-vx interp)", "#2c6fb3"),
        ("HoloLock", "HoloLock\n(Standalone)", "#1f8a52"),
        ("HerculeX_plus_HoloLock_S34", "HerculeX +\nHoloLock S3/4", "#0e5a3e"),
    ]
    panels = [
        ("gt_recall_2vx", "Surface Recall @ 2 vx (%) ↑", 100.0),
        ("gt_dist_med_vx", "Median Error vs ATLAS-15k (vx) ↓", 1.0),
        ("sheet_jump_rate", "Cross-Winding Sheet-Jump (%) ↓", 100.0),
        ("slab_bleed_through_rate", "Inter-Sheet Slab Bleed-Through (%) ↓", 100.0),
        ("fiber_coherence", "Flattened Fiber Coherence ↑", 1.0),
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
                    fmt_s = f"{h:.2f}" if (scale == 1.0 and h < 1.0) else (f"{h:.1f}" if h >= 10 else f"{h:.2f}")
                    ax.text(b.get_x() + b.get_width() / 2, h, fmt_s, ha="center", va="bottom", fontsize=5.8, rotation=0)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xticks(x); ax.set_xticklabels(xlabs, fontsize=8.8)
        ax.grid(axis="y", alpha=0.25, linestyle="--"); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(
        "6-Scroll Head-to-Head vs Real Upstream HerculeX (C11+Metal) + Drop-in Hybrid (HerculeX + HoloLock Stages 3–4)",
        fontsize=13.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(fig_dir / "benchmark_6scrolls_summary.png", dpi=150)
    plt.close(fig)
    print(f"Saved figures to {fig_dir}")


if __name__ == "__main__":
    main()
