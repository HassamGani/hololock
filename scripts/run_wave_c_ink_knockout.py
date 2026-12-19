"""Wave C Knockout: Zero-Training CT Recto-Face Snapping + Isotropic Voronoi-Clamped Reader-V3
across TWO unseen inked Herculaneum scrolls (`PHerc1447 w058` & `PHerc0841 w00`).

Strictly zero overlap with Reader-V3 training scrolls ({0139, 1667, Paris4, 0814, 0009B, 0343P, 0500P2, 0172})
and strictly prize-allowed regions. Also re-renders the polished 4-column `multislab_stitch_showcase.png`.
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
import tifffile
from matplotlib.patches import Rectangle
from scipy.ndimage import map_coordinates

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

ROOT = Path(__file__).resolve().parents[1]
_env_src = os.environ.get("HOLOLOCK_SRC")
if _env_src:
    sys.path.insert(0, _env_src)
else:
    sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from hololock.pipeline import run_hololock
from ink_eval.herculex_runner import HERCULEX_COMMIT, run_real_herculex
from ink_eval.reader_v3 import infer_reader_v3, load_reader_v3
from ink_eval.recto_snap import sample_17_layer_isotropic_voronoi
from stitch.multi_slab import stitch_multislab

DRIVE = Path("/Users/hassamgani/Library/CloudStorage/GoogleDrive-hassamgani880@gmail.com/My Drive/Comp0/vesuvius-dec-2026")
DRIVE_DATA = DRIVE / "data"
DRIVE_OUT = DRIVE / "outputs"
MODEL_PATH = DRIVE / "models" / "reader-v3.pth"


def compute_ink_metrics(pred: np.ndarray, ref: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    m = valid & np.isfinite(pred) & np.isfinite(ref)
    if int(m.sum()) < 100:
        return {"corr": 0.0, "cnr": 0.0, "roc_auc": 0.5, "dice_top15": 0.0, "false_ink_bg": 0.0}
    p = pred[m].astype(np.float64)
    r = ref[m].astype(np.float64)
    p0, r0 = p - p.mean(), r - r.mean()
    corr = float(np.sum(p0 * r0) / (np.sqrt(np.sum(p0 * p0) * np.sum(r0 * r0)) + 1e-9))

    thr_hi = float(np.percentile(r, 88))
    thr_lo = float(np.percentile(r, 40))
    fg, bg = r >= thr_hi, r <= thr_lo
    cnr = float((p[fg].mean() - p[bg].mean()) / (p[bg].std() + 1e-6)) if (fg.any() and bg.any()) else 0.0
    false_ink = float((p[bg] >= 0.5).mean()) if bg.any() else 0.0

    p_bin = p >= float(np.percentile(p, 85))
    r_bin = r >= float(np.percentile(r, 85))
    dice = float(2.0 * (p_bin & r_bin).sum() / max(1, p_bin.sum() + r_bin.sum()))

    if fg.sum() > 0 and bg.sum() > 0:
        scores = np.concatenate([p[fg], p[bg]])
        order = np.argsort(scores)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
        r_fg = ranks[: fg.sum()].sum()
        n1, n0 = float(fg.sum()), float(bg.sum())
        auc = float((r_fg - n1 * (n1 + 1.0) / 2.0) / (n1 * n0))
    else:
        auc = 0.5
    return {
        "corr": round(corr, 4),
        "cnr": round(cnr, 3),
        "roc_auc": round(auc, 4),
        "dice_top15": round(dice, 4),
        "false_ink_bg": round(false_ink, 4),
    }


def make_knockout_figure(
    out_path: Path,
    title: str,
    ct_face: np.ndarray,
    ink_ref: np.ndarray,
    ink_hx: np.ndarray,
    ink_hl_nosnap: np.ndarray,
    ink_hl_snap: np.ndarray,
    metrics: dict,
    valid: np.ndarray,
    extra_ak: np.ndarray | None = None,
    ak_label: str = "2.4 µm Answer Key",
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 10.8), dpi=150)

    def _disp(img, vmax=1.0):
        return np.where(valid, np.clip(img, 0.0, vmax), 0.0)

    # Robust contrast stretch for ink visualization (keeps relative brightness honest per panel!)
    def _ink_norm(img):
        vals = img[valid]
        if vals.size == 0:
            return img
        lo, hi = np.percentile(vals, [5, 99.5])
        return np.clip((img - lo) / max(1e-3, hi - lo), 0.0, 1.0)

    # Panel (0,0): CT recto face OR 2.4um answer key if provided
    if extra_ak is not None:
        axes[0, 0].imshow(extra_ak, cmap="magma", vmin=0, vmax=255)
        axes[0, 0].set_title(ak_label, fontsize=11, fontweight="bold", pad=6)
        axes[0, 0].text(8, 16, "Independent 3.9× Finer Scan", color="white", fontsize=7.8, fontweight="bold", va="top",
                        bbox=dict(boxstyle="round,pad=0.22", facecolor="#4a235a", alpha=0.85, lw=0))
    else:
        lo_c, hi_c = np.percentile(ct_face[valid] if valid.any() else ct_face, [2, 98])
        cn = np.clip((ct_face - lo_c) / max(1e-3, hi_c - lo_c), 0.0, 1.0)
        axes[0, 0].imshow(_disp(cn), cmap="gray", vmin=0, vmax=1)
        axes[0, 0].set_title("Official Segment CT Recto Face", fontsize=11, fontweight="bold", pad=6)
    axes[0, 0].set_xticks([]); axes[0, 0].set_yticks([])

    # Find boldest Greek-letter zoom box from reference
    br, bc, bv = 160, 160, -1.0
    zw = 180
    for rr0 in range(0, 512 - zw, 24):
        for cc0 in range(0, 512 - zw, 24):
            cm = valid[rr0 : rr0 + zw, cc0 : cc0 + zw]
            if cm.mean() < 0.78:
                continue
            p_sub = ink_ref[rr0 : rr0 + zw, cc0 : cc0 + zw][cm]
            sc_w = float(np.percentile(p_sub, 95) - np.percentile(p_sub, 20))
            if sc_w > bv:
                bv, br, bc = sc_w, rr0, cc0

    # Panel (0,1): Official Reference -> Reader-V3 (normalized for crisp visual comparison)
    r_n = _ink_norm(ink_ref)
    axes[0, 1].imshow(_disp(r_n), cmap="magma", vmin=0, vmax=1)
    axes[0, 1].add_patch(Rectangle((bc, br), zw, zw, fill=False, edgecolor="lime", lw=1.6, ls="--"))
    axes[0, 1].set_title("Official Mesh → Reader-V3 (Ref)", fontsize=11, fontweight="bold", pad=6)
    axes[0, 1].text(8, 16, "Unseen Scroll, Prize Allowed", color="white", fontsize=7.8, fontweight="bold", va="top",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="#4a235a", alpha=0.85, lw=0))
    axes[0, 1].set_xticks([]); axes[0, 1].set_yticks([])

    # Panel (0,2): Greek letter zoom strip (4-way: Ref | HX | HL-noSnap | HL-RectoSnap!)
    sep = np.ones((zw, 4), dtype=np.float32) * 0.92
    z_ref = r_n[br : br + zw, bc : bc + zw]
    z_hx = _ink_norm(ink_hx)[br : br + zw, bc : bc + zw]
    z_ns = _ink_norm(ink_hl_nosnap)[br : br + zw, bc : bc + zw]
    z_sn = _ink_norm(ink_hl_snap)[br : br + zw, bc : bc + zw]
    quad = np.concatenate([z_ref, sep, z_hx, sep, z_ns, sep, z_sn], axis=1)
    axes[0, 2].imshow(quad, cmap="magma", vmin=0, vmax=1, aspect="auto")
    axes[0, 2].set_title("Zoomed Greek Letters (Contrast-Normalized)", fontsize=10.5, fontweight="bold", pad=6)
    axes[0, 2].set_xticks([zw * 0.5, zw * 1.5 + 4, zw * 2.5 + 8, zw * 3.5 + 12])
    axes[0, 2].set_xticklabels(["Ref", "HerculeX", "HL NoSnap", "HL Snap"], fontsize=8.0, fontweight="bold")
    axes[0, 2].set_yticks([])

    # Bottom row: RAW absolute Reader-V3 probabilities (shared [0, 1] scale or panel badge)
    # Use shared display range derived from ref p99 so brightness differences reflect REAL Reader-V3 confidence!
    vmax_shared = max(0.55, float(np.percentile(ink_ref[valid], 99.5)) if valid.any() else 0.8)
    for ax, img, name, m, fc in [
        (axes[1, 0], ink_hx, "Upstream HerculeX (MLS, Fixed 17-Layer)", metrics["upstream_herculex_fixed"], "#2c6fb3"),
        (axes[1, 1], ink_hl_nosnap, "HoloLock (MLS, No Snap, Voronoi)", metrics["hololock_nosnap_voronoi"], "#4b7b66"),
        (axes[1, 2], ink_hl_snap, "HoloLock (MLS, CT Recto-Snap + Voronoi)", metrics["hololock_rectosnap_voronoi"], "#124e2b"),
    ]:
        ax.imshow(_disp(img, vmax=vmax_shared), cmap="magma", vmin=0, vmax=vmax_shared)
        ax.set_title(name, fontsize=10.5, fontweight="bold", pad=6)
        badge = (
            f"d_med={m['surf_dist_med_vx']:.2f} vx | bleed={m['bleed_frac']*100:.1f}%\n"
            f"r={m['corr']:.3f} | AUC={m['roc_auc']:.3f} | CNR={m['cnr']:.2f} | Dice={m['dice_top15']:.3f}"
        )
        ax.text(8, 16, badge, color="white", fontsize=7.6, fontweight="bold", va="top",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=fc, alpha=0.86, lw=0))
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_multislab_4col(out_path: Path, ct: np.ndarray, st_out: dict) -> None:
    st_report = st_out["report"]
    fig, axes = plt.subplots(
        1, 4, figsize=(19.5, 6.4), dpi=150, gridspec_kw={"width_ratios": [1.15, 1.15, 0.85, 0.95]}
    )
    y_mid = ct.shape[1] // 2
    xz_ct = ct[:, y_mid, :]
    vmin, vmax = np.percentile(xz_ct, [2, 98])
    cmap = plt.get_cmap("tab20")

    ax = axes[0]
    ax.imshow(xz_ct, cmap="gray", vmin=vmin, vmax=vmax, origin="lower", aspect="auto")
    for si, sn in enumerate(st_out["slab_nodes"]):
        ms = np.abs(sn["pos"][:, 1] - y_mid) <= 4.0
        ax.scatter(sn["pos"][ms, 0], sn["pos"][ms, 2], c=cmap((sn["winding"][ms] + si * 7) % 20), s=1.9, alpha=0.88, linewidths=0)
    for za0, za1 in st_report["slabs"][:-1]:
        ax.axhline(za1, color="yellow", ls="--", lw=1.0, alpha=0.85)
    for zb0, zb1 in st_report["slabs"][1:]:
        ax.axhline(zb0, color="cyan", ls="--", lw=1.0, alpha=0.85)
    ax.set_title("BEFORE Stitching: 3 Independent Slabs\n(unreconciled local winding IDs)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("X (voxels)"); ax.set_ylabel("Z (voxels, 768 slices = 6.64 mm)")

    ax = axes[1]
    ax.imshow(xz_ct, cmap="gray", vmin=vmin, vmax=vmax, origin="lower", aspect="auto")
    ms_all = np.abs(st_out["pos"][:, 1] - y_mid) <= 4.0
    ax.scatter(st_out["pos"][ms_all, 0], st_out["pos"][ms_all, 2], c=cmap(st_out["wind"][ms_all] % 20), s=1.9, alpha=0.90, linewidths=0)
    for i in range(len(st_report["slabs"]) - 1):
        mid = 0.5 * (st_report["slabs"][i][1] + st_report["slabs"][i + 1][0])
        ax.axhline(mid, color="lime", ls=":", lw=1.3, alpha=0.88)
    ax.set_title(
        f"AFTER HoloLock Multi-Slab Stitching\n(seam agree {st_report['seam_winding_consistency']*100:.1f}%, {st_report['sheets_spanning_full_height']} full-height)",
        fontsize=10.5, fontweight="bold",
    )
    ax.set_xlabel("X (voxels)"); ax.set_yticks([])

    ax = axes[2]
    seams = [ps["seam"] for ps in st_report["per_seam"]]
    meds = [ps["resid_med_vx"] for ps in st_report["per_seam"]]
    p90s = [ps["resid_p90_vx"] for ps in st_report["per_seam"]]
    xx = np.arange(len(seams))
    ax.bar(xx - 0.18, meds, width=0.34, label="Median (vx)", color="#1f8a52")
    ax.bar(xx + 0.18, p90s, width=0.34, label="P90 (vx)", color="#2c6fb3")
    for xi, (mv, pv) in enumerate(zip(meds, p90s)):
        ax.text(xi - 0.18, mv + 0.05, f"{mv:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.text(xi + 0.18, pv + 0.05, f"{pv:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xx); ax.set_xticklabels(seams, fontsize=10)
    ax.set_ylabel("Seam Alignment Error (voxels)")
    ax.set_ylim(0, max(p90s) * 1.38 if p90s else 4.0)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(axis="y", alpha=0.3, ls="--"); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.set_title("Per-Seam Residuals", fontsize=10.5, fontweight="bold")

    ax_t = axes[3]
    ax_t.axis("off")
    info = (
        f"Scroll: PHerc1447 w058 (8.64 µm)\n"
        f"Volume: 512×512×768\n"
        f"Z Range: [13520, 14288]\n"
        f"Prize Allowed: YES (< 16,198)\n\n"
        f"Stitched Area: {st_report['total_stitched_area_cm2']:.2f} cm²\n"
        f"Largest Sheet: {st_report['largest_stitched_sheet_cm2']:.2f} cm²\n"
        f"Full-Height Sheets: {st_report['sheets_spanning_full_height']}\n"
        f"Seam Links: {st_report['seam_links']}\n"
        f"Seam Consistency: {st_report['seam_winding_consistency']*100:.1f}%\n"
        f"Seam Med Resid: {st_report['seam_resid_med_vx']:.2f} vx ({st_report['seam_resid_med_um']:.1f} µm)\n"
        f"Bad 4-Cycles: {st_report['seam_init_bad_quad']} → {st_report['seam_final_bad_quad']}\n"
        f"Runtime: {st_report['runtime_s']:.1f} s (M4 Max)"
    )
    ax_t.text(
        0.5, 0.5, info, transform=ax_t.transAxes, ha="center", va="center", fontsize=8.8,
        family="monospace", bbox=dict(boxstyle="round,pad=0.6", facecolor="#f4f8f5", edgecolor="#1f8a52", lw=1.2),
    )
    ax_t.set_title("Stitch Metrics", fontsize=10.5, fontweight="bold")

    fig.suptitle(
        "Multi-Slab Overlapping Seam Stitching (3 × 320 Slices, 96-Slice Overlap) — Global Cycle-Consistent Winding",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved polished {out_path}")


def eval_one_scroll_ink(
    name: str,
    model,
    dev,
    ct: np.ndarray,
    m7: np.ndarray,
    umb: np.ndarray,
    lo: np.ndarray,
    voxel_um: float,
    q_xyz: np.ndarray,
    in_roi: np.ndarray,
    ref_sv: np.ndarray,
    ref_center: int,
    hl_pos: np.ndarray,
    hl_nrm: np.ndarray,
    hl_sid: np.ndarray,
    fig_out: Path,
    title: str,
    extra_ak: np.ndarray | None = None,
    ak_label: str = "2.4 µm Answer Key",
) -> dict:
    # Center 17-layer window of official reference surface-volume
    r_lo = max(0, ref_center - 8)
    r_hi = r_lo + 17
    if r_hi > ref_sv.shape[0]:
        r_hi = ref_sv.shape[0]
        r_lo = r_hi - 17
    ref_17 = ref_sv[r_lo:r_hi]
    ink_ref = infer_reader_v3(model, dev, ref_17, tile_size=384, overlap=0.5, both_directions=True)

    # Run REAL upstream HerculeX C11+Metal on the exact same volume
    hx_res = run_real_herculex(name, ct, m7, umb, lo, stride=6, curl=1, voxel_um=voxel_um)
    hx_act = hx_res.sheet_id >= 0

    # Sample exact isotropic 1.0-vx 17-layer stacks:
    # - Keep unmodified baseline `upstream_herculex_fixed` identical to v0.3.1 (no fairing, no dom-sheet, no clamp)
    sv_hx, val_hx, st_hx = sample_17_layer_isotropic_voronoi(
        ct, q_xyz, hx_res.pos[hx_act], hx_res.normal[hx_act], hx_res.sheet_id[hx_act],
        adaptive_clamp=False, recto_snap=False, use_mls=True,
        use_fairing=False, use_dominant_sheet=False,
    )
    sv_ns, val_ns, st_ns = sample_17_layer_isotropic_voronoi(
        ct, q_xyz, hl_pos, hl_nrm, hl_sid,
        adaptive_clamp=True, recto_snap=False, use_mls=True,
        use_fairing=True, use_dominant_sheet=True, alpha=0.49,
    )
    sv_sn, val_sn, st_sn = sample_17_layer_isotropic_voronoi(
        ct, q_xyz, hl_pos, hl_nrm, hl_sid,
        adaptive_clamp=True, recto_snap=True, use_mls=True,
        use_fairing=True, use_dominant_sheet=True, alpha=0.49, snap_smooth_sigma=12.0,
    )
    # Drop-in upgrade: HerculeX + HoloLock fairing/MLS/recto-snap/Voronoi
    sv_hx_sn, val_hx_sn, st_hx_sn = sample_17_layer_isotropic_voronoi(
        ct, q_xyz, hx_res.pos[hx_act], hx_res.normal[hx_act], hx_res.sheet_id[hx_act],
        adaptive_clamp=True, recto_snap=True, use_mls=True,
        use_fairing=False, use_dominant_sheet=True, alpha=0.49, snap_smooth_sigma=12.0,
    )

    common = val_hx & val_ns & val_sn & in_roi
    ink_hx = infer_reader_v3(model, dev, sv_hx, valid_mask=common, tile_size=384, overlap=0.5, both_directions=True)
    ink_ns = infer_reader_v3(model, dev, sv_ns, valid_mask=common, tile_size=384, overlap=0.5, both_directions=True)
    ink_sn = infer_reader_v3(model, dev, sv_sn, valid_mask=common, tile_size=384, overlap=0.5, both_directions=True)
    ink_hx_sn = infer_reader_v3(model, dev, sv_hx_sn, valid_mask=common, tile_size=384, overlap=0.5, both_directions=True)

    m_hx = {**compute_ink_metrics(ink_hx, ink_ref, common), **st_hx}
    m_ns = {**compute_ink_metrics(ink_ns, ink_ref, common), **st_ns}
    m_sn = {**compute_ink_metrics(ink_sn, ink_ref, common), **st_sn}
    m_hx_sn = {**compute_ink_metrics(ink_hx_sn, ink_ref, common), **st_hx_sn}

    # Optional direct correlation vs 2.4um Answer Key (if available)
    ak_stats = {}
    if extra_ak is not None:
        ak_f = extra_ak.astype(np.float32) / 255.0
        ak_stats = {
            "hx_vs_2p4um": compute_ink_metrics(ink_hx, ak_f, common),
            "hl_nosnap_vs_2p4um": compute_ink_metrics(ink_ns, ak_f, common),
            "hl_rectosnap_vs_2p4um": compute_ink_metrics(ink_sn, ak_f, common),
            "hx_rectosnap_vs_2p4um": compute_ink_metrics(ink_hx_sn, ak_f, common),
            "ref_vs_2p4um": compute_ink_metrics(ink_ref, ak_f, common),
        }

    # Single-direction forward (outward->inward, matching ScrollPrize ref_sv) vs reversed (inward->outward) control
    target_rev = (extra_ak.astype(np.float32) / 255.0) if extra_ak is not None else ink_ref
    r_fwd = infer_reader_v3(model, dev, ref_17, valid_mask=common, both_directions=False)
    r_rev = infer_reader_v3(model, dev, ref_17[::-1].copy(), valid_mask=common, both_directions=False)
    # On outward-oriented HoloLock stacks, outward->inward is [::-1] (matches ref_sv index order)
    h_ns_fwd = infer_reader_v3(model, dev, sv_ns[::-1].copy(), valid_mask=common, both_directions=False)
    h_ns_rev = infer_reader_v3(model, dev, sv_ns, valid_mask=common, both_directions=False)
    h_sn_fwd = infer_reader_v3(model, dev, sv_sn[::-1].copy(), valid_mask=common, both_directions=False)
    h_sn_rev = infer_reader_v3(model, dev, sv_sn, valid_mask=common, both_directions=False)

    thr_fg = float(np.percentile(target_rev[common], 88))
    thr_bg = float(np.percentile(target_rev[common], 40))
    fg_m = common & (target_rev >= thr_fg)
    bg_m = common & (target_rev <= thr_bg)

    def _dstats(pred_arr):
        cm = compute_ink_metrics(pred_arr, target_rev, common)
        fg_p = float(pred_arr[fg_m].mean())
        bg_p = float(pred_arr[bg_m].mean())
        return {
            **cm,
            "fg_mean_prob": round(fg_p, 4),
            "bg_mean_prob": round(bg_p, 4),
            "fg_minus_bg": round(fg_p - bg_p, 4),
        }

    mr_f, mr_r = _dstats(r_fwd), _dstats(r_rev)
    mns_f, mns_r = _dstats(h_ns_fwd), _dstats(h_ns_rev)
    msn_f, msn_r = _dstats(h_sn_fwd), _dstats(h_sn_rev)
    rev_report = {
        "scroll": name,
        "target": "2.4um_answer_key" if extra_ak is not None else "ref_dual_dir_reader_v3",
        "ref_true_order": mr_f,
        "ref_reversed_order": mr_r,
        "hololock_nosnap_true_order": mns_f,
        "hololock_nosnap_reversed_order": mns_r,
        "hololock_nosnap_contrast_drop_pct": round(100.0 * (1.0 - mns_r["fg_minus_bg"] / max(1e-6, mns_f["fg_minus_bg"])), 1),
        "hololock_rectosnap_true_order": msn_f,
        "hololock_rectosnap_reversed_order": msn_r,
        "hololock_rectosnap_contrast_drop_pct": round(100.0 * (1.0 - msn_r["fg_minus_bg"] / max(1e-6, msn_f["fg_minus_bg"])), 1),
    }

    report = {
        "scroll": name,
        "projection": "same_sheet_MLS_k12_sigma4.5",
        "common_valid_px": int(common.sum()),
        "common_valid_frac": round(float(common.mean()), 4),
        "upstream_herculex_fixed": m_hx,
        "hololock_nosnap_voronoi": m_ns,
        "hololock_rectosnap_voronoi": m_sn,
        "herculex_rectosnap_voronoi": m_hx_sn,
    }
    if ak_stats:
        report["vs_2p4um_answer_key"] = ak_stats

    make_knockout_figure(
        fig_out, title, ref_sv[ref_center].astype(np.float32),
        ink_ref, ink_hx, ink_ns, ink_sn, report, common,
        extra_ak=extra_ak, ak_label=ak_label,
    )
    print(f"\n[{name}]", json.dumps(report, indent=2))
    print(f"[{name} REVERSAL]", json.dumps(rev_report, indent=2))
    return report, rev_report, (r_fwd, r_rev, h_sn_fwd, h_sn_rev, common)


def main() -> None:
    fig_dir = ROOT / "docs" / "figures_v2"
    fig_dir.mkdir(parents=True, exist_ok=True)
    model, dev = load_reader_v3(MODEL_PATH)
    print(f"Loaded Reader-V3 strictly (508/508) on {dev} | HOLOLOCK_SRC={os.environ.get('HOLOLOCK_SRC', 'local src')}")

    # ---- Scroll 1: PHerc1447 w058 (512x512x768 multi-slab + live Greek letters) ----
    v1 = np.load(DRIVE_DATA / "PHerc1447_w058_768.npz")
    ct1, m71 = v1["ct"], v1["m7"]
    meta1 = json.loads((DRIVE_DATA / "PHerc1447_w058_768_meta.json").read_text())
    umb1 = np.array(meta1["umbilicus_data"]["local_xy_at_z"], dtype=np.float64)
    lo1 = np.array(meta1["lo_xyz"], dtype=np.float32)

    st1 = stitch_multislab(
        "PHerc1447_w058", ct1, m71, umb1, lo1, float(meta1["voxel_um"]),
        slab_z=320, overlap_z=96, cell_stride=6, mesh_step_vx=3.0,
        out_dir=None,
    )
    (ROOT / "benchmarks" / "multislab_report_v2.json").write_text(json.dumps(st1["report"], indent=2))
    make_multislab_4col(fig_dir / "multislab_stitch_showcase.png", ct1, st1)

    r1_npz = np.load(DRIVE_DATA / "pherc1447_w058_ref_sv.npz")
    r0, r1, c0, c1 = int(r1_npz["r0"]), int(r1_npz["r1"]), int(r1_npz["c0"]), int(r1_npz["c1"])
    w1d = DRIVE_DATA / "pherc1447_w058_tifxyz"
    wx, wy, wz = tifffile.imread(w1d / "x.tif"), tifffile.imread(w1d / "y.tif"), tifffile.imread(w1d / "z.tif")
    rr, cc = np.meshgrid(np.linspace(r0, r1 - 1, 512) * (wx.shape[0] - 1) / 4579.0,
                         np.linspace(c0, c1 - 1, 512) * (wx.shape[1] - 1) / 8079.0, indexing="ij")
    qx = map_coordinates(wx, [rr, cc], order=1, mode="nearest") - lo1[0]
    qy = map_coordinates(wy, [rr, cc], order=1, mode="nearest") - lo1[1]
    qz = map_coordinates(wz, [rr, cc], order=1, mode="nearest") - lo1[2]
    q1 = np.stack([qx, qy, qz], axis=-1).astype(np.float32)
    in1 = (qx >= 4) & (qx < ct1.shape[2] - 4) & (qy >= 4) & (qy < ct1.shape[1] - 4) & (qz >= 4) & (qz < ct1.shape[0] - 4)
    q1[~in1] = -1.0

    rep1, rev1, imgs1 = eval_one_scroll_ink(
        "PHerc1447_w058", model, dev, ct1, m71, umb1, lo1, float(meta1["voxel_um"]),
        q1, in1, r1_npz["sv"], ref_center=15,
        hl_pos=st1["pos"], hl_nrm=st1["nrm"], hl_sid=st1["sid"],
        fig_out=fig_dir / "ink_knockout_pherc1447_w058.png",
        title="Ink Knockout #1 — PHerc1447 w058 (8.64 µm, Unseen Scroll, Taubin + Dominant-Sheet MLS + Recto-Snap + Voronoi)",
    )

    # ---- Scroll 2: PHerc0841 w00 (famous unseen validation scroll w/ 2.4µm answer key!) ----
    v2 = np.load(DRIVE_DATA / "PHerc0841_w00_roi.npz")
    ct2, m72 = v2["ct"], v2["m7"]
    meta2 = json.loads((DRIVE_DATA / "PHerc0841_w00_roi_meta.json").read_text())
    umb2 = np.array(meta2["umbilicus_data"]["local_xy_at_z"], dtype=np.float64)
    lo2 = np.array(meta2["lo_xyz"], dtype=np.float32)

    st2 = stitch_multislab(
        "PHerc0841_w00", ct2, m72, umb2, lo2, float(meta2["voxel_um"]),
        slab_z=320, overlap_z=96, cell_stride=6, mesh_step_vx=3.0,
        out_dir=None,
    )
    r2_npz = np.load(DRIVE_DATA / "pherc0841_w00_ref_sv.npz")
    r0, r1, c0, c1 = int(r2_npz["r0"]), int(r2_npz["r1"]), int(r2_npz["c0"]), int(r2_npz["c1"])
    w2d = DRIVE_DATA / "pherc0841_w00_tifxyz"
    wx, wy, wz = tifffile.imread(w2d / "x.tif"), tifffile.imread(w2d / "y.tif"), tifffile.imread(w2d / "z.tif")
    rr, cc = np.meshgrid(np.linspace(r0, r1 - 1, 512) * (wx.shape[0] - 1) / 4219.0,
                         np.linspace(c0, c1 - 1, 512) * (wx.shape[1] - 1) / 4759.0, indexing="ij")
    qx = map_coordinates(wx, [rr, cc], order=1, mode="nearest") - lo2[0]
    qy = map_coordinates(wy, [rr, cc], order=1, mode="nearest") - lo2[1]
    qz = map_coordinates(wz, [rr, cc], order=1, mode="nearest") - lo2[2]
    q2 = np.stack([qx, qy, qz], axis=-1).astype(np.float32)
    in2 = (qx >= 4) & (qx < ct2.shape[2] - 4) & (qy >= 4) & (qy < ct2.shape[1] - 4) & (qz >= 4) & (qz < ct2.shape[0] - 4)
    q2[~in2] = -1.0

    ak_crop = np.load(DRIVE_DATA / "pherc0841_w00_2p4um_crop512.npy")
    rep2, rev2, imgs2 = eval_one_scroll_ink(
        "PHerc0841_w00", model, dev, ct2, m72, umb2, lo2, float(meta2["voxel_um"]),
        q2, in2, r2_npz["sv"], ref_center=14,
        hl_pos=st2["pos"], hl_nrm=st2["nrm"], hl_sid=st2["sid"],
        fig_out=fig_dir / "ink_knockout_pherc0841_w00.png",
        title="Ink Knockout #2 — PHerc0841 w00 (9.37 µm, Unseen Scroll + 2.4 µm Answer Key, Zero Training)",
        extra_ak=ak_crop,
        ak_label="PHerc0841 w00 — 2.403 µm Answer Key",
    )

    hl_commit = os.environ.get("HOLOLOCK_COMMIT", "unknown")
    out_json = ROOT / "benchmarks" / "ink_knockout_wave_c.json"
    out_json.write_text(json.dumps({"herculex_commit": HERCULEX_COMMIT, "hololock_commit": hl_commit, "PHerc1447_w058": rep1, "PHerc0841_w00": rep2}, indent=2))
    print(f"\n[DONE] Saved {out_json}")

    rev_json = ROOT / "benchmarks" / "depth_reversal_control.json"
    rev_json.write_text(json.dumps({"hololock_commit": hl_commit, "PHerc1447_w058": rev1, "PHerc0841_w00": rev2}, indent=2))

    # Render clean 2x4 Forward-vs-Reversed Control Figure (using exact outward->inward vs inward->outward order!)
    fig, axes = plt.subplots(2, 4, figsize=(17.2, 9.8), dpi=150)
    rows = [
        ("PHerc1447 w058 (8.64 µm)", rev1, *imgs1),
        ("PHerc0841 w00 (9.37 µm)", rev2, *imgs2),
    ]
    for ri, (label, rp, r_f, r_r, h_f, h_r, cm) in enumerate(rows):
        vmax = max(0.50, float(np.percentile(r_f[cm], 99.5)))
        panels = [
            (r_f, f"Ref — True Order\nFG-BG={rp['ref_true_order']['fg_minus_bg']:.3f} | AUC={rp['ref_true_order']['roc_auc']:.3f}", "#4a235a"),
            (r_r, f"Ref — Reversed Order\nFG-BG={rp['ref_reversed_order']['fg_minus_bg']:.3f} | AUC={rp['ref_reversed_order']['roc_auc']:.3f}", "#7a2020"),
            (h_f, f"HoloLock — True Order\nFG-BG={rp['hololock_rectosnap_true_order']['fg_minus_bg']:.3f} | AUC={rp['hololock_rectosnap_true_order']['roc_auc']:.3f}", "#124e2b"),
            (h_r, f"HoloLock — Reversed Order\nFG-BG={rp['hololock_rectosnap_reversed_order']['fg_minus_bg']:.3f} | AUC={rp['hololock_rectosnap_reversed_order']['roc_auc']:.3f}", "#7a2020"),
        ]
        for ci, (img, ttl, fc) in enumerate(panels):
            ax = axes[ri, ci]
            ax.imshow(np.where(cm, np.clip(img, 0, vmax), 0), cmap="magma", vmin=0, vmax=vmax)
            ax.set_title(ttl, fontsize=9.8, fontweight="bold", pad=10, color=fc)
            ax.set_xticks([]); ax.set_yticks([])
            if ci == 0:
                ax.set_ylabel(label, fontsize=10.5, fontweight="bold")
    fig.suptitle(
        "Forward vs Reversed CT-Layer-Order Control (Reader-V3 Single-Direction, Taubin + Recto-Snap + Voronoi Clamp)",
        fontsize=13.0, fontweight="bold", y=0.985,
    )
    fig.subplots_adjust(left=0.04, right=0.99, top=0.885, bottom=0.025, wspace=0.08, hspace=0.22)
    out_png = fig_dir / "depth_reversal_control.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
