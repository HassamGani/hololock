"""Deliverables 2 & 3: Multi-Slab Global Winding Stitching + Real Reader-V3 Ink Detection Proof.

Runs on PHerc1447 w058 (512x512x768, z=[13520..14288], strictly < 16198 -> 3DINK_PRIZE_ALLOWED == True),
featuring verified ancient Greek letters on a scroll never seen during Reader-V3 training.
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
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

os.environ.setdefault("OMP_NUM_THREADS", "4")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from ink_eval.herculex_runner import HERCULEX_COMMIT, run_real_herculex
from ink_eval.reader_v3 import infer_reader_v3, load_reader_v3
from stitch.multi_slab import stitch_multislab

DRIVE = Path("/Users/hassamgani/Library/CloudStorage/GoogleDrive-hassamgani880@gmail.com/My Drive/Comp0/vesuvius-dec-2026")
DRIVE_DATA = DRIVE / "data"
DRIVE_OUT = DRIVE / "outputs"
MODEL_PATH = DRIVE / "models" / "reader-v3.pth"


def sample_17_layer_sv(
    ct: np.ndarray,
    query_xyz: np.ndarray,
    src_pts: np.ndarray,
    src_nrm: np.ndarray,
    src_sid: np.ndarray,
    adaptive_clamp: bool,
    half_depth: int = 8,
    alpha: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Project `query_xyz` (H, W, 3) onto nearest traced surface & sample [17, H, W] stack.

    Returns (stack_17hw, valid_hw, surface_dist_med_vx, bleed_frac).
    """
    H, W, _ = query_xyz.shape
    q_flat = query_xyz.reshape(-1, 3)
    ok_q = q_flat[:, 2] > 0
    tree = cKDTree(src_pts)

    # Nearest surface point for each target w058 pixel
    dists, nn = tree.query(np.where(ok_q[:, None], q_flat, 0.0), k=1, distance_upper_bound=12.0)
    valid = ok_q & np.isfinite(dists)
    med_d = float(np.median(dists[valid])) if valid.any() else float("nan")

    hit_pts = np.zeros_like(q_flat, dtype=np.float32)
    hit_nrm = np.zeros_like(q_flat, dtype=np.float32)
    hit_sid = np.full(len(q_flat), -1, dtype=np.int32)
    hit_pts[valid] = src_pts[nn[valid]]
    hit_nrm[valid] = src_nrm[nn[valid]]
    hit_sid[valid] = src_sid[nn[valid]]

    # Find nearest OTHER sheet distance along ±normal for Voronoi clamping & true bleed accounting
    n_v = int(valid.sum())
    iv = np.nonzero(valid)[0]
    d_in = np.full(n_v, 24.0, dtype=np.float32)
    d_out = np.full(n_v, 24.0, dtype=np.float32)
    if n_v > 0:
        # Subsample check map on stride-2 pixels for speed (exact smooth clearance field)
        sub_mask = np.arange(n_v)
        k_nn = min(20, len(src_pts))
        # Query nearest k points per valid target point
        dd_all, jj_all = tree.query(hit_pts[iv], k=k_nn, distance_upper_bound=26.0)
        if k_nn == 1:
            dd_all, jj_all = dd_all[:, None], jj_all[:, None]
        for i in range(n_v):
            fin = np.isfinite(dd_all[i])
            if not fin.any():
                continue
            cand = jj_all[i][fin]
            other = src_sid[cand] != hit_sid[iv[i]]
            if not other.any():
                continue
            cand = cand[other]
            diff = src_pts[cand] - hit_pts[iv[i]]
            proj = diff @ hit_nrm[iv[i]]
            perp = np.sqrt(np.maximum(0.0, np.sum(diff * diff, axis=1) - proj * proj))
            ok_c = (perp <= 5.5) & (np.abs(proj) >= 3.0)
            if not ok_c.any():
                continue
            po = proj[ok_c]
            neg = po[po < 0]
            pos_p = po[po > 0]
            if len(neg):
                d_in[i] = min(float(d_in[i]), float(-neg.max()))
            if len(pos_p):
                d_out[i] = min(float(d_out[i]), float(pos_p.min()))

    # Build 17 depth offsets [-8..+8] (clamped strictly to Voronoi cell if adaptive_clamp=True!)
    rel = np.linspace(-1.0, 1.0, 2 * half_depth + 1, dtype=np.float32)
    if adaptive_clamp:
        lo_t = np.minimum(float(half_depth), alpha * d_in)
        hi_t = np.minimum(float(half_depth), alpha * d_out)
    else:
        lo_t = np.full(n_v, float(half_depth), dtype=np.float32)
        hi_t = np.full(n_v, float(half_depth), dtype=np.float32)

    t_mat = np.where(rel[None, :] < 0.0, (-rel[None, :]) * (-lo_t[:, None]), rel[None, :] * hi_t[:, None])
    bleed = (t_mat < -0.5 * d_in[:, None]) | (t_mat > 0.5 * d_out[:, None])
    bleed_frac = float(bleed.mean()) if bleed.size else 0.0

    # Sample CT volume (Z, Y, X) along normal offsets
    Z, Y, X = ct.shape
    ct_f = ct.astype(np.float32)
    stack = np.zeros((2 * half_depth + 1, len(q_flat)), dtype=np.float32)
    for si in range(2 * half_depth + 1):
        pts_s = hit_pts[iv] + t_mat[:, si : si + 1] * hit_nrm[iv]
        coords = np.stack(
            [
                np.clip(pts_s[:, 2], 0.0, Z - 1.001),
                np.clip(pts_s[:, 1], 0.0, Y - 1.001),
                np.clip(pts_s[:, 0], 0.0, X - 1.001),
            ],
            axis=0,
        )
        stack[si, iv] = map_coordinates(ct_f, coords, order=1, mode="nearest")

    return stack.reshape(2 * half_depth + 1, H, W), valid.reshape(H, W), med_d, bleed_frac


def compute_ink_metrics(pred: np.ndarray, ref: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    """Evaluate ink probability prediction against the independent published w058 Reader-V3 reference."""
    m = valid & np.isfinite(pred) & np.isfinite(ref)
    if int(m.sum()) < 100:
        return {"corr": 0.0, "cnr": 0.0, "roc_auc": 0.5, "dice_top15": 0.0, "false_ink_bg": 0.0}
    p = pred[m].astype(np.float64)
    r = ref[m].astype(np.float64)
    # Pearson correlation
    p0 = p - p.mean()
    r0 = r - r.mean()
    corr = float(np.sum(p0 * r0) / (np.sqrt(np.sum(p0 * p0) * np.sum(r0 * r0)) + 1e-9))

    # Define bold stroke vs blank papyrus masks from independent reference ONLY (zero circularity!)
    thr_hi = float(np.percentile(r, 88))
    thr_lo = float(np.percentile(r, 40))
    fg = r >= thr_hi
    bg = r <= thr_lo
    cnr = float((p[fg].mean() - p[bg].mean()) / (p[bg].std() + 1e-6)) if (fg.any() and bg.any()) else 0.0
    false_ink = float((p[bg] >= 0.5).mean()) if bg.any() else 0.0

    # Top-15% overlap Dice
    p_bin = p >= float(np.percentile(p, 85))
    r_bin = r >= float(np.percentile(r, 85))
    dice = float(2.0 * (p_bin & r_bin).sum() / max(1, p_bin.sum() + r_bin.sum()))

    # ROC-AUC via rank statistic (Mann-Whitney U, exact & dependency-free!)
    if fg.sum() > 0 and bg.sum() > 0:
        scores = np.concatenate([p[fg], p[bg]])
        labels = np.concatenate([np.ones(fg.sum()), np.zeros(bg.sum())])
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


def main() -> None:
    fig_dir = ROOT / "docs" / "figures_v2"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. Load PHerc1447_w058_768 (512x512x768, strictly 3DINK_PRIZE_ALLOWED == True) ----
    vol = np.load(DRIVE_DATA / "PHerc1447_w058_768.npz")
    ct, m7 = vol["ct"], vol["m7"]
    meta = json.loads((DRIVE_DATA / "PHerc1447_w058_768_meta.json").read_text())
    umb = np.array(meta["umbilicus_data"]["local_xy_at_z"], dtype=np.float64)
    lo = np.array(meta["lo_xyz"], dtype=np.float32)
    v_um = float(meta["voxel_um"])
    assert meta["hi_xyz"][2] < 16198, "Reserved zone check failed!"

    # ---- 2. Multi-Slab Global Cycle-Consistent Stitching (3 slabs x 320z, 96z overlap -> 768z!) ----
    st_out = stitch_multislab(
        scroll="PHerc1447_w058",
        ct=ct,
        m7=m7,
        umb_xy_at_z=umb,
        lo_xyz=lo,
        voxel_um=v_um,
        slab_z=320,
        overlap_z=96,
        cell_stride=6,
        mesh_step_vx=3.0,
        out_dir=DRIVE_OUT / "multislab_w058",
    )
    st_report = st_out["report"]
    (ROOT / "benchmarks" / "multislab_report.json").write_text(json.dumps(st_report, indent=2))

    # Plot Deliverable 2 showcase figure: XZ cross-section before stitching (slab local colors) vs AFTER stitching!
    fig, axes = plt.subplots(1, 4, figsize=(19.5, 6.4), dpi=150, gridspec_kw={"width_ratios": [1.15, 1.15, 0.85, 0.95]})
    y_mid = ct.shape[1] // 2
    xz_ct = ct[:, y_mid, :]
    vmin, vmax = np.percentile(xz_ct, [2, 98])
    cmap = plt.get_cmap("tab20")

    # Left: BEFORE stitching (each slab colored by its own independent local winding!)
    ax = axes[0]
    ax.imshow(xz_ct, cmap="gray", vmin=vmin, vmax=vmax, origin="lower", aspect="auto")
    for si, sn in enumerate(st_out["slab_nodes"]):
        ms = np.abs(sn["pos"][:, 1] - y_mid) <= 4.0
        ax.scatter(sn["pos"][ms, 0], sn["pos"][ms, 2], c=cmap((sn["winding"][ms] + si * 7) % 20), s=2.0, alpha=0.88, linewidths=0)
    for za0, za1 in st_report["slabs"][:-1]:
        ax.axhline(za1, color="yellow", ls="--", lw=1.0, alpha=0.8)
    for zb0, zb1 in st_report["slabs"][1:]:
        ax.axhline(zb0, color="cyan", ls="--", lw=1.0, alpha=0.8)
    ax.set_title("BEFORE Stitching: 3 Independent Slabs\n(unreconciled local winding IDs)", fontsize=11, fontweight="bold")
    ax.set_xlabel("X (voxels)"); ax.set_ylabel("Z (voxels, 768 slices = 6.64 mm)")

    # Middle: AFTER global cycle-consistent winding stitching!
    ax = axes[1]
    ax.imshow(xz_ct, cmap="gray", vmin=vmin, vmax=vmax, origin="lower", aspect="auto")
    ms_all = np.abs(st_out["pos"][:, 1] - y_mid) <= 4.0
    ax.scatter(st_out["pos"][ms_all, 0], st_out["pos"][ms_all, 2], c=cmap(st_out["wind"][ms_all] % 20), s=2.0, alpha=0.90, linewidths=0)
    for za0, za1 in st_report["slabs"][:-1]:
        ax.axhline((za1 + st_report["slabs"][st_report["slabs"].index([za0, za1]) + 1][0]) / 2, color="lime", ls=":", lw=1.2, alpha=0.85)
    ax.set_title(
        f"AFTER HoloLock Multi-Slab Stitching\n(seam agree {st_report['seam_winding_consistency']*100:.1f}%, {st_report['sheets_spanning_full_height']} full-height sheets)",
        fontsize=11, fontweight="bold",
    )
    ax.set_xlabel("X (voxels)"); ax.set_yticks([])

    # Right: Summary card + per-seam residuals bar chart
    ax = axes[2]
    seams = [ps["seam"] for ps in st_report["per_seam"]]
    meds = [ps["resid_med_vx"] for ps in st_report["per_seam"]]
    p90s = [ps["resid_p90_vx"] for ps in st_report["per_seam"]]
    xx = np.arange(len(seams))
    ax.bar(xx - 0.18, meds, width=0.34, label="Median Seam Residual (vx)", color="#1f8a52")
    ax.bar(xx + 0.18, p90s, width=0.34, label="P90 Seam Residual (vx)", color="#2c6fb3")
    for xi, (mv, pv) in enumerate(zip(meds, p90s)):
        ax.text(xi - 0.18, mv + 0.05, f"{mv:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.text(xi + 0.18, pv + 0.05, f"{pv:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xx); ax.set_xticklabels(seams, fontsize=10)
    ax.set_ylabel("Seam Alignment Error (voxels)")
    ax.set_ylim(0, max(p90s) * 1.35 if p90s else 4.0)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(axis="y", alpha=0.3, ls="--"); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.set_title("Per-Seam Residuals", fontsize=11, fontweight="bold")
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
    ax_txt = axes[3]
    ax_txt.axis("off")
    ax_txt.text(
        0.5, 0.5, info, transform=ax_txt.transAxes, ha="center", va="center", fontsize=9.0,
        family="monospace", bbox=dict(boxstyle="round,pad=0.6", facecolor="#f4f8f5", edgecolor="#1f8a52", lw=1.2),
    )
    ax_txt.set_title("Stitch Metrics", fontsize=11, fontweight="bold")
    fig.suptitle(
        "Multi-Slab Overlapping Seam Stitching (3 × 320 Slices, 96-Slice Overlap) — Global Cycle-Consistent Winding",
        fontsize=13.5, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / "multislab_stitch_showcase.png", dpi=150)
    plt.close(fig)
    print(f"Saved {fig_dir / 'multislab_stitch_showcase.png'}")

    # ---- 3. REAL Downstream Reader-V3 Ink Detection Proof on PHerc1447 w058 ----
    print("\n[INK PROOF] Loading official Reader-V3 (508/508 strict) on MPS...")
    model, dev = load_reader_v3(MODEL_PATH)

    ref_npz = np.load(DRIVE_DATA / "pherc1447_w058_ref_sv.npz")
    ref_sv = ref_npz["sv"]  # (31, 512, 512)
    r0, r1, c0, c1 = int(ref_npz["r0"]), int(ref_npz["r1"]), int(ref_npz["c0"]), int(ref_npz["c1"])
    ref_17 = ref_sv[7:24]  # centered 17 layers around slice 15 (recto)
    ink_ref = infer_reader_v3(model, dev, ref_17, tile_size=384, overlap=0.5, both_directions=True)

    # Interpolate official w058 tifxyz mesh (229x404, 20-vx spacing) to the exact (512, 512) pixel grid
    import tifffile

    wdir = DRIVE_DATA / "pherc1447_w058_tifxyz"
    wx, wy, wz = tifffile.imread(wdir / "x.tif"), tifffile.imread(wdir / "y.tif"), tifffile.imread(wdir / "z.tif")
    gh, gw = wx.shape
    ih, iw = 4580.0, 8080.0
    rr, cc = np.meshgrid(np.linspace(r0, r1 - 1, 512) * (gh - 1) / (ih - 1), np.linspace(c0, c1 - 1, 512) * (gw - 1) / (iw - 1), indexing="ij")
    qx = map_coordinates(wx, [rr, cc], order=1, mode="nearest") - lo[0]
    qy = map_coordinates(wy, [rr, cc], order=1, mode="nearest") - lo[1]
    qz = map_coordinates(wz, [rr, cc], order=1, mode="nearest") - lo[2]
    q_xyz = np.stack([qx, qy, qz], axis=-1).astype(np.float32)
    in_roi = (qx >= 4) & (qx < ct.shape[2] - 4) & (qy >= 4) & (qy < ct.shape[1] - 4) & (qz >= 4) & (qz < ct.shape[0] - 4)
    q_xyz[~in_roi] = -1.0

    # Also run REAL upstream HerculeX C11+Metal on the exact same 512x512x768 Greek-letter volume!
    print("[INK PROOF] Running real upstream HerculeX unroll-trace on 512x512x768...")
    hx_res = run_real_herculex("PHerc1447_w058", ct, m7, umb, lo, stride=6, curl=1, voxel_um=v_um)
    hx_act = hx_res.sheet_id >= 0

    # Sample 17-layer surface volumes for BOTH Upstream HerculeX (fixed slab) AND HoloLock (Voronoi-clamped slab!)
    print("[INK PROOF] Sampling 17-layer surface volumes...")
    sv_hx, val_hx, d_hx, bleed_hx = sample_17_layer_sv(
        ct, q_xyz, hx_res.pos[hx_act], hx_res.normal[hx_act], hx_res.sheet_id[hx_act], adaptive_clamp=False
    )
    sv_hl, val_hl, d_hl, bleed_hl = sample_17_layer_sv(
        ct, q_xyz, st_out["pos"], st_out["nrm"], st_out["sid"], adaptive_clamp=True
    )
    # Also sample HoloLock unclamped (ablation on real ink!)
    sv_hl_fix, val_hl_fix, _, bleed_hl_fix = sample_17_layer_sv(
        ct, q_xyz, st_out["pos"], st_out["nrm"], st_out["sid"], adaptive_clamp=False
    )

    common_valid = val_hx & val_hl & in_roi
    ink_hx = infer_reader_v3(model, dev, sv_hx, valid_mask=common_valid, tile_size=384, overlap=0.5, both_directions=True)
    ink_hl = infer_reader_v3(model, dev, sv_hl, valid_mask=common_valid, tile_size=384, overlap=0.5, both_directions=True)
    ink_hl_fix = infer_reader_v3(model, dev, sv_hl_fix, valid_mask=common_valid, tile_size=384, overlap=0.5, both_directions=True)

    m_hx = compute_ink_metrics(ink_hx, ink_ref, common_valid)
    m_hl = compute_ink_metrics(ink_hl, ink_ref, common_valid)
    m_hl_fix = compute_ink_metrics(ink_hl_fix, ink_ref, common_valid)

    ink_report = {
        "scroll": "PHerc1447_w058",
        "roi_xyz": [meta["lo_xyz"], meta["hi_xyz"]],
        "prize_allowed": True,
        "herculex_commit": HERCULEX_COMMIT,
        "common_valid_px": int(common_valid.sum()),
        "common_valid_frac": round(float(common_valid.mean()), 4),
        "upstream_herculex_fixed": {**m_hx, "surf_dist_med_vx": round(d_hx, 3), "bleed_frac": round(bleed_hx, 4)},
        "hololock_fixed_ablation": {**m_hl_fix, "surf_dist_med_vx": round(d_hl, 3), "bleed_frac": round(bleed_hl_fix, 4)},
        "hololock_voronoi_clamped": {**m_hl, "surf_dist_med_vx": round(d_hl, 3), "bleed_frac": round(bleed_hl, 4)},
    }
    (ROOT / "benchmarks" / "ink_proof_report.json").write_text(json.dumps(ink_report, indent=2))
    print("[INK PROOF REPORT]", json.dumps(ink_report, indent=2))

    # ---- Figure 3: Jaw-dropping PHerc1447 w058 Real Greek-Letter Ink Detection Proof! ----
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.5), dpi=150)

    def _show(ax, img, title, cmap_name="gray", mask=None, badge=None, fc="#222222"):
        disp = np.where(mask, img, 0.0) if mask is not None else img
        ax.imshow(disp, cmap=cmap_name, vmin=0.0, vmax=1.0 if img.max() <= 1.05 else np.percentile(img[mask] if mask is not None and mask.any() else img, 98))
        ax.set_title(title, fontsize=11, fontweight="bold", pad=6)
        if badge:
            ax.text(8, 16, badge, color="white", fontsize=8.0, fontweight="bold", va="top",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor=fc, alpha=0.82, lw=0))
        ax.set_xticks([]); ax.set_yticks([])

    ref_ct_disp = ref_sv[15].astype(np.float32)
    lo_c, hi_c = np.percentile(ref_ct_disp, [2, 98])
    ref_ct_n = np.clip((ref_ct_disp - lo_c) / max(1e-3, hi_c - lo_c), 0.0, 1.0)
    _show(axes[0, 0], ref_ct_n, "Official w058 CT Recto Face", "gray", common_valid, "PHerc1447 w058 (8.64µm, Prize OK)")
    _show(axes[0, 1], ink_ref, "Official w058 Mesh → Reader-V3 (Ref)", "magma", common_valid, "Real Ancient Greek Letters (Unseen Scroll)", "#4a235a")
    diff = np.abs(ink_hl - ink_ref) - np.abs(ink_hx - ink_ref)
    dlim = max(0.08, float(np.percentile(np.abs(diff[common_valid]), 97)) if common_valid.any() else 0.2)
    im = axes[0, 2].imshow(np.where(common_valid, -diff, 0.0), cmap="RdYlGn", vmin=-dlim, vmax=dlim)
    axes[0, 2].set_title("Reader-V3 Error Advantage (Green = HoloLock Closer)", fontsize=10.5, fontweight="bold", pad=6)
    axes[0, 2].set_xticks([]); axes[0, 2].set_yticks([])
    plt.colorbar(im, ax=axes[0, 2], fraction=0.046, pad=0.03)

    _show(
        axes[1, 0], ink_hx, "Upstream HerculeX (C11, Fixed 17-Layer Slab)", "magma", common_valid,
        f"r={m_hx['corr']:.3f} | AUC={m_hx['roc_auc']:.3f} | CNR={m_hx['cnr']:.2f} | bleed={bleed_hx*100:.1f}%", "#2c6fb3"
    )
    _show(
        axes[1, 1], ink_hl, "HoloLock Stitched (Voronoi-Clamped 17-Layer Slab)", "magma", common_valid,
        f"r={m_hl['corr']:.3f} | AUC={m_hl['roc_auc']:.3f} | CNR={m_hl['cnr']:.2f} | bleed={bleed_hl*100:.1f}%", "#124e2b"
    )
    # Zoom into brightest real Greek letters strip (bottom row comparing Ref / HX / HL side-by-side)
    # Find peak 140x140 window in ink_ref inside common_valid
    br, bc, bv = 160, 160, -1.0
    for rr0 in range(0, 512 - 140, 28):
        for cc0 in range(0, 512 - 140, 28):
            cm = common_valid[rr0 : rr0 + 140, cc0 : cc0 + 140]
            if cm.mean() < 0.75:
                continue
            sc_w = float(np.percentile(ink_ref[rr0 : rr0 + 140, cc0 : cc0 + 140][cm], 96))
            if sc_w > bv:
                bv, br, bc = sc_w, rr0, cc0
    strip_ref = ink_ref[br : br + 140, bc : bc + 140]
    strip_hx = ink_hx[br : br + 140, bc : bc + 140]
    strip_hl = ink_hl[br : br + 140, bc : bc + 140]
    sep = np.ones((140, 4), dtype=np.float32) * 0.9
    triptych = np.concatenate([strip_ref, sep, strip_hx, sep, strip_hl], axis=1)
    axes[1, 2].imshow(triptych, cmap="magma", vmin=0.0, vmax=1.0)
    axes[1, 2].set_title("Letter Zoom: Ref  |  Upstream HerculeX  |  HoloLock", fontsize=10.5, fontweight="bold", pad=6)
    axes[1, 2].set_xticks([70, 214, 358]); axes[1, 2].set_xticklabels(["w058 Ref", "HerculeX", "HoloLock"], fontsize=9, fontweight="bold")
    axes[1, 2].set_yticks([])
    # Draw zoom box on ref
    from matplotlib.patches import Rectangle
    axes[0, 1].add_patch(Rectangle((bc, br), 140, 140, fill=False, edgecolor="lime", lw=1.6, ls="--"))

    fig.suptitle(
        "Downstream Reader-V3 (508/508 Exact Weights) Ink Detection Proof — PHerc1447 w058 (Never-Seen Scroll, 3DINK_PRIZE_ALLOWED)",
        fontsize=13.5, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(fig_dir / "ink_proof_pherc1447_w058.png", dpi=150)
    plt.close(fig)
    print(f"Saved {fig_dir / 'ink_proof_pherc1447_w058.png'}")


if __name__ == "__main__":
    main()
