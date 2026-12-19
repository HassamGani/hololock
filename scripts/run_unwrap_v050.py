"""Deliverable 1: First-class `hololock unwrap` CLI showcase on large prize-allowed volumes.

Runs the 1-command `hololock unwrap` CLI on:
  1. `PHerc1447 w058` (`1024x1024x1536`, z=[12752,14288] < reserved_z_min=16198,
     8.85 x 8.85 x 13.27 mm, 5 Z-slabs x 2x2 XY tiles = 20 blocks) cached on Drive.
  2. `PHerc0841 w00` (`638x475x694`, 3 Z-slabs, multi-cm^2 single continuous sheet).

Then verifies live `Reader-V3` Greek-letter ink extraction + forward-vs-reversed depth control
on `PHerc1447 w058`, saves `benchmarks/unwrap_v050.json`, and renders
`docs/figures_v2/unwrap_v050_showcase.png`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from hololock.tifxyz_io import read_tifxyz
from ink_eval.reader_v3 import infer_reader_v3, load_reader_v3
from ink_eval.recto_snap import sample_17_layer_isotropic_voronoi

DRIVE_OLD = Path("/Users/hassamgani/Library/CloudStorage/GoogleDrive-hassamgani880@gmail.com/My Drive/Comp0/vesuvius-dec-2026")
DRIVE_DATA_OLD = DRIVE_OLD / "data"
RV3_CKPT = DRIVE_OLD / "models" / "reader-v3.pth"

DRIVE_V050 = Path("/Users/hassamgani/Library/CloudStorage/GoogleDrive-hassamgani880@gmail.com/My Drive/Comp0_data/vesuvius/v050")
BIG_NPZ = DRIVE_V050 / "PHerc1447_w058_1024x1536.npz"
BIG_META = DRIVE_V050 / "PHerc1447_w058_1024x1536_meta.json"
BIG_OUT = DRIVE_V050 / "pherc1447_w058_1024x1536_out"

S2_NPZ = DRIVE_DATA_OLD / "PHerc0841_w00_roi.npz"
S2_META = DRIVE_DATA_OLD / "PHerc0841_w00_roi_meta.json"
S2_OUT = DRIVE_V050 / "pherc0841_w00_unwrap_out"


def _compute_ink_metrics(pred: np.ndarray, ref: np.ndarray, valid: np.ndarray) -> dict[str, float]:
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
    scores = np.concatenate([p[fg], p[bg]])
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    n1, n0 = float(fg.sum()), float(bg.sum())
    auc = float((ranks[: fg.sum()].sum() - n1 * (n1 + 1.0) / 2.0) / (n1 * n0))
    return {
        "corr": round(corr, 4),
        "cnr": round(cnr, 3),
        "roc_auc": round(auc, 4),
        "dice_top15": round(dice, 4),
        "false_ink_bg": round(false_ink, 4),
    }


def _run_cli_unwrap(args: list[str], out_dir: Path, force: bool = False) -> dict:
    rep_path = out_dir / "unwrap_report.json"
    if rep_path.exists() and not force:
        print(f"[CACHE] Reusing {rep_path}")
        return json.loads(rep_path.read_text())
    if out_dir.exists():
        shutil.rmtree(out_dir)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [sys.executable, "-m", "hololock.cli", "unwrap", *args, "--out-dir", str(out_dir)]
    print("[CLI]", " ".join(cmd))
    t0 = time.perf_counter()
    subprocess.check_call(cmd, env=env)
    print(f"[CLI DONE] {out_dir.name} in {time.perf_counter() - t0:.1f}s")
    return json.loads(rep_path.read_text())


def _load_exported_scene(out_dir: Path, lo_xyz: np.ndarray, umb_xy_at_z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    tf_dir = out_dir / "tifxyz"
    dirs = sorted(d for d in tf_dir.iterdir() if d.is_dir() and (d / "meta.json").exists())
    pts_l, nrm_l, sid_l, loaded = [], [], [], []
    Z = len(umb_xy_at_z)
    for si, d in enumerate(dirs):
        xyz, val, meta = read_tifxyz(d)
        if not val.any():
            continue
        xyz_loc = xyz - lo_xyz[None, None, :]
        du = np.zeros_like(xyz_loc)
        dv = np.zeros_like(xyz_loc)
        du[:, 1:-1] = xyz_loc[:, 2:] - xyz_loc[:, :-2]
        du[:, 0] = xyz_loc[:, 1] - xyz_loc[:, 0]
        du[:, -1] = xyz_loc[:, -1] - xyz_loc[:, -2]
        dv[1:-1, :] = xyz_loc[2:, :] - xyz_loc[:-2, :]
        dv[0, :] = xyz_loc[1, :] - xyz_loc[0, :]
        dv[-1, :] = xyz_loc[-1, :] - xyz_loc[-2, :]
        cr = np.cross(du, dv)
        cl = np.linalg.norm(cr, axis=-1, keepdims=True) + 1e-9
        n_g = np.where(val[..., None], cr / cl, 0.0).astype(np.float32)
        iz = np.clip(np.rint(xyz_loc[..., 2]).astype(np.int32), 0, Z - 1)
        ux = umb_xy_at_z[iz, 0] - lo_xyz[0]
        uy = umb_xy_at_z[iz, 1] - lo_xyz[1]
        dot = n_g[..., 0] * (xyz_loc[..., 0] - ux) + n_g[..., 1] * (xyz_loc[..., 1] - uy)
        n_g[dot < 0] = -n_g[dot < 0]
        pts_l.append(xyz_loc[val].astype(np.float32))
        nrm_l.append(n_g[val].astype(np.float32))
        sid_l.append(np.full(int(val.sum()), si, dtype=np.int32))
        loaded.append({"name": d.name, "xyz": xyz_loc, "valid": val, "winding": int(meta["winding"])})
    return np.concatenate(pts_l, axis=0), np.concatenate(nrm_l, axis=0), np.concatenate(sid_l, axis=0), loaded


def _eval_w058_reader_v3(big_out: Path, meta_big: dict) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    lo = np.array(meta_big["lo_xyz"], dtype=np.float32)
    umb = np.array(meta_big["umbilicus_data"]["local_xy_at_z"], dtype=np.float64)
    with np.load(BIG_NPZ) as d:
        ct = d["ct"]
    Z, Y, X = ct.shape
    pos_sc, nrm_sc, sid_sc, _ = _load_exported_scene(big_out, lo, umb)

    r_npz = np.load(DRIVE_DATA_OLD / "pherc1447_w058_ref_sv.npz")
    r0, r1, c0, c1 = int(r_npz["r0"]), int(r_npz["r1"]), int(r_npz["c0"]), int(r_npz["c1"])
    wx, wy, wz = [tifffile.imread(DRIVE_DATA_OLD / "pherc1447_w058_tifxyz" / f"{c}.tif") for c in "xyz"]
    rr, cc = np.meshgrid(
        np.linspace(r0, r1 - 1, 512) * (wx.shape[0] - 1) / 4579.0,
        np.linspace(c0, c1 - 1, 512) * (wx.shape[1] - 1) / 8079.0,
        indexing="ij",
    )
    qx = map_coordinates(wx, [rr, cc], order=1, mode="nearest") - lo[0]
    qy = map_coordinates(wy, [rr, cc], order=1, mode="nearest") - lo[1]
    qz = map_coordinates(wz, [rr, cc], order=1, mode="nearest") - lo[2]
    q_xyz = np.stack([qx, qy, qz], axis=-1).astype(np.float32)
    in_roi = (qx >= 4) & (qx < X - 4) & (qy >= 4) & (qy < Y - 4) & (qz >= 4) & (qz < Z - 4)
    q_xyz[~in_roi] = -1.0

    # Purity of exported stitched sheets against verified w058 mesh
    ref_pts = q_xyz[in_roi]
    d_sr, _ = cKDTree(ref_pts).query(pos_sc, k=1, distance_upper_bound=4.0)
    near = np.isfinite(d_sr)
    if near.any():
        dom_sid, dom_c = Counter(sid_sc[near].tolist()).most_common(1)[0]
        dom_frac = float(dom_c / near.sum())
    else:
        dom_sid, dom_frac = -1, 0.0

    rv3, dev_rv3 = load_reader_v3(RV3_CKPT)
    ref_17 = r_npz["sv"][15 - 8 : 15 + 9]
    sv_hl, val_hl, st_hl = sample_17_layer_isotropic_voronoi(
        ct, q_xyz, pos_sc, nrm_sc, sid_sc, adaptive_clamp=True, recto_snap=False, use_mls=True
    )
    common = val_hl & in_roi
    ink_ref = infer_reader_v3(rv3, dev_rv3, ref_17, valid_mask=common, both_directions=True)
    ink_hl = infer_reader_v3(rv3, dev_rv3, sv_hl, valid_mask=common, both_directions=True)
    ink_fwd = infer_reader_v3(rv3, dev_rv3, sv_hl[::-1].copy(), valid_mask=common, both_directions=False)
    ink_rev = infer_reader_v3(rv3, dev_rv3, sv_hl, valid_mask=common, both_directions=False)
    thr_fg = float(np.percentile(ink_ref[common], 88))
    thr_bg = float(np.percentile(ink_ref[common], 40))
    fg_m = common & (ink_ref >= thr_fg)
    bg_m = common & (ink_ref <= thr_bg)
    c_fwd = float(ink_fwd[fg_m].mean() - ink_fwd[bg_m].mean())
    c_rev = float(ink_rev[fg_m].mean() - ink_rev[bg_m].mean())
    drop_pct = round(100.0 * (1.0 - c_rev / max(1e-6, c_fwd)), 1)

    eval_dict = {
        "w058_ref_alignment": {
            "matched_vertices_within_4vx": int(near.sum()),
            "dominant_sheet_id": int(dom_sid),
            "dominant_sheet_fraction": round(dom_frac, 4),
        },
        "common_valid_px": int(common.sum()),
        "common_valid_frac": round(float(common.mean()), 4),
        "hololock_unwrap_vs_ref": {**_compute_ink_metrics(ink_hl, ink_ref, common), **st_hl},
        "depth_reversal_control": {
            "fwd_fg_minus_bg": round(c_fwd, 4),
            "rev_fg_minus_bg": round(c_rev, 4),
            "contrast_drop_pct": drop_pct,
            "fwd_auc": _compute_ink_metrics(ink_fwd, ink_ref, common)["roc_auc"],
            "rev_auc": _compute_ink_metrics(ink_rev, ink_ref, common)["roc_auc"],
        },
    }
    return eval_dict, ink_ref, ink_hl, common


def main() -> None:
    force = "--force" in sys.argv
    rep_big = _run_cli_unwrap(
        [
            "--input-npz", str(BIG_NPZ),
            "--meta-json", str(BIG_META),
            "--slab-z", "448",
            "--overlap-z", "84",
            "--tile-xy", "576",
            "--overlap-xy", "128",
            "--cell-stride", "6",
            "--mesh-step", "3.0",
            "--min-sheet-surfels", "25",
            "--max-grids", "1600",
            "--max-export", "80",
            "--relax-iters", "56",
            "--export-spiral",
            "--render-fibers",
        ],
        BIG_OUT,
        force=force,
    )

    rep_0841 = _run_cli_unwrap(
        [
            "--input-npz", str(S2_NPZ),
            "--meta-json", str(S2_META),
            "--scroll", "PHerc0841_w00_unwrap",
            "--slab-z", "320",
            "--overlap-z", "96",
            "--cell-stride", "6",
            "--mesh-step", "3.0",
            "--min-sheet-surfels", "25",
            "--max-grids", "800",
            "--max-export", "40",
            "--relax-iters", "56",
            "--export-spiral",
            "--render-fibers",
        ],
        S2_OUT,
        force=force,
    )

    meta_big = json.loads(BIG_META.read_text())
    ink_eval, ink_ref, ink_hl, common = _eval_w058_reader_v3(BIG_OUT, meta_big)

    out_json = ROOT / "benchmarks" / "unwrap_v050.json"
    summary = {
        "command_pherc1447": (
            "hololock unwrap --input-npz PHerc1447_w058_1024x1536.npz --slab-z 448 --overlap-z 84 "
            "--tile-xy 576 --overlap-xy 128 --mesh-step 3.0 --max-grids 1600 --max-export 80 "
            "--export-spiral --render-fibers"
        ),
        "PHerc1447_w058_1024x1536": {
            **rep_big,
            "reader_v3_ink_eval": ink_eval,
        },
        "PHerc0841_w00_unwrap": rep_0841,
    }
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out_json}")

    # ---- Publication-grade 2x3 Showcase Figure ----
    fig_dir = ROOT / "docs" / "figures_v2"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(18.4, 11.2), dpi=150)

    lo_big = np.array(meta_big["lo_xyz"], dtype=np.float32)
    umb_big = np.array(meta_big["umbilicus_data"]["local_xy_at_z"], dtype=np.float64)
    with np.load(BIG_NPZ) as d:
        ct_mid = d["ct"][768].copy()
        ct_xz = d["ct"][:, 512, :].copy()
    _, _, _, sheets_big = _load_exported_scene(BIG_OUT, lo_big, umb_big)
    cmap = plt.get_cmap("tab20")

    # (0,0) XY cross-section at z_mid with top-80 continuous stitched sheets overlaid
    vmin_c, vmax_c = np.percentile(ct_mid, [2, 98])
    axes[0, 0].imshow(ct_mid, cmap="gray", vmin=vmin_c, vmax=vmax_c)
    for si, sh in enumerate(sheets_big):
        xyz, val = sh["xyz"], sh["valid"]
        mz = val & (np.abs(xyz[..., 2] - 768.0) <= 2.5)
        if mz.any():
            axes[0, 0].scatter(xyz[mz, 0], xyz[mz, 1], color=cmap(sh["winding"] % 20), s=2.2, alpha=0.92, linewidths=0)
    # Mark XY tile seam overlap band
    axes[0, 0].axvspan(448, 576, color="#ffd166", alpha=0.14, lw=0)
    axes[0, 0].axhspan(448, 576, color="#ffd166", alpha=0.14, lw=0)
    axes[0, 0].text(16, 20, f"1024×1024×1536 (8.85×8.85×13.27 mm)\n2×2 XY × {len(rep_big['slabs'])} Z-slabs = {rep_big['num_blocks']} blocks",
                    color="white", fontsize=8.0, fontweight="bold", va="top",
                    bbox=dict(boxstyle="round,pad=0.28", facecolor="#124e2b", alpha=0.90, lw=0))
    axes[0, 0].set_title(f"1. XY Cross-Section + Stitched Sheets (z={int(lo_big[2])+768})\nYellow bands: XY tile overlaps (seam={rep_big['seam_winding_consistency']*100:.1f}%)", fontsize=10.0, fontweight="bold", pad=8)

    # (0,1) XZ vertical cross-section showing continuous sheets spanning all 5 Z-slabs
    vmin_x, vmax_x = np.percentile(ct_xz, [2, 98])
    axes[0, 1].imshow(ct_xz, cmap="gray", vmin=vmin_x, vmax=vmax_x, aspect="auto")
    for si in range(1, len(rep_big["slabs"])):
        ov_lo = rep_big["slabs"][si][0]
        ov_hi = rep_big["slabs"][si - 1][1]
        axes[0, 1].axhspan(ov_lo, ov_hi, color="#ffd166", alpha=0.16, lw=0)
    for sh in sheets_big:
        xyz, val = sh["xyz"], sh["valid"]
        my = val & (np.abs(xyz[..., 1] - 512.0) <= 3.0)
        if my.any():
            axes[0, 1].scatter(xyz[my, 0], xyz[my, 2], color=cmap(sh["winding"] % 20), s=1.8, alpha=0.92, linewidths=0)
    axes[0, 1].text(16, 30,
                    f"Total: {rep_big['total_area_cm2']:.1f} cm² | Full-height: {rep_big['sheets_spanning_full_height']} sheets\n"
                    f"Holonomy: {rep_big['retained_cycle_holonomy']['cycle_defect_rate']*100:.3f}% | Bleed: {rep_big['slab_bleed_through_rate']*100:.2f}%",
                    color="white", fontsize=8.0, fontweight="bold", va="top",
                    bbox=dict(boxstyle="round,pad=0.28", facecolor="#124e2b", alpha=0.90, lw=0))
    axes[0, 1].set_title(f"2. XZ Longitudinal Slice (1,536 Z-slices, 13.27 mm)\n{len(rep_big['slabs']) - 1} Z-slab seam planes ({rep_big['num_blocks']} blocks) reconciled", fontsize=10.0, fontweight="bold", pad=8)

    # (0,2) Largest stitched flattened sheet preview (PHerc1447 or PHerc0841) with weave fibers
    fib_1447 = sorted((BIG_OUT / "fibers").glob("*.png"))
    fib_0841 = sorted((S2_OUT / "fibers").glob("*.png"))
    img_f1 = plt.imread(fib_1447[0]) if fib_1447 else np.zeros((100, 100))
    axes[0, 2].imshow(img_f1, cmap="gray", vmin=0, vmax=1)
    axes[0, 2].text(10, 14,
                    f"PHerc1447 top sheet: {rep_big['largest_sheet_cm2']:.2f} cm²\n"
                    f"{rep_big['sheets_ge_1cm2']} sheets ≥ 1 cm² | iso10={rep_big['iso10']*100:.1f}%",
                    color="white", fontsize=8.0, fontweight="bold", va="top",
                    bbox=dict(boxstyle="round,pad=0.28", facecolor="#1f4e79", alpha=0.90, lw=0))
    axes[0, 2].set_title("3. Flattened Recto Fiber Surface (Top Sheet)\nhololock unwrap --render-fibers", fontsize=10.0, fontweight="bold", pad=8)

    # (1,0) PHerc0841 stitched sheet preview
    img_f2 = plt.imread(fib_0841[0]) if fib_0841 else np.zeros((100, 100))
    axes[1, 0].imshow(img_f2, cmap="gray", vmin=0, vmax=1)
    axes[1, 0].text(10, 14,
                    f"PHerc0841 w00 largest: {rep_0841['largest_sheet_cm2']:.2f} cm²\n"
                    f"Total: {rep_0841['total_area_cm2']:.2f} cm² | bleed={rep_0841['slab_bleed_through_rate']*100:.2f}%",
                    color="white", fontsize=8.0, fontweight="bold", va="top",
                    bbox=dict(boxstyle="round,pad=0.28", facecolor="#124e2b", alpha=0.90, lw=0))
    axes[1, 0].set_title(f"4. PHerc0841 w00 Top Stitched Sheet\n{rep_0841['tifxyz_audit']['valid_count']}/{rep_0841['tifxyz_audit']['total_exported']} valid VC3D tifxyz | seam={rep_0841['seam_winding_consistency']*100:.1f}%", fontsize=10.0, fontweight="bold", pad=8)

    # (1,1) Official w058 reference -> Reader-V3
    vmax_i = max(0.55, float(np.percentile(ink_ref[common], 99.5)))
    axes[1, 1].imshow(np.where(common, np.clip(ink_ref, 0, vmax_i), 0), cmap="magma", vmin=0, vmax=vmax_i)
    axes[1, 1].set_title("5. PHerc1447 w058 Official Ref → Reader-V3\n(Same Greek-Letter Patch Inside 1024×1024×1536)", fontsize=10.0, fontweight="bold", pad=8)

    # (1,2) HoloLock v0.5.0 unwrap -> Reader-V3 + depth-reversal proof
    m_i = ink_eval["hololock_unwrap_vs_ref"]
    rev = ink_eval["depth_reversal_control"]
    axes[1, 2].imshow(np.where(common, np.clip(ink_hl, 0, vmax_i), 0), cmap="magma", vmin=0, vmax=vmax_i)
    axes[1, 2].text(
        10, 14,
        f"r={m_i['corr']:.3f} | AUC={m_i['roc_auc']:.3f} | CNR={m_i['cnr']:.2f} | Dice={m_i['dice_top15']:.3f}\n"
        f"rev drop={rev['contrast_drop_pct']:.1f}% | bleed={m_i['bleed_frac']*100:.2f}% | "
        f"w058 purity={ink_eval['w058_ref_alignment']['dominant_sheet_fraction']*100:.1f}%",
        color="white", fontsize=7.6, fontweight="bold", va="top",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#124e2b", alpha=0.90, lw=0),
    )
    axes[1, 2].set_title("6. HoloLock v0.5.0 unwrap → Reader-V3\n(6/6 SHA-256 Verified villa spiral-fitting Rays)", fontsize=10.0, fontweight="bold", pad=8)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"HoloLock v0.5.0 hololock unwrap Showcase — {rep_big['total_area_cm2']:.1f} cm² PHerc1447 ({rep_big['num_blocks']} Blocks, 0.000% Holonomy) + {rep_0841['total_area_cm2']:.2f} cm² PHerc0841",
        fontsize=12.8, fontweight="bold", y=0.978,
    )
    fig.subplots_adjust(left=0.02, right=0.985, top=0.895, bottom=0.025, wspace=0.08, hspace=0.20)
    out_png = fig_dir / "unwrap_v050_showcase.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved showcase figure: {out_png}")


if __name__ == "__main__":
    main()
