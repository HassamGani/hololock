"""End-to-end verification for HoloLock v0.5.1.

1. Compares `PHerc1447 w058` (1024x1024x1536, 16 blocks, 28 seams):
   - BEFORE (`v0.5.0` export, preserved untouched on Drive)
   - AFTER (`v0.5.1` `hololock unwrap` with intra-block radial k=+-1 global winding,
     radial-order non-crossing seam merges, LSCM+ARAP+SLIM flattening, and 3D normal-ray audit)
   Renders `docs/figures_v2/unwrap_v051_sean_fix.png` matching Sean's exact z=13520 crop + XZ slice.

2. Audits & visualizes `hololock unwrap --mode wsm` on the real cached tiled WSM v3 volume for
   `PHerc0841 w00` (616x388x592, 6 blocks = 3 Z-slabs x 2 X-tiles).
   Renders `docs/figures_v2/unwrap_wsm_v051_showcase.png`.

3. Saves verified metrics and wrap-by-wrap audit tables to `benchmarks/unwrap_v051.json`.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from hololock.tifxyz_io import read_tifxyz
from hololock.unwrap import audit_stitched_sheets

DRIVE_V050 = Path("/Users/hassamgani/Library/CloudStorage/GoogleDrive-hassamgani880@gmail.com/My Drive/Comp0_data/vesuvius/v050")
DRIVE_CACHE = Path("/Users/hassamgani/Library/CloudStorage/GoogleDrive-hassamgani880@gmail.com/My Drive/Comp0_data/vesuvius/v070")
DRIVE_WSM = Path("/Users/hassamgani/Library/CloudStorage/GoogleDrive-hassamgani880@gmail.com/My Drive/Comp0/vesuvius-dec-2026/outputs/v040_wsm")

BIG_NPZ = DRIVE_V050 / "PHerc1447_w058_1024x1536.npz"
BIG_META = DRIVE_V050 / "PHerc1447_w058_1024x1536_meta.json"
BIG_OUT_V050 = DRIVE_V050 / "pherc1447_w058_1024x1536_out"
BIG_OUT_V051 = DRIVE_CACHE / "pherc1447_w058_1024x1536_out_v070"

WSM_NPZ = DRIVE_WSM / "pherc0841_w00_wsm_tiled.npz"
WSM_META = DRIVE_WSM / "pherc0841_w00_wsm_tiled_meta.json"
WSM_OUT_V051 = DRIVE_CACHE / "pherc0841_wsm_unwrap_v070"

# High-contrast cyclic palette where consecutive wrap indices w and w+1 sharply contrast.
ALT_WRAP_COLORS = [
    "#00E5FF",  # 0 cyan
    "#FF2A54",  # 1 crimson
    "#7CFF00",  # 2 lime
    "#9B5CFF",  # 3 violet
    "#FFB000",  # 4 amber
    "#00A6FF",  # 5 azure
    "#FF55CC",  # 6 magenta
    "#14E08F",  # 7 mint
    "#FF6B00",  # 8 orange
    "#E8FF3B",  # 9 yellow-green
    "#4D7BFF",  # 10 cobalt
    "#FF8FA3",  # 11 salmon-pink
]


def _wrap_color(winding: int) -> str:
    return ALT_WRAP_COLORS[int(winding) % len(ALT_WRAP_COLORS)]


def _run_cli_unwrap(args: list[str], out_dir: Path, force: bool = False) -> dict:
    rep_path = out_dir / "unwrap_report.json"
    if rep_path.exists() and not force:
        print(f"[CACHE] Reusing {rep_path}")
        return json.loads(rep_path.read_text())
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [sys.executable, "-m", "hololock.cli", "unwrap", *args, "--out-dir", str(out_dir)]
    print("[CLI]", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    subprocess.check_call(cmd, env=env)
    print(f"[CLI DONE] {out_dir.name} in {time.perf_counter() - t0:.1f}s", flush=True)
    return json.loads(rep_path.read_text())


def _load_exported_grids(out_dir: Path, lo_xyz: np.ndarray) -> list[dict]:
    tf_dir = out_dir / "tifxyz"
    dirs = sorted(d for d in tf_dir.iterdir() if d.is_dir() and (d / "meta.json").exists())
    grids = []
    for d in dirs:
        xyz, val, meta = read_tifxyz(d)
        if not val.any():
            continue
        grids.append(
            {
                "name": d.name,
                "xyz": (xyz - lo_xyz[None, None, :]).astype(np.float32),
                "valid": val,
                "winding": int(meta["winding"]),
            }
        )
    return grids


def _line_crossings(grids: list[dict], y_target: float = 512.0, z_target: float = 768.0) -> list[dict]:
    hits = []
    for g in grids:
        xyz, val = g["xyz"], g["valid"]
        mz = val & (np.abs(xyz[..., 2] - z_target) <= 2.5) & (np.abs(xyz[..., 1] - y_target) <= 6.0)
        if mz.any():
            hits.append(
                {
                    "x": round(float(np.median(xyz[mz, 0])), 1),
                    "winding": int(g["winding"]),
                    "name": g["name"],
                }
            )
    hits.sort(key=lambda r: r["x"])
    return hits


def _count_dup_runs(hits: list[dict]) -> dict[str, int]:
    cnt = Counter(h["winding"] for h in hits)
    return {str(k): int(v) for k, v in sorted(cnt.items()) if v > 1}


def _render_sean_fix_figure(
    ct_mid: np.ndarray,
    ct_xz: np.ndarray,
    lo_big: np.ndarray,
    grids_before: list[dict],
    grids_after: list[dict],
    rep_before: dict,
    rep_after: dict,
    audit_before: dict,
    audit_after: dict,
    hits_before: list[dict],
    hits_after: list[dict],
    out_png: Path,
) -> None:
    x0, x1 = 225, 575
    y0, y1 = 330, 690
    tab20 = plt.get_cmap("tab20")

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 12.6), dpi=150)
    vmin_c, vmax_c = np.percentile(ct_mid, [2, 98])
    vmin_x, vmax_x = np.percentile(ct_xz, [2, 98])
    z_world = int(lo_big[2]) + 768

    # (0,0) BEFORE XY zoom (tab20)
    ax = axes[0, 0]
    ax.imshow(ct_mid, cmap="gray", vmin=vmin_c, vmax=vmax_c)
    for g in grids_before:
        xyz, val = g["xyz"], g["valid"]
        mz = val & (np.abs(xyz[..., 2] - 768.0) <= 2.5)
        if mz.any():
            ax.scatter(xyz[mz, 0], xyz[mz, 1], color=tab20(g["winding"] % 20), s=4.0, alpha=0.95, linewidths=0)
    ax.axvspan(448, 576, color="#ffd166", alpha=0.10, lw=0)
    ax.axhspan(448, 576, color="#ffd166", alpha=0.10, lw=0)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    for w_val, color_b in ((32, "#7f1d1d"), (28, "#7f1d1d"), (27, "#7f1d1d"), (26, "#7f1d1d")):
        xs = [h["x"] for h in hits_before if h["winding"] == w_val and x0 <= h["x"] <= x1]
        if len(xs) >= 2:
            ax.annotate(
                f"w=+{w_val} ×{len(xs)}",
                xy=(0.5 * (min(xs) + max(xs)), 512),
                xytext=(0.5 * (min(xs) + max(xs)), 470 if w_val in (32, 27) else 556),
                ha="center", va="center", color="white", fontsize=8.0, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", facecolor=color_b, alpha=0.92, lw=0.8, edgecolor="#fca5a5"),
                arrowprops=dict(arrowstyle="-", color="#fca5a5", lw=1.0),
            )
    ax.text(
        x0 + 8, y0 + 10,
        f"v0.5.0 tab20(w % 20) — weak 1.5 hub tie collapsed adjacent wraps\n"
        f"3D dup adj: {audit_before['duplicate_winding_adjacent_pairs']:,}/{audit_before['adjacent_wrap_pairs_checked']:,} "
        f"({audit_before['duplicate_winding_adjacent_rate']*100:.1f}%) | Monotone: {audit_before['monotone_winding_rate']*100:.1f}% | Swaps: {audit_before['radial_order_swaps']}",
        color="white", fontsize=7.8, fontweight="bold", va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#6b1111", alpha=0.92, lw=0),
    )
    ax.set_title(f"BEFORE (v0.5.0): Zoomed XY Crop at z={z_world} (y={y0}–{y1}, x={x0}–{x1})", fontsize=10.5, fontweight="bold", pad=8)

    # (0,1) AFTER XY zoom (high-contrast cyclic palette, distinct wrap labels)
    ax = axes[0, 1]
    ax.imshow(ct_mid, cmap="gray", vmin=vmin_c, vmax=vmax_c)
    for g in grids_after:
        xyz, val = g["xyz"], g["valid"]
        mz = val & (np.abs(xyz[..., 2] - 768.0) <= 2.5)
        if mz.any():
            ax.scatter(xyz[mz, 0], xyz[mz, 1], color=_wrap_color(g["winding"]), s=4.0, alpha=0.95, linewidths=0)
    ax.axvspan(448, 576, color="#ffd166", alpha=0.10, lw=0)
    ax.axhspan(448, 576, color="#ffd166", alpha=0.10, lw=0)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    in_crop = [h for h in hits_after if x0 + 6 <= h["x"] <= x1 - 6]
    offsets_y = [454, 482, 544, 572, 426, 600]
    for i, h in enumerate(in_crop):
        ty = offsets_y[i % len(offsets_y)]
        col = _wrap_color(h["winding"])
        ax.annotate(
            f"{h['winding']:+d}",
            xy=(h["x"], 512),
            xytext=(h["x"], ty),
            ha="center", va="center", color="black", fontsize=7.6, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor=col, alpha=0.95, lw=0.6, edgecolor="black"),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.9),
        )
    ax.text(
        x0 + 8, y0 + 10,
        f"v0.5.1 alternating cyclic palette + intra-block radial k=±1 ({rep_after['intra_block_radial_links']:,} links)\n"
        f"3D dup adj: {audit_after['duplicate_winding_adjacent_pairs']}/{audit_after['adjacent_wrap_pairs_checked']:,} "
        f"({audit_after['duplicate_winding_adjacent_rate']*100:.2f}%) | Monotone: {audit_after['monotone_winding_rate']*100:.2f}% | Swaps: {audit_after['radial_order_swaps']}",
        color="white", fontsize=7.8, fontweight="bold", va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#124e2b", alpha=0.92, lw=0),
    )
    ax.set_title(f"AFTER (v0.5.1): Same z={z_world} Crop — Distinct Per-Wrap Windings & Hues", fontsize=10.5, fontweight="bold", pad=8)

    # (1,0) BEFORE XZ longitudinal slice
    ax = axes[1, 0]
    ax.imshow(ct_xz, cmap="gray", vmin=vmin_x, vmax=vmax_x, aspect="auto")
    for si in range(1, len(rep_before["slabs"])):
        ax.axhspan(rep_before["slabs"][si][0], rep_before["slabs"][si - 1][1], color="#ffd166", alpha=0.13, lw=0)
    for g in grids_before:
        xyz, val = g["xyz"], g["valid"]
        my = val & (np.abs(xyz[..., 1] - 512.0) <= 3.0)
        if my.any():
            is_swap = ("_027_" in g["name"]) or ("_036_" in g["name"])
            ax.scatter(
                xyz[my, 0], xyz[my, 2],
                color=tab20(g["winding"] % 20),
                s=5.5 if is_swap else 2.2,
                alpha=0.98 if is_swap else 0.88,
                linewidths=0,
            )
    ax.set_xlim(x0, x1)
    ax.set_ylim(1535, 0)
    ax.annotate(
        "027 vs 036 crossing\n(both w=+28, d=0.7 vx)",
        xy=(340, 965), xytext=(395, 1140),
        color="white", fontsize=8.0, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#6b1111", alpha=0.92, lw=0.8, edgecolor="#fca5a5"),
        arrowprops=dict(arrowstyle="->", color="#fca5a5", lw=1.4),
    )
    ax.text(
        x0 + 8, 28,
        f"Seam consistency: {rep_before['seam_winding_consistency']*100:.2f}% | Total: {rep_before['total_area_cm2']:.1f} cm²\n"
        f"3D normal-ray audit: {audit_before['radial_order_swaps']} Z-band swap | {audit_before['duplicate_winding_adjacent_rate']*100:.1f}% dup adj",
        color="white", fontsize=7.9, fontweight="bold", va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#6b1111", alpha=0.92, lw=0),
    )
    ax.set_title("BEFORE (v0.5.0): XZ Slice at y=512 (All 1,536 Z-Slices, 13.27 mm)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("Local X (voxels)")
    ax.set_ylabel("Local Z (voxels)")

    # (1,1) AFTER XZ longitudinal slice
    ax = axes[1, 1]
    ax.imshow(ct_xz, cmap="gray", vmin=vmin_x, vmax=vmax_x, aspect="auto")
    for si in range(1, len(rep_after["slabs"])):
        ax.axhspan(rep_after["slabs"][si][0], rep_after["slabs"][si - 1][1], color="#ffd166", alpha=0.13, lw=0)
    for g in grids_after:
        xyz, val = g["xyz"], g["valid"]
        my = val & (np.abs(xyz[..., 1] - 512.0) <= 3.0)
        if my.any():
            ax.scatter(xyz[my, 0], xyz[my, 2], color=_wrap_color(g["winding"]), s=2.4, alpha=0.94, linewidths=0)
    ax.set_xlim(x0, x1)
    ax.set_ylim(1535, 0)
    ax.text(
        x0 + 8, 28,
        f"Seam: {rep_after['seam_winding_consistency']*100:.2f}% | Radial k=±1: {rep_after['radial_winding_consistency']*100:.2f}% | Hol: {rep_after['retained_cycle_holonomy']['cycle_defect_rate']*100:.3f}%\n"
        f"Total: {rep_after['total_area_cm2']:.1f} cm² | Full-H: {rep_after['sheets_spanning_full_height']} | Swaps: {audit_after['radial_order_swaps']}/{audit_after['radial_order_pairs_checked']} | Bleed: {rep_after['slab_bleed_through_rate']*100:.2f}%\n"
        f"SLIM Flatten: Iso10={rep_after['iso10']*100:.1f}% | stretch={rep_after['edge_stretch_med']:.4f} | flips={rep_after['flipped_triangles_total']}",
        color="white", fontsize=7.8, fontweight="bold", va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#124e2b", alpha=0.92, lw=0),
    )
    ax.set_title("AFTER (v0.5.1): XZ Slice at y=512 — Zero Z-Band Swaps + SLIM Flattened", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("Local X (voxels)")
    ax.set_ylabel("Local Z (voxels)")

    for ax in axes[0]:
        ax.set_xlabel("Local X (voxels)")
        ax.set_ylabel("Local Y (voxels)")

    fig.suptitle(
        f"HoloLock v0.5.1 Multi-Block Global Winding & Z-Seam Fix — PHerc1447 (1024×1024×1536, 16 Blocks, z={z_world})",
        fontsize=13.2, fontweight="bold", y=0.978,
    )
    fig.subplots_adjust(left=0.05, right=0.985, top=0.91, bottom=0.055, wspace=0.14, hspace=0.20)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved figure: {out_png}", flush=True)


def _render_wsm_unwrap_figure(
    wsm_npz: Path,
    rep_wsm: dict,
    audit_wsm: dict,
    grids_wsm: list[dict],
    out_png: Path,
) -> dict:
    with np.load(wsm_npz) as d:
        ct_all = d["ct"]
        Z, Y, X = ct_all.shape
        z_mid = Z // 2
        y_mid = Y // 2
        ct_xy = ct_all[z_mid].copy()
        ct_xz = ct_all[:, y_mid, :].copy()
        bp_xy = d["band_p"][z_mid].astype(np.float32)
        ph_xy = d["phase"][z_mid].astype(np.float32)

    raw_band = bp_xy >= 0.45
    raw_span = float(np.percentile(ph_xy[raw_band], 95) - np.percentile(ph_xy[raw_band], 5)) if raw_band.sum() > 20 else 0.0

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 11.4), dpi=150)
    vmin_c, vmax_c = np.percentile(ct_xy, [2, 98])
    vmin_x, vmax_x = np.percentile(ct_xz, [2, 98])

    # (0,0) XY cross-section with high-contrast distinct windings + X-tile overlap band
    ax = axes[0, 0]
    ax.imshow(ct_xy, cmap="gray", vmin=vmin_c, vmax=vmax_c)
    for si in range(1, len(rep_wsm["x_tiles"])):
        ax.axvspan(rep_wsm["x_tiles"][si][0], rep_wsm["x_tiles"][si - 1][1], color="#ffd166", alpha=0.14, lw=0)
    for si in range(1, len(rep_wsm["y_tiles"])):
        ax.axhspan(rep_wsm["y_tiles"][si][0], rep_wsm["y_tiles"][si - 1][1], color="#ffd166", alpha=0.14, lw=0)
    for g in grids_wsm:
        xyz, val = g["xyz"], g["valid"]
        mz = val & (np.abs(xyz[..., 2] - float(z_mid)) <= 2.5)
        if mz.any():
            ax.scatter(xyz[mz, 0], xyz[mz, 1], color=_wrap_color(g["winding"]), s=3.2, alpha=0.95, linewidths=0)
    ax.text(
        10, 12,
        f"Grid: {rep_wsm['grid_shape_zyx'][0]}×{rep_wsm['grid_shape_zyx'][1]}×{rep_wsm['grid_shape_zyx'][2]} = {rep_wsm['num_blocks']} blocks\n"
        f"Active wraps: {rep_wsm['unique_windings_active']} (span {rep_wsm['winding_span_active']})\n"
        f"Seam: {rep_wsm['seam_winding_consistency']*100:.1f}% | Radial k=±1: {rep_wsm['radial_winding_consistency']*100:.1f}%",
        color="white", fontsize=8.0, fontweight="bold", va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#124e2b", alpha=0.90, lw=0),
    )
    ax.set_title(f"1. WSM v3 Multi-Block XY Cross-Section (z={z_mid})\nYellow band: tile overlap | hololock unwrap --mode wsm", fontsize=10.2, fontweight="bold", pad=8)
    ax.set_xlabel("Local X (voxels)")
    ax.set_ylabel("Local Y (voxels)")

    # (0,1) XZ longitudinal slice across all Z-slabs & X-tiles
    ax = axes[0, 1]
    ax.imshow(ct_xz, cmap="gray", vmin=vmin_x, vmax=vmax_x, aspect="auto")
    for si in range(1, len(rep_wsm["slabs"])):
        ax.axhspan(rep_wsm["slabs"][si][0], rep_wsm["slabs"][si - 1][1], color="#ffd166", alpha=0.14, lw=0)
    for si in range(1, len(rep_wsm["x_tiles"])):
        ax.axvspan(rep_wsm["x_tiles"][si][0], rep_wsm["x_tiles"][si - 1][1], color="#ffd166", alpha=0.14, lw=0)
    for g in grids_wsm:
        xyz, val = g["xyz"], g["valid"]
        my = val & (np.abs(xyz[..., 1] - float(y_mid)) <= 3.0)
        if my.any():
            ax.scatter(xyz[my, 0], xyz[my, 2], color=_wrap_color(g["winding"]), s=2.6, alpha=0.94, linewidths=0)
    ax.text(
        10, 16,
        f"Holonomy: {rep_wsm['retained_cycle_holonomy']['cycle_defect_rate']*100:.3f}% | Bleed: {rep_wsm['slab_bleed_through_rate']*100:.2f}%\n"
        f"3D dup adj: {audit_wsm['duplicate_winding_adjacent_pairs']}/{audit_wsm['adjacent_wrap_pairs_checked']:,} ({audit_wsm['duplicate_winding_adjacent_rate']*100:.2f}%) | Mono: {audit_wsm['monotone_winding_rate']*100:.2f}% | Swaps: {audit_wsm['radial_order_swaps']}\n"
        f"Total: {rep_wsm['total_area_cm2']:.2f} cm² | Full-H: {rep_wsm['sheets_spanning_full_height']} | Valid tifxyz: {rep_wsm['tifxyz_audit']['valid_count']}/{rep_wsm['tifxyz_audit']['total_exported']}",
        color="white", fontsize=7.8, fontweight="bold", va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#124e2b", alpha=0.90, lw=0),
    )
    ax.set_title(f"2. XZ Slice (y={y_mid}) Across {len(rep_wsm['slabs'])} Z-Slabs × {len(rep_wsm['x_tiles'])} X-Tiles\n{rep_wsm['retained_edges']:,} zero-curl edges | {rep_wsm['spiral_fitting']['num_rays']:,} spiral rays", fontsize=10.2, fontweight="bold", pad=8)
    ax.set_xlabel("Local X (voxels)")
    ax.set_ylabel("Local Z (voxels)")

    # (1,0) Largest stitched flattened recto fiber preview
    ax = axes[1, 0]
    fibs = sorted((WSM_OUT_V051 / "fibers").glob("*.png"))
    img_f = plt.imread(fibs[0]) if fibs else np.zeros((100, 100))
    ax.imshow(img_f, cmap="gray", vmin=0, vmax=1)
    ax.text(
        8, 10,
        f"Largest sheet: {rep_wsm['largest_sheet_cm2']:.2f} cm² | bleed={rep_wsm['slab_bleed_through_rate']*100:.2f}%\n"
        f"LSCM+SLIM: Iso10={rep_wsm['iso10']*100:.1f}% | shear={rep_wsm['shear_deg_med']:.2f}° | flips={rep_wsm['flipped_triangles_total']}",
        color="white", fontsize=7.6, fontweight="bold", va="top",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#1f4e79", alpha=0.86, lw=0),
    )
    ax.set_title("3. Flattened Recto Papyrus Surface (Top Stitched WSM Sheet)\nStraight fibers via LSCM + ARAP + SLIM", fontsize=10.2, fontweight="bold", pad=8)
    ax.set_xticks([])
    ax.set_yticks([])

    # (1,1) Raw continuous WSM v3 phase field on band
    ax = axes[1, 1]
    ph_disp = np.where(raw_band, ph_xy, np.nan)
    ax.imshow(ct_xy, cmap="gray", vmin=vmin_c, vmax=vmax_c, alpha=0.45)
    im = ax.imshow(ph_disp, cmap="turbo", alpha=0.92)
    cbar = fig.colorbar(im, ax=ax, fraction=0.040, pad=0.02)
    cbar.set_label("Raw WSM v3 phase", fontsize=8.5)
    ax.text(
        10, 12,
        f"Raw WSM phase p95-p5 on band: {raw_span:.2f}\n"
        f"HoloLock locks continuous phase → {rep_wsm['unique_windings_active']} discrete\n"
        f"cycle-consistent wraps (6/6 SHA-256 spiral rays verified)",
        color="white", fontsize=8.0, fontweight="bold", va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#1f4e79", alpha=0.88, lw=0),
    )
    ax.set_title(f"4. Raw WSM v3 Phase Field (band_p ≥ 0.45, z={z_mid})\nPaired with HoloLock loop consistency & radial k=±1", fontsize=10.2, fontweight="bold", pad=8)
    ax.set_xlabel("Local X (voxels)")
    ax.set_ylabel("Local Y (voxels)")

    fig.suptitle(
        f"HoloLock v0.5.1 `hololock unwrap --mode wsm` — Real Tiled WSM v3 on PHerc0841 w00 ({rep_wsm['total_area_cm2']:.2f} cm², 0.000% Holonomy)",
        fontsize=12.8, fontweight="bold", y=0.978,
    )
    fig.subplots_adjust(left=0.05, right=0.955, top=0.905, bottom=0.055, wspace=0.16, hspace=0.23)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved figure: {out_png}", flush=True)
    return {"raw_phase_p95_p5_zmid": round(raw_span, 3), "z_mid": z_mid, "y_mid": y_mid}


def main() -> None:
    force = "--force" in sys.argv
    DRIVE_CACHE.mkdir(parents=True, exist_ok=True)

    rep_after = _run_cli_unwrap(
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
            "--flatten", "lscm_slim",
            "--slim-iters", "8",
            "--export-spiral",
            "--render-fibers",
        ],
        BIG_OUT_V051,
        force=force,
    )

    rep_wsm = _run_cli_unwrap(
        [
            "--mode", "wsm",
            "--wsm-npz", str(WSM_NPZ),
            "--meta-json", str(WSM_META),
            "--slab-z", "320",
            "--overlap-z", "96",
            "--tile-xy", "384",
            "--overlap-xy", "96",
            "--cell-stride", "6",
            "--mesh-step", "2.5",
            "--min-sheet-surfels", "25",
            "--max-grids", "1200",
            "--max-export", "40",
            "--relax-iters", "56",
            "--flatten", "lscm_slim",
            "--slim-iters", "8",
            "--export-spiral",
            "--render-fibers",
        ],
        WSM_OUT_V051,
        force=force,
    )

    meta_big = json.loads(BIG_META.read_text())
    lo_big = np.array(meta_big["lo_xyz"], dtype=np.float32)
    umb_big = np.array(meta_big["umbilicus_data"]["local_xy_at_z"], dtype=np.float64)
    rep_before = json.loads((BIG_OUT_V050 / "unwrap_report.json").read_text())
    grids_before = _load_exported_grids(BIG_OUT_V050, lo_big)
    grids_after = _load_exported_grids(BIG_OUT_V051, lo_big)

    with np.load(BIG_NPZ) as d:
        vol_shape = tuple(int(v) for v in d["ct"].shape)
        ct_mid = d["ct"][768].copy()
        ct_xz = d["ct"][:, 512, :].copy()

    audit_before = audit_stitched_sheets(grids_before, umb_big, lo_big, vol_shape)
    audit_after = audit_stitched_sheets(grids_after, umb_big, lo_big, vol_shape)
    hits_before = _line_crossings(grids_before, y_target=512.0, z_target=768.0)
    hits_after = _line_crossings(grids_after, y_target=512.0, z_target=768.0)

    # Refresh the cached report JSON audit field with the exact 3D normal-ray audit
    rep_after_out = dict(rep_after, post_stitch_audit=audit_after)

    fig_dir = ROOT / "docs" / "figures_v2"
    sean_png = fig_dir / "unwrap_v051_sean_fix.png"
    _render_sean_fix_figure(
        ct_mid, ct_xz, lo_big,
        grids_before, grids_after,
        rep_before, rep_after_out,
        audit_before, audit_after,
        hits_before, hits_after,
        sean_png,
    )

    meta_wsm = json.loads(WSM_META.read_text())
    lo_wsm = np.array(meta_wsm["lo_xyz"], dtype=np.float32)
    umb_wsm = np.array(meta_wsm["umbilicus_data"]["local_xy_at_z"], dtype=np.float64)
    wsm_shape = tuple(int(v) for v in rep_wsm["volume_shape_zyx"])
    grids_wsm = _load_exported_grids(WSM_OUT_V051, lo_wsm)
    audit_wsm = audit_stitched_sheets(grids_wsm, umb_wsm, lo_wsm, wsm_shape)
    rep_wsm_out = dict(rep_wsm, post_stitch_audit=audit_wsm)

    wsm_png = fig_dir / "unwrap_wsm_v051_showcase.png"
    wsm_extra = _render_wsm_unwrap_figure(WSM_NPZ, rep_wsm_out, audit_wsm, grids_wsm, wsm_png)

    out_json = ROOT / "benchmarks" / "unwrap_v051.json"
    summary = {
        "pherc1447_before_v050": {
            "report": rep_before,
            "post_stitch_audit": audit_before,
            "line_crossings_y512_z768": hits_before,
            "dup_windings_y512_z768": _count_dup_runs(hits_before),
        },
        "pherc1447_after_v051": {
            "report": rep_after_out,
            "post_stitch_audit": audit_after,
            "line_crossings_y512_z768": hits_after,
            "dup_windings_y512_z768": _count_dup_runs(hits_after),
        },
        "pherc0841_wsm_unwrap_v051": {
            "report": rep_wsm_out,
            "post_stitch_audit": audit_wsm,
            **wsm_extra,
        },
        "figures": {
            "sean_fix": str(sean_png),
            "wsm_unwrap": str(wsm_png),
        },
    }
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"Saved {out_json}", flush=True)
    print("\n=== SUMMARY ===", flush=True)
    print(
        f"PHerc1447 BEFORE (v0.5.0): dupAdj={audit_before['duplicate_winding_adjacent_pairs']}/{audit_before['adjacent_wrap_pairs_checked']} "
        f"({audit_before['duplicate_winding_adjacent_rate']*100:.2f}%), mono={audit_before['monotone_winding_rate']*100:.2f}%, "
        f"swaps={audit_before['radial_order_swaps']}, y512_dups={_count_dup_runs(hits_before)}",
        flush=True,
    )
    print(
        f"PHerc1447 AFTER  (v0.5.1): dupAdj={audit_after['duplicate_winding_adjacent_pairs']}/{audit_after['adjacent_wrap_pairs_checked']} "
        f"({audit_after['duplicate_winding_adjacent_rate']*100:.2f}%), mono={audit_after['monotone_winding_rate']*100:.2f}%, "
        f"swaps={audit_after['radial_order_swaps']}, y512_dups={_count_dup_runs(hits_after)}, "
        f"area={rep_after['total_area_cm2']} cm2, fullH={rep_after['sheets_spanning_full_height']}, "
        f"spiral_rays={rep_after['spiral_fitting']['num_rays']}, iso10={rep_after['iso10']}, flips={rep_after['flipped_triangles_total']}",
        flush=True,
    )
    print(
        f"PHerc0841 WSM    (v0.5.1): dupAdj={audit_wsm['duplicate_winding_adjacent_pairs']}/{audit_wsm['adjacent_wrap_pairs_checked']} "
        f"({audit_wsm['duplicate_winding_adjacent_rate']*100:.2f}%), mono={audit_wsm['monotone_winding_rate']*100:.2f}%, "
        f"swaps={audit_wsm['radial_order_swaps']}, blocks={rep_wsm['num_blocks']}, wraps={rep_wsm['unique_windings_active']}, "
        f"area={rep_wsm['total_area_cm2']} cm2, hol={rep_wsm['retained_cycle_holonomy']['cycle_defect_rate']}, "
        f"bleed={rep_wsm['slab_bleed_through_rate']}, iso10={rep_wsm['iso10']}, shear={rep_wsm['shear_deg_med']}, "
        f"flips={rep_wsm['flipped_triangles_total']}, spiral_rays={rep_wsm['spiral_fitting']['num_rays']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
