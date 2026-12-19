"""Forward-vs-Reversed CT-layer-order control (Dec 2026 First Letters validation standard).

Evaluates single-direction `Reader-V3` (`both_directions=False`) on the true recto normal
stack vs the exact depth-reversed stack (`stack[::-1]`): real physical recto ink collapses
sharply when layer order is reversed, whereas 2D surface-texture artifacts persist.

Tested on BOTH unseen inked scrolls (`PHerc1447 w058` and `PHerc0841 w00`).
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
from scipy.ndimage import map_coordinates

os.environ.setdefault("OMP_NUM_THREADS", "4")
ROOT = Path(__file__).resolve().parents[1]
_env_src = os.environ.get("HOLOLOCK_SRC")
if _env_src:
    sys.path.insert(0, _env_src)
if str(ROOT / "src") not in sys.path:
    sys.path.append(str(ROOT / "src"))
sys.path.append(str(ROOT))

from ink_eval.reader_v3 import infer_reader_v3, load_reader_v3
from ink_eval.recto_snap import sample_17_layer_isotropic_voronoi
from stitch.multi_slab import stitch_multislab
from scripts.run_wave_c_ink_knockout import DRIVE_DATA, MODEL_PATH, compute_ink_metrics


def _eval_scroll(name, model, dev, vol_name, meta_name, sv_name, w_dir_name, full_hw, ref_center, use_ak=False):
    vol = np.load(DRIVE_DATA / vol_name)
    ct, m7 = vol["ct"], vol["m7"]
    meta = json.loads((DRIVE_DATA / meta_name).read_text())
    umb = np.array(meta["umbilicus_data"]["local_xy_at_z"], dtype=np.float64)
    lo = np.array(meta["lo_xyz"], dtype=np.float32)

    st = stitch_multislab(
        name, ct, m7, umb, lo, float(meta["voxel_um"]),
        slab_z=320, overlap_z=96, cell_stride=6, mesh_step_vx=3.0, out_dir=None,
    )
    r_npz = np.load(DRIVE_DATA / sv_name)
    r0, r1, c0, c1 = int(r_npz["r0"]), int(r_npz["r1"]), int(r_npz["c0"]), int(r_npz["c1"])
    ref_sv = r_npz["sv"]
    r_lo = max(0, ref_center - 8)
    ref_17 = ref_sv[r_lo : r_lo + 17]

    wd = DRIVE_DATA / w_dir_name
    wx, wy, wz = tifffile.imread(wd / "x.tif"), tifffile.imread(wd / "y.tif"), tifffile.imread(wd / "z.tif")
    rr, cc = np.meshgrid(
        np.linspace(r0, r1 - 1, 512) * (wx.shape[0] - 1) / float(full_hw[0] - 1),
        np.linspace(c0, c1 - 1, 512) * (wx.shape[1] - 1) / float(full_hw[1] - 1),
        indexing="ij",
    )
    qx = map_coordinates(wx, [rr, cc], order=1, mode="nearest") - lo[0]
    qy = map_coordinates(wy, [rr, cc], order=1, mode="nearest") - lo[1]
    qz = map_coordinates(wz, [rr, cc], order=1, mode="nearest") - lo[2]
    q_xyz = np.stack([qx, qy, qz], axis=-1).astype(np.float32)
    in_roi = (qx >= 4) & (qx < ct.shape[2] - 4) & (qy >= 4) & (qy < ct.shape[1] - 4) & (qz >= 4) & (qz < ct.shape[0] - 4)
    q_xyz[~in_roi] = -1.0

    # Sample HoloLock same-sheet MLS isotropic Voronoi-clamped 17-layer stack (no snap + recto snap)
    sv_hl, val_hl, snap_stats = sample_17_layer_isotropic_voronoi(
        ct, q_xyz, st["pos"], st["nrm"], st["sid"], adaptive_clamp=True, recto_snap=True, use_mls=True
    )
    common = val_hl & in_roi

    # Reference dual-direction anchor (or 2.4um answer key!)
    ink_ref_both = infer_reader_v3(model, dev, ref_17, valid_mask=common, both_directions=True)
    ref_target = (np.load(DRIVE_DATA / "pherc0841_w00_2p4um_crop512.npy").astype(np.float32) / 255.0) if use_ak else ink_ref_both

    # Physical outward->inward order matches ScrollPrize ref_sv; reversed order is inward->outward
    r_true = infer_reader_v3(model, dev, ref_17, valid_mask=common, both_directions=False)
    r_rev = infer_reader_v3(model, dev, ref_17[::-1].copy(), valid_mask=common, both_directions=False)
    h_true = infer_reader_v3(model, dev, sv_hl[::-1].copy(), valid_mask=common, both_directions=False)
    h_rev = infer_reader_v3(model, dev, sv_hl, valid_mask=common, both_directions=False)
    true_dir = "outward->inward"

    m_rt = compute_ink_metrics(r_true, ref_target, common)
    m_rr = compute_ink_metrics(r_rev, ref_target, common)
    m_ht = compute_ink_metrics(h_true, ref_target, common)
    m_hr = compute_ink_metrics(h_rev, ref_target, common)

    # Drop ratios (mean prob above 0.25 and stroke energy on ref foreground!)
    thr = float(np.percentile(ref_target[common], 88))
    fg = common & (ref_target >= thr)
    res = {
        "scroll": name,
        "true_dir": true_dir,
        "snap_stats": snap_stats,
        "ref_true_order": {**m_rt, "fg_mean_prob": round(float(r_true[fg].mean()), 4), "all_mean_prob": round(float(r_true[common].mean()), 4)},
        "ref_reversed_order": {**m_rr, "fg_mean_prob": round(float(r_rev[fg].mean()), 4), "all_mean_prob": round(float(r_rev[common].mean()), 4)},
        "hololock_true_order": {**m_ht, "fg_mean_prob": round(float(h_true[fg].mean()), 4), "all_mean_prob": round(float(h_true[common].mean()), 4)},
        "hololock_reversed_order": {**m_hr, "fg_mean_prob": round(float(h_rev[fg].mean()), 4), "all_mean_prob": round(float(h_rev[common].mean()), 4)},
        "hololock_fg_contrast_drop_pct": round(100.0 * (1.0 - float(h_rev[fg].mean()) / max(1e-6, float(h_true[fg].mean()))), 1),
    }
    return res, ref_target, h_true, h_rev, r_true, r_rev, common


def main() -> None:
    model, dev = load_reader_v3(MODEL_PATH)
    r1, t1, ht1, hr1, rt1, rr1, c1 = _eval_scroll(
        "PHerc1447_w058", model, dev,
        "PHerc1447_w058_768.npz", "PHerc1447_w058_768_meta.json",
        "pherc1447_w058_ref_sv.npz", "pherc1447_w058_tifxyz",
        (4580, 8080), ref_center=15, use_ak=False,
    )
    r2, t2, ht2, hr2, rt2, rr2, c2 = _eval_scroll(
        "PHerc0841_w00", model, dev,
        "PHerc0841_w00_roi.npz", "PHerc0841_w00_roi_meta.json",
        "pherc0841_w00_ref_sv.npz", "pherc0841_w00_tifxyz",
        (4220, 4760), ref_center=14, use_ak=True,
    )

    out_json = ROOT / "benchmarks" / "depth_reversal_control.json"
    out_json.write_text(json.dumps({"PHerc1447_w058": r1, "PHerc0841_w00": r2}, indent=2))
    print(json.dumps({"PHerc1447_w058": r1, "PHerc0841_w00": r2}, indent=2))

    # Plot 2x4 Forward-vs-Reversed Control Figure
    fig, axes = plt.subplots(2, 4, figsize=(17.2, 8.8), dpi=150)
    rows = [
        ("PHerc1447 w058 (8.64 µm)", r1, rt1, rr1, ht1, hr1, c1),
        ("PHerc0841 w00 (9.37 µm)", r2, rt2, rr2, ht2, hr2, c2),
    ]
    for ri, (label, rep, r_t, r_r, h_t, h_r, cm) in enumerate(rows):
        vmax = max(0.50, float(np.percentile(r_t[cm], 99.5)))
        panels = [
            (r_t, f"Ref — True Order\nFG={rep['ref_true_order']['fg_mean_prob']:.3f} | AUC={rep['ref_true_order']['roc_auc']:.3f}", "#4a235a"),
            (r_r, f"Ref — Reversed Order\nFG={rep['ref_reversed_order']['fg_mean_prob']:.3f} | AUC={rep['ref_reversed_order']['roc_auc']:.3f}", "#7a2020"),
            (h_t, f"HoloLock — True Order\nFG={rep['hololock_true_order']['fg_mean_prob']:.3f} | AUC={rep['hololock_true_order']['roc_auc']:.3f}", "#124e2b"),
            (h_r, f"HoloLock — Reversed Order\nFG={rep['hololock_reversed_order']['fg_mean_prob']:.3f} | AUC={rep['hololock_reversed_order']['roc_auc']:.3f}", "#7a2020"),
        ]
        for ci, (img, ttl, fc) in enumerate(panels):
            ax = axes[ri, ci]
            ax.imshow(np.where(cm, np.clip(img, 0, vmax), 0), cmap="magma", vmin=0, vmax=vmax)
            ax.set_title(ttl, fontsize=9.8, fontweight="bold", pad=5, color=fc)
            ax.set_xticks([]); ax.set_yticks([])
            if ci == 0:
                ax.set_ylabel(label, fontsize=10.5, fontweight="bold")
    fig.suptitle(
        "Forward vs Reversed CT-Layer-Order Control (Reader-V3 Single-Direction, Zero-Training Recto Snap + Voronoi Clamp)",
        fontsize=13.0, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.945])
    out_png = ROOT / "docs" / "figures_v2" / "depth_reversal_control.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
