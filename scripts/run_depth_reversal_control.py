"""Forward-vs-Reversed CT-layer-order control (Dec 2026 First Letters validation standard).

Evaluates single-direction `Reader-V3` (`both_directions=False`) on the physical
`outward->inward` order vs the exact reversed `inward->outward` order (`stack[::-1]`):
real recto ink collapses sharply on reversal, whereas 2D surface-texture artifacts persist.

Tested on BOTH unseen prize-allowed scrolls (`PHerc1447 w058` and `PHerc0841 w00`).
Limits CPU concurrency to 2 threads and reads Drive NPZs in-place.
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
import tifffile
import torch
from scipy.ndimage import map_coordinates

torch.set_num_threads(2)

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

    sv_ns, val_ns, _ = sample_17_layer_isotropic_voronoi(
        ct, q_xyz, st["pos"], st["nrm"], st["sid"], adaptive_clamp=True, recto_snap=False, use_mls=True
    )
    sv_sn, val_sn, _ = sample_17_layer_isotropic_voronoi(
        ct, q_xyz, st["pos"], st["nrm"], st["sid"], adaptive_clamp=True, recto_snap=True, use_mls=True
    )
    common = val_ns & val_sn & in_roi

    ink_ref_both = infer_reader_v3(model, dev, ref_17, valid_mask=common, both_directions=True)
    ref_target = (np.load(DRIVE_DATA / "pherc0841_w00_2p4um_crop512.npy").astype(np.float32) / 255.0) if use_ak else ink_ref_both

    # Physical outward->inward order matches ScrollPrize ref_sv; reversed order is inward->outward
    r_fwd = infer_reader_v3(model, dev, ref_17, valid_mask=common, both_directions=False)
    r_rev = infer_reader_v3(model, dev, ref_17[::-1].copy(), valid_mask=common, both_directions=False)
    h_ns_fwd = infer_reader_v3(model, dev, sv_ns[::-1].copy(), valid_mask=common, both_directions=False)
    h_ns_rev = infer_reader_v3(model, dev, sv_ns, valid_mask=common, both_directions=False)
    h_sn_fwd = infer_reader_v3(model, dev, sv_sn[::-1].copy(), valid_mask=common, both_directions=False)
    h_sn_rev = infer_reader_v3(model, dev, sv_sn, valid_mask=common, both_directions=False)

    thr_fg = float(np.percentile(ref_target[common], 88))
    thr_bg = float(np.percentile(ref_target[common], 40))
    fg_m = common & (ref_target >= thr_fg)
    bg_m = common & (ref_target <= thr_bg)

    def _dstats(pred_arr):
        cm = compute_ink_metrics(pred_arr, ref_target, common)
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

    res = {
        "scroll": name,
        "target": "2.4um_answer_key" if use_ak else "ref_dual_dir_reader_v3",
        "ref_true_order": mr_f,
        "ref_reversed_order": mr_r,
        "hololock_nosnap_true_order": mns_f,
        "hololock_nosnap_reversed_order": mns_r,
        "hololock_nosnap_contrast_drop_pct": round(100.0 * (1.0 - mns_r["fg_minus_bg"] / max(1e-6, mns_f["fg_minus_bg"])), 1),
        "hololock_rectosnap_true_order": msn_f,
        "hololock_rectosnap_reversed_order": msn_r,
        "hololock_rectosnap_contrast_drop_pct": round(100.0 * (1.0 - msn_r["fg_minus_bg"] / max(1e-6, msn_f["fg_minus_bg"])), 1),
    }
    return res, r_fwd, r_rev, h_ns_fwd, h_ns_rev, common


def main() -> None:
    hl_commit = os.environ.get("HOLOLOCK_COMMIT", "030fb3f")
    model, dev = load_reader_v3(MODEL_PATH)
    r1, rf1, rr1, hf1, hr1, c1 = _eval_scroll(
        "PHerc1447_w058", model, dev,
        "PHerc1447_w058_768.npz", "PHerc1447_w058_768_meta.json",
        "pherc1447_w058_ref_sv.npz", "pherc1447_w058_tifxyz",
        (4580, 8080), ref_center=15, use_ak=False,
    )
    r2, rf2, rr2, hf2, hr2, c2 = _eval_scroll(
        "PHerc0841_w00", model, dev,
        "PHerc0841_w00_roi.npz", "PHerc0841_w00_roi_meta.json",
        "pherc0841_w00_ref_sv.npz", "pherc0841_w00_tifxyz",
        (4220, 4760), ref_center=14, use_ak=True,
    )

    out_json = ROOT / "benchmarks" / "depth_reversal_control.json"
    out_json.write_text(json.dumps({"hololock_commit": hl_commit, "PHerc1447_w058": r1, "PHerc0841_w00": r2}, indent=2))
    print(json.dumps({"hololock_commit": hl_commit, "PHerc1447_w058": r1, "PHerc0841_w00": r2}, indent=2))

    # Plot 2x4 Forward-vs-Reversed Control Figure with generous vertical spacing
    fig, axes = plt.subplots(2, 4, figsize=(17.2, 9.8), dpi=150)
    rows = [
        ("PHerc1447 w058 (8.64 µm)", r1, rf1, rr1, hf1, hr1, c1),
        ("PHerc0841 w00 (9.37 µm)", r2, rf2, rr2, hf2, hr2, c2),
    ]
    for ri, (label, rp, r_f, r_r, h_f, h_r, cm) in enumerate(rows):
        vmax = max(0.50, float(np.percentile(r_f[cm], 99.5)))
        panels = [
            (r_f, f"Ref — True Order\nFG-BG={rp['ref_true_order']['fg_minus_bg']:.3f} | AUC={rp['ref_true_order']['roc_auc']:.3f}", "#4a235a"),
            (r_r, f"Ref — Reversed Order\nFG-BG={rp['ref_reversed_order']['fg_minus_bg']:.3f} | AUC={rp['ref_reversed_order']['roc_auc']:.3f}", "#7a2020"),
            (h_f, f"HoloLock — True Order\nFG-BG={rp['hololock_nosnap_true_order']['fg_minus_bg']:.3f} | AUC={rp['hololock_nosnap_true_order']['roc_auc']:.3f}", "#124e2b"),
            (h_r, f"HoloLock — Reversed Order\nFG-BG={rp['hololock_nosnap_reversed_order']['fg_minus_bg']:.3f} | AUC={rp['hololock_nosnap_reversed_order']['roc_auc']:.3f}", "#7a2020"),
        ]
        for ci, (img, ttl, fc) in enumerate(panels):
            ax = axes[ri, ci]
            ax.imshow(np.where(cm, np.clip(img, 0, vmax), 0), cmap="magma", vmin=0, vmax=vmax)
            ax.set_title(ttl, fontsize=9.8, fontweight="bold", pad=10, color=fc)
            ax.set_xticks([]); ax.set_yticks([])
            if ci == 0:
                ax.set_ylabel(label, fontsize=10.5, fontweight="bold")
    fig.suptitle(
        "Forward vs Reversed CT-Layer-Order Control (Reader-V3 Single-Direction, Same-Sheet MLS + Voronoi Clamp)",
        fontsize=13.0, fontweight="bold", y=0.975,
    )
    fig.subplots_adjust(left=0.04, right=0.99, top=0.875, bottom=0.025, wspace=0.08, hspace=0.26)
    out_png = ROOT / "docs" / "figures_v2" / "depth_reversal_control.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
