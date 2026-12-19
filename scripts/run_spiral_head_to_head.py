"""Deliverable 2: Direct ScrollPrize/villa spiral-fitting input head-to-head.

Compares four winding-inference ray generators using the exact `winding_inference_crossings`
v1 store schema and `villa/spiral-fitting/winding_supervision.py` residual math (`ray_orientation`,
`get_theta_and_radii`, `unwrap_shifted_radii`, Huber loss):
  1. Raw `scrollprize/winding_surface_model_v3` crossings (`round(phi_192)` + peak bands)
  2. Un-locked `m7` rays (no Hodge holonomy locking or chart partitioning)
  3. `HoloLock --mode m7 --export-spiral`
  4. `HoloLock --mode wsm --export-spiral`

Evaluates two diverse prize-allowed scrolls:
  - `PHerc0841 w00` (616x388x592 real tiled WSM v3 cache on Drive + official w00 mesh)
  - `PHerc0125` (384x384x192, z=[6905,7097] < 13893, real tiled WSM v3 + ATLAS-15k GT wraps)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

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
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from eval.metrics import cluster_gt_patches_into_wraps, compute_cycle_holonomy_defect_rate
from hololock.pipeline import run_hololock
from hololock.spiral import export_spiral
from hololock.unwrap import verify_spiral_dir
from hololock.wsm import _q_to_normal_zyx, load_wsm_npz
from wsm_v3_model import load_wsm_v3

DRIVE_OLD = Path("/Users/hassamgani/Library/CloudStorage/GoogleDrive-hassamgani880@gmail.com/My Drive/Comp0/vesuvius-dec-2026")
DRIVE_V050 = Path("/Users/hassamgani/Library/CloudStorage/GoogleDrive-hassamgani880@gmail.com/My Drive/Comp0_data/vesuvius/v050")
LOCAL_CACHE = ROOT / "data" / "cache"
if not (LOCAL_CACHE / "PHerc0125.npz").exists():
    LOCAL_CACHE = Path("/Users/hassamgani/Desktop/proj/Comp0/vesuvius-dec-2026/data/cache")
WSM_CKPT = DRIVE_OLD / "models" / "wsm_v3" / "winding_surface_model_v3.pt"
INWARD_RAY_TREND = -0.5


# ---- Exact ScrollPrize/villa/spiral-fitting/winding_supervision.py helpers ----

def villa_ray_orientation(
    origin_zyx: np.ndarray,
    step_zyx: np.ndarray,
    crossing_t: np.ndarray,
    offset: np.ndarray,
    z_to_umbilicus_yx,
) -> np.ndarray:
    """Exact ray sign convention from `ScrollPrize/villa/spiral-fitting/winding_supervision.py`."""
    origin = np.asarray(origin_zyx, dtype=np.float64)
    step = np.asarray(step_zyx, dtype=np.float64)
    ct = np.asarray(crossing_t, dtype=np.float64)
    off = np.asarray(offset, dtype=np.int64)
    sign = np.ones(len(origin), dtype=np.float32)
    first = off[:-1]
    last = off[1:] - 1
    rays = np.flatnonzero(last > first)
    if not len(rays):
        return sign

    def _radius(t: np.ndarray) -> np.ndarray:
        pts = origin[rays] + t[:, None] * step[rays]
        centre = np.asarray(z_to_umbilicus_yx(pts[:, 0]), dtype=np.float64)
        return np.linalg.norm(pts[:, 1:] - centre, axis=-1)

    t0, t1 = ct[first[rays]], ct[last[rays]]
    span = (t1 - t0) * np.linalg.norm(step[rays], axis=-1)
    trend = (_radius(t1) - _radius(t0)) / np.maximum(span, 1e-9)
    sign[rays[trend < INWARD_RAY_TREND]] = -1.0
    return sign


def load_villa_crossing_pairs(
    sp_dir: Path, z_to_umbilicus_yx, max_pairs: int = 80000, seed: int = 0
) -> dict[str, Any]:
    """Load and SHA-256-verify a `winding_inference_crossings` v1 store into oriented pairs."""
    audit = verify_spiral_dir(sp_dir)
    man = json.loads((sp_dir / "manifest.json").read_text())
    sh = man["shards"][0]
    sroot = sp_dir / sh["name"]
    origin = np.load(sroot / "ray_origin_zyx.npy", allow_pickle=False)
    step = np.load(sroot / "ray_step_zyx.npy", allow_pickle=False)
    ct = np.load(sroot / "crossing_t.npy", allow_pickle=False)
    lvl = np.load(sroot / "crossing_level.npy", allow_pickle=False)
    seed_w = np.load(sroot / "seed_winding.npy", allow_pickle=False)
    off = np.load(sroot / "crossing_offsets.npy", allow_pickle=False)

    sign = villa_ray_orientation(origin, step, ct, off, z_to_umbilicus_yx)
    flip_rate = float((sign < 0).mean()) if len(sign) else 0.0

    # Extract adjacent crossing pairs (level[k] -> level[k+1]) along every ray
    counts = np.diff(off)
    n_rays = len(origin)
    # Fast vectorized extraction for 2-point rays, general loop fallback otherwise
    if np.all(counts == 2):
        idx = np.arange(n_rays)
        p0 = origin
        p1 = origin + step
        dw = (lvl[1::2].astype(np.float32) - lvl[0::2].astype(np.float32)) * sign
        w0 = seed_w.astype(np.int32)
        w1 = w0 + (lvl[1::2].astype(np.int32) - lvl[0::2].astype(np.int32))
        ray_id = idx
    else:
        p0_l, p1_l, dw_l, w0_l, w1_l, rid_l = [], [], [], [], [], []
        for r_i in range(n_rays):
            a, b = int(off[r_i]), int(off[r_i + 1])
            s_i = float(sign[r_i])
            sw = int(seed_w[r_i])
            for c_i in range(a, b - 1):
                l0, l1 = int(lvl[c_i]), int(lvl[c_i + 1])
                if l1 == l0:
                    continue
                p0_l.append(origin[r_i] + float(ct[c_i]) * step[r_i])
                p1_l.append(origin[r_i] + float(ct[c_i + 1]) * step[r_i])
                dw_l.append(float(l1 - l0) * s_i)
                w0_l.append(sw + l0)
                w1_l.append(sw + l1)
                rid_l.append(r_i)
        p0 = np.asarray(p0_l, dtype=np.float32) if p0_l else np.zeros((0, 3), np.float32)
        p1 = np.asarray(p1_l, dtype=np.float32) if p1_l else np.zeros((0, 3), np.float32)
        dw = np.asarray(dw_l, dtype=np.float32)
        w0 = np.asarray(w0_l, dtype=np.int32)
        w1 = np.asarray(w1_l, dtype=np.int32)
        ray_id = np.asarray(rid_l, dtype=np.int32)

    if max_pairs is not None and len(p0) > max_pairs:
        rng = np.random.default_rng(seed)
        sel = rng.choice(len(p0), size=max_pairs, replace=False)
        p0, p1, dw, w0, w1, ray_id = p0[sel], p1[sel], dw[sel], w0[sel], w1[sel], ray_id[sel]

    return {
        "audit": audit,
        "flip_rate": flip_rate,
        "p0_zyx": p0,
        "p1_zyx": p1,
        "dw": dw,
        "w0": w0,
        "w1": w1,
        "ray_id": ray_id,
    }


def fit_villa_spiral_field(
    p0_zyx: np.ndarray,
    p1_zyx: np.ndarray,
    dw_target: np.ndarray,
    umb_xy_at_z: np.ndarray,
    lo_xyz: np.ndarray,
    huber_delta: float = 0.25,
    steps: int = 320,
) -> dict[str, Any]:
    """Fit a smooth Archimedean spiral winding field using villa's Huber relative-winding loss."""
    if len(p0_zyx) < 32:
        return {"fit_loss": float("nan"), "resid_p50_wraps": float("nan"), "resid_p95_wraps": float("nan"), "dr_per_wrap_vx": float("nan")}

    lo_z, lo_y, lo_x = float(lo_xyz[2]), float(lo_xyz[1]), float(lo_xyz[0])
    Z = len(umb_xy_at_z)

    def _cyl(pts_zyx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lz = np.clip(pts_zyx[:, 0] - lo_z, 0.0, Z - 1.0)
        iz = np.clip(np.rint(lz).astype(np.int32), 0, Z - 1)
        dx = pts_zyx[:, 2] - umb_xy_at_z[iz, 0]
        dy = pts_zyx[:, 1] - umb_xy_at_z[iz, 1]
        r = np.hypot(dx, dy).astype(np.float32)
        th = np.arctan2(dy, dx).astype(np.float32)
        zn = (lz / max(1.0, float(Z - 1)) - 0.5).astype(np.float32)
        return r, th, zn

    r0, th0, z0 = _cyl(p0_zyx)
    r1, th1, z1 = _cyl(p1_zyx)
    th_mean = float(np.angle(np.mean(np.exp(1j * np.concatenate([th0, th1])))))
    u0 = np.angle(np.exp(1j * (th0 - th_mean))).astype(np.float32)
    u1 = np.angle(np.exp(1j * (th1 - th_mean))).astype(np.float32)
    dth = np.angle(np.exp(1j * (th1 - th0))).astype(np.float32)

    # Normalize radius range for well-conditioned optimization
    # Filter to positive outward steps only for dr initialization so raw inverted/zero steps do not blow up dr
    r_ref = float(np.median(0.5 * (r0 + r1)))
    valid_dr = (np.abs(dw_target) > 0.5) & (np.abs(dw_target) <= 2.5)
    if valid_dr.any():
        ratios = (r1[valid_dr] - r0[valid_dr]) / dw_target[valid_dr]
        pos_r = ratios[(ratios >= 4.0) & (ratios <= 35.0)]
        dr_init = float(np.median(pos_r)) if len(pos_r) >= 20 else 13.0
    else:
        dr_init = 13.0

    t_r0 = torch.from_numpy(r0 - r_ref)
    t_r1 = torch.from_numpy(r1 - r_ref)
    t_u0 = torch.from_numpy(u0)
    t_u1 = torch.from_numpy(u1)
    t_z0 = torch.from_numpy(z0)
    t_z1 = torch.from_numpy(z1)
    t_dth = torch.from_numpy(dth)
    t_dw = torch.from_numpy(dw_target.astype(np.float32))

    # Learnable Archimedean spacing dr + smooth deformation (polynomial Z + harmonic theta)
    log_dr = torch.tensor(math.log(dr_init), requires_grad=True)
    c = torch.zeros(11, requires_grad=True)
    opt = torch.optim.Adam([log_dr, c], lr=0.05)

    def _predict_dw(r_a, r_b, u_a, u_b, z_a, z_b, dt):
        dr = torch.exp(log_dr).clamp(5.0, 35.0)
        def _def(uu, zz):
            return (
                c[0] * zz + c[1] * zz * zz + c[2] * zz * zz * zz
                + c[3] * torch.sin(uu) + c[4] * torch.cos(uu)
                + c[5] * torch.sin(2.0 * uu) + c[6] * torch.cos(2.0 * uu)
                + c[7] * torch.sin(3.0 * uu) + c[8] * torch.cos(3.0 * uu)
                + c[9] * zz * torch.sin(uu) + c[10] * zz * torch.cos(uu)
            )
        sr_a = r_a - _def(u_a, z_a)
        sr_b = r_b - _def(u_b, z_b)
        pred = (sr_b - sr_a) / dr - dt / (2.0 * math.pi)
        return pred, dr

    for _ in range(steps):
        opt.zero_grad()
        pred, _ = _predict_dw(t_r0, t_r1, t_u0, t_u1, t_z0, t_z1, t_dth)
        loss = F.huber_loss(pred, t_dw, reduction="mean", delta=huber_delta) + 1e-4 * torch.sum(c * c)
        loss.backward()
        opt.step()

    with torch.no_grad():
        pred, dr_f = _predict_dw(t_r0, t_r1, t_u0, t_u1, t_z0, t_z1, t_dth)
        resid = (pred - t_dw).abs()
        loss_f = float(F.huber_loss(pred, t_dw, reduction="mean", delta=huber_delta).item())
        q = torch.quantile(resid, torch.tensor([0.5, 0.95]))

    return {
        "fit_huber_loss": round(loss_f, 4),
        "resid_mean_wraps": round(float(resid.mean().item()), 4),
        "resid_p50_wraps": round(float(q[0].item()), 4),
        "resid_p95_wraps": round(float(q[1].item()), 4),
        "dr_per_wrap_vx": round(float(dr_f.item()), 3),
        "params_c": [float(v) for v in c.detach().numpy()],
        "log_dr": float(log_dr.detach().item()),
        "r_ref": r_ref,
        "th_mean": th_mean,
    }


def eval_spiral_field_at_points(fit: dict[str, Any], pts_xyz_local: np.ndarray, umb_xy_at_z: np.ndarray, lo_xyz: np.ndarray) -> np.ndarray:
    """Evaluate fitted spiral continuous winding coordinate at local XYZ points."""
    Z = len(umb_xy_at_z)
    iz = np.clip(np.rint(pts_xyz_local[:, 2]).astype(np.int32), 0, Z - 1)
    dx = pts_xyz_local[:, 0] + float(lo_xyz[0]) - umb_xy_at_z[iz, 0]
    dy = pts_xyz_local[:, 1] + float(lo_xyz[1]) - umb_xy_at_z[iz, 1]
    r = np.hypot(dx, dy) - fit["r_ref"]
    th = np.arctan2(dy, dx)
    uu = np.angle(np.exp(1j * (th - fit["th_mean"])))
    zz = pts_xyz_local[:, 2] / max(1.0, float(Z - 1)) - 0.5
    c = fit["params_c"]
    deform = (
        c[0] * zz + c[1] * zz * zz + c[2] * zz * zz * zz
        + c[3] * np.sin(uu) + c[4] * np.cos(uu)
        + c[5] * np.sin(2.0 * uu) + c[6] * np.cos(2.0 * uu)
        + c[7] * np.sin(3.0 * uu) + c[8] * np.cos(3.0 * uu)
        + c[9] * zz * np.sin(uu) + c[10] * zz * np.cos(uu)
    )
    dr = float(np.clip(math.exp(fit["log_dr"]), 5.0, 35.0))
    return (r - deform) / dr - uu / (2.0 * math.pi)


# ---- Raw WSM v3 ray-crossing exporter (direct peak-band + round(phi_192), zero holonomy lock) ----

def export_raw_wsm_crossings(
    wsm: dict[str, np.ndarray],
    umb_xy_at_z: np.ndarray,
    lo_xyz: np.ndarray,
    out_dir: Path,
    scroll: str,
    seed_stride: int = 10,
    band_thresh: float = 0.5,
    max_rays: int = 60000,
) -> dict[str, Any]:
    """Cast outward radial rays from WSM v3 `band_p` peaks and emit `round(phi_192)` crossings."""
    bp = wsm["prob"]
    phi_raw = wsm["phase"]
    Z, Y, X = bp.shape
    lo_x, lo_y, lo_z = float(lo_xyz[0]), float(lo_xyz[1]), float(lo_xyz[2])

    # Canonicalize global phase sign to increase radially outward (matches villa's best-case input)
    zz, yy, xx = np.meshgrid(np.arange(0, Z, 8), np.arange(0, Y, 8), np.arange(0, X, 8), indexing="ij")
    m_b = bp[zz, yy, xx] >= band_thresh
    if int(m_b.sum()) >= 100:
        r_s = np.hypot(xx[m_b] + lo_x - umb_xy_at_z[zz[m_b], 0], yy[m_b] + lo_y - umb_xy_at_z[zz[m_b], 1])
        p_s = phi_raw[zz[m_b], yy[m_b], xx[m_b]]
        corr_rp = float(np.corrcoef(r_s, p_s)[0, 1]) if np.std(p_s) > 1e-6 else 1.0
        phase_sign = -1.0 if corr_rp < 0 else 1.0
    else:
        phase_sign = 1.0
    phi = phi_raw * phase_sign

    origins_l, steps_l, t_l, lvl_l, sw_l = [], [], [], [], []
    off_l = [0]
    raw_edges_u, raw_edges_v, raw_edges_k = [], [], []
    node_pos_map: dict[tuple[int, int, int], int] = {}
    span_list: list[int] = []
    node_w_list: list[int] = []

    def _get_node(z_i: int, y_i: int, x_i: int, w_v: int) -> int:
        key = (z_i // 4, y_i // 4, x_i // 4)
        idx = node_pos_map.get(key)
        if idx is None:
            idx = len(node_w_list)
            node_pos_map[key] = idx
            node_w_list.append(w_v)
        return idx

    rng = np.random.default_rng(42)
    z_samples = np.arange(4, Z - 4, max(6, seed_stride))
    y_samples = np.arange(4, Y - 4, seed_stride)
    x_samples = np.arange(4, X - 4, seed_stride)
    seed_list = []
    for z_i in z_samples:
        sub = bp[z_i, y_samples[:, None], x_samples[None, :]] >= band_thresh
        iy_s, ix_s = np.nonzero(sub)
        for a, b in zip(iy_s.tolist(), ix_s.tolist()):
            seed_list.append((int(z_i), int(y_samples[a]), int(x_samples[b])))
    if len(seed_list) > max_rays // 2:
        sel = rng.choice(len(seed_list), size=max_rays // 2, replace=False)
        seed_list = [seed_list[int(i)] for i in sel]

    ray_len = 96.0
    ts = np.arange(0.0, ray_len + 0.5, 1.0, dtype=np.float32)
    for z_i, y_i, x_i in seed_list:
        ux, uy = float(umb_xy_at_z[z_i, 0]) - lo_x, float(umb_xy_at_z[z_i, 1]) - lo_y
        dx, dy = float(x_i) - ux, float(y_i) - uy
        rn = math.hypot(dx, dy)
        if rn < 1.0:
            continue
        dx /= rn
        dy /= rn
        xs = x_i + ts * dx
        ys = y_i + ts * dy
        ins = (xs >= 1.0) & (xs < X - 2.0) & (ys >= 1.0) & (ys < Y - 2.0)
        if int(ins.sum()) < 16:
            continue
        xs_i, ys_i = xs[ins], ys[ins]
        ts_i = ts[ins]
        zs_i = np.full_like(xs_i, float(z_i))
        prof = map_coordinates(bp, [zs_i, ys_i, xs_i], order=1)
        # Local peak-band ridge crossings along ray
        peaks = np.nonzero((prof[1:-1] >= band_thresh) & (prof[1:-1] >= prof[:-2]) & (prof[1:-1] > prof[2:]))[0] + 1
        # Include start peak if close to ridge
        if prof[0] >= band_thresh and (len(peaks) == 0 or peaks[0] >= 5):
            peaks = np.concatenate([[0], peaks])
        # Suppress double-detections < 4 vx apart
        keep_p = []
        for pk in peaks.tolist():
            if not keep_p or pk - keep_p[-1] >= 4:
                keep_p.append(pk)
        if len(keep_p) < 2:
            continue
        kp = np.asarray(keep_p, dtype=np.int32)
        p_phi = map_coordinates(phi, [zs_i[kp], ys_i[kp], xs_i[kp]], order=1)
        p_w = np.rint(p_phi).astype(np.int32)
        span_list.append(int(p_w.max() - p_w.min() + 1))

        # Build canonical graph edges along consecutive ray crossings for holonomy defect comparison
        for c_i in range(len(kp) - 1):
            k0, k1 = int(kp[c_i]), int(kp[c_i + 1])
            u_n = _get_node(z_i, int(round(ys_i[k0])), int(round(xs_i[k0])), int(p_w[c_i]))
            v_n = _get_node(z_i, int(round(ys_i[k1])), int(round(xs_i[k1])), int(p_w[c_i + 1]))
            if u_n != v_n:
                raw_edges_u.append(u_n)
                raw_edges_v.append(v_n)
                raw_edges_k.append(int(p_w[c_i + 1] - p_w[c_i]))

        # Store ray in exact villa winding_inference_crossings v1 format
        # Origin at first crossing, step along ray to last crossing
        t_start, t_end = float(ts_i[kp[0]]), float(ts_i[kp[-1]])
        if t_end <= t_start + 1e-3:
            continue
        orig_zyx = np.array([lo_z + z_i, lo_y + ys_i[kp[0]], lo_x + xs_i[kp[0]]], dtype=np.float32)
        end_zyx = np.array([lo_z + z_i, lo_y + ys_i[kp[-1]], lo_x + xs_i[kp[-1]]], dtype=np.float32)
        step_zyx = end_zyx - orig_zyx
        t_rel = ((ts_i[kp] - t_start) / (t_end - t_start)).astype(np.float32)
        lvl_rel = (p_w - p_w[0]).astype(np.int16)
        origins_l.append(orig_zyx)
        steps_l.append(step_zyx)
        t_l.extend(t_rel.tolist())
        lvl_l.extend(lvl_rel.tolist())
        sw_l.append(int(p_w[0]))
        off_l.append(len(t_l))

    # Add local tangential edges between nearby ridge crossings so cycles exist for holonomy audit
    # Nodes with same (z//4) and close (y//4, x//4) get k = round(phi[v] - phi[u])
    keys = list(node_pos_map.keys())
    if keys:
        pts_k = np.asarray(keys, dtype=np.float32) * 4.0
        tree_k = cKDTree(pts_k)
        pairs_t = tree_k.query_pairs(r=12.0, output_type="ndarray")
        if len(pairs_t) > 120000:
            pairs_t = pairs_t[:: max(1, len(pairs_t) // 120000)]
        for u_i, v_i in pairs_t.tolist():
            raw_edges_u.append(u_i)
            raw_edges_v.append(v_i)
            raw_edges_k.append(int(node_w_list[v_i] - node_w_list[u_i]))

    # Also measure direct cycle inconsistency BEFORE forcing rounding difference (fractional phi edge residuals)
    # Using direct rounding difference gives raw jump contradictions directly along short cycles of quantized phi!
    out_dir.mkdir(parents=True, exist_ok=True)
    shard = out_dir / "shard-00000"
    shard.mkdir(parents=True, exist_ok=False)
    n_rays = len(origins_l)
    arrays = {
        "ray_origin_zyx": np.asarray(origins_l, dtype=np.float32),
        "ray_step_zyx": np.asarray(steps_l, dtype=np.float32),
        "crossing_t": np.asarray(t_l, dtype=np.float32),
        "crossing_level": np.asarray(lvl_l, dtype=np.int16),
        "seed_winding": np.asarray(sw_l, dtype=np.int32),
        "crossing_offsets": np.asarray(off_l, dtype=np.int64),
    }
    desc = {}
    for k, a in arrays.items():
        fp = shard / f"{k}.npy"
        np.save(fp, a, allow_pickle=False)
        desc[k] = {"file": fp.name, "dtype": a.dtype.str, "shape": list(a.shape), "sha256": hashlib.sha256(fp.read_bytes()).hexdigest()}
    man = {
        "artifact_type": "winding_inference_crossings",
        "format_version": 1,
        "coordinate_order": "zyx",
        "num_rays": n_rays,
        "num_crossings": len(t_l),
        "scroll": scroll,
        "method": "Raw_WSM_v3_round_phi192",
        "shards": [{"name": shard.name, "arrays": desc}],
    }
    encoded = json.dumps(man, sort_keys=True, separators=(",", ":")).encode()
    man["fingerprint"] = hashlib.sha256(encoded).hexdigest()
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=2))

    # Build canonical error counts (missed wraps dw==0, double jumps dw>=2, sign reversals dw<0)
    lvl_arr = arrays["crossing_level"]
    off_arr = arrays["crossing_offsets"]
    bad_steps = 0
    zero_steps = 0
    jump2_steps = 0
    rev_steps = 0
    tot_steps = 0
    max_consec = 0
    consec_list = []
    for r_i in range(n_rays):
        a, b = int(off_arr[r_i]), int(off_arr[r_i + 1])
        run = 1
        best_r = 1
        for c_i in range(a, b - 1):
            d_w = int(lvl_arr[c_i + 1]) - int(lvl_arr[c_i])
            tot_steps += 1
            if d_w != 1:
                bad_steps += 1
                if d_w == 0:
                    zero_steps += 1
                elif d_w >= 2:
                    jump2_steps += 1
                else:
                    rev_steps += 1
                run = 1
            else:
                run += 1
                best_r = max(best_r, run)
        consec_list.append(best_r)
        max_consec = max(max_consec, best_r)

    return {
        "phase_sign_applied": float(phase_sign),
        "num_rays": n_rays,
        "num_crossings": len(t_l),
        "total_adjacent_steps": int(tot_steps),
        "non_unit_step_frac": round(bad_steps / max(1, tot_steps), 4),
        "missed_wrap_frac_dw0": round(zero_steps / max(1, tot_steps), 4),
        "double_jump_frac_dw2p": round(jump2_steps / max(1, tot_steps), 4),
        "sign_reversal_frac_neg": round(rev_steps / max(1, tot_steps), 4),
        "max_consec_wraps": int(max_consec),
        "med_consec_wraps": round(float(np.median(consec_list)), 2) if consec_list else 0.0,
        "med_ray_span_wraps": round(float(np.median(span_list)), 2) if span_list else 0.0,
        "max_ray_span_wraps": int(max(span_list)) if span_list else 0,
    }


def _compute_chain_stats_from_result(res) -> dict[str, Any]:
    """Compute exact holonomy defects, inconsistent edges, and max consistent radial wrap chain."""
    n = len(res.pos)
    eu, ev, ek, ekd = res.edge_u, res.edge_v, res.edge_k, res.edge_kind
    inconsistent = int(((res.winding[ev] - res.winding[eu]) != ek).sum()) if len(eu) else 0
    hol = compute_cycle_holonomy_defect_rate(n, eu, ev, ek)

    # Build directed +1 ray DAG among active nodes to measure max consecutive consistent outward wrap span
    act = res.sheet_id >= 0
    ray_mask = (ekd == 1) & (np.abs(ek) == 1) & act[eu] & act[ev] & ((res.winding[ev] - res.winding[eu]) == ek)
    adj: dict[int, list[int]] = defaultdict(list)
    indeg: Counter[int] = Counter()
    nodes = set()
    for u_i, v_i, k_i in zip(eu[ray_mask].tolist(), ev[ray_mask].tolist(), ek[ray_mask].tolist()):
        a, b = (u_i, v_i) if k_i > 0 else (v_i, u_i)
        if res.winding[b] == res.winding[a] + 1:
            adj[a].append(b)
            indeg[b] += 1
            nodes.add(a)
            nodes.add(b)
    # Longest path on winding-ordered DAG (strictly acyclic because winding increases by +1 per hop!)
    order = sorted(nodes, key=lambda idx: int(res.winding[idx]))
    dp: dict[int, int] = {idx: 1 for idx in order}
    for u_i in order:
        du = dp[u_i]
        for v_i in adj.get(u_i, ()):
            if du + 1 > dp[v_i]:
                dp[v_i] = du + 1
    max_chain = max(dp.values()) if dp else 0
    w_act = res.winding[act]
    return {
        "total_edges": int(len(eu)),
        "inconsistent_edges": inconsistent,
        "inconsistent_edge_rate": round(inconsistent / max(1, len(eu)), 5),
        "cycle_holonomy": hol,
        "max_consec_wrap_chain": int(max_chain),
        "unique_windings_active": int(len(np.unique(w_act))) if len(w_act) else 0,
        "winding_span_active": int(w_act.max() - w_act.min() + 1) if len(w_act) else 0,
        "active_surfels": int(act.sum()),
    }


def _eval_pairs_against_atlas_gt(
    pairs: dict[str, Any],
    gt_pts: np.ndarray,
    gt_wids: np.ndarray,
    lo_xyz: np.ndarray,
    umb_xy_at_z: np.ndarray,
    fit: dict[str, Any],
) -> dict[str, Any]:
    """Score exported ray pairs and the villa-fitted spiral against ATLAS-15k GT wraps."""
    lo_z, lo_y, lo_x = float(lo_xyz[2]), float(lo_xyz[1]), float(lo_xyz[0])
    p0_loc = np.stack([pairs["p0_zyx"][:, 2] - lo_x, pairs["p0_zyx"][:, 1] - lo_y, pairs["p0_zyx"][:, 0] - lo_z], axis=1)
    p1_loc = np.stack([pairs["p1_zyx"][:, 2] - lo_x, pairs["p1_zyx"][:, 1] - lo_y, pairs["p1_zyx"][:, 0] - lo_z], axis=1)

    tree = cKDTree(gt_pts)
    d0, i0 = tree.query(p0_loc, k=1, distance_upper_bound=4.0)
    d1, i1 = tree.query(p1_loc, k=1, distance_upper_bound=4.0)
    both = np.isfinite(d0) & np.isfinite(d1)
    n_both = int(both.sum())
    if n_both == 0:
        return {"gt_matched_pairs": 0}

    gw0 = gt_wids[i0[both]]
    gw1 = gt_wids[i1[both]]
    dw = pairs["dw"][both]

    # Same GT wrap pairs: any dw != 0 is a false wrap-jump error!
    same_m = gw0 == gw1
    same_jump_err = float((np.abs(dw[same_m]) > 0.5).mean()) if same_m.any() else 0.0

    # Cross GT wrap pairs: verify outward radial direction matches sign(dw)
    diff_m = gw0 != gw1
    cross_acc = 0.0
    if diff_m.any():
        Z = len(umb_xy_at_z)
        z0 = np.clip(np.rint(p0_loc[both][diff_m, 2]).astype(np.int32), 0, Z - 1)
        z1 = np.clip(np.rint(p1_loc[both][diff_m, 2]).astype(np.int32), 0, Z - 1)
        r0 = np.hypot(p0_loc[both][diff_m, 0] + lo_x - umb_xy_at_z[z0, 0], p0_loc[both][diff_m, 1] + lo_y - umb_xy_at_z[z0, 1])
        r1 = np.hypot(p1_loc[both][diff_m, 0] + lo_x - umb_xy_at_z[z1, 0], p1_loc[both][diff_m, 1] + lo_y - umb_xy_at_z[z1, 1])
        expected_sign = np.sign(r1 - r0)
        pred_sign = np.sign(dw[diff_m])
        cross_acc = float((expected_sign == pred_sign).mean())

    # Evaluate villa-fitted spiral coherence inside every ground-truth wrap (lower std = cleaner spiral!)
    gt_pred_w = eval_spiral_field_at_points(fit, gt_pts, umb_xy_at_z, lo_xyz)
    wrap_stds = []
    for wid in np.unique(gt_wids):
        mw = gt_wids == wid
        if int(mw.sum()) >= 50:
            wrap_stds.append(float(np.std(gt_pred_w[mw])))
    med_gt_wrap_std = float(np.median(wrap_stds)) if wrap_stds else float("nan")

    # Overall pairwise accuracy (same-wrap=no jump, diff-wrap=correct outward sign)
    overall_ok = (int((np.abs(dw[same_m]) <= 0.5).sum()) + int(round(cross_acc * int(diff_m.sum())))) / n_both
    return {
        "gt_matched_pairs": n_both,
        "same_wrap_pairs": int(same_m.sum()),
        "cross_wrap_pairs": int(diff_m.sum()),
        "same_wrap_jump_error_rate": round(same_jump_err, 4),
        "cross_wrap_sign_agreement": round(cross_acc, 4),
        "pairwise_winding_agreement": round(overall_ok, 4),
        "spiral_gt_wrap_std_wraps": round(med_gt_wrap_std, 4),
    }


def _eval_pairs_against_w00(
    pairs: dict[str, Any],
    w00_pts_local: np.ndarray,
    lo_xyz: np.ndarray,
    umb_xy_at_z: np.ndarray,
    fit: dict[str, Any],
) -> dict[str, Any]:
    """Score exported ray pairs and villa-fitted spiral against the official human w00 surface."""
    lo_z, lo_y, lo_x = float(lo_xyz[2]), float(lo_xyz[1]), float(lo_xyz[0])
    p0_loc = np.stack([pairs["p0_zyx"][:, 2] - lo_x, pairs["p0_zyx"][:, 1] - lo_y, pairs["p0_zyx"][:, 0] - lo_z], axis=1)
    p1_loc = np.stack([pairs["p1_zyx"][:, 2] - lo_x, pairs["p1_zyx"][:, 1] - lo_y, pairs["p1_zyx"][:, 0] - lo_z], axis=1)

    tree = cKDTree(w00_pts_local)
    d0, _ = tree.query(p0_loc, k=1, distance_upper_bound=4.0)
    d1, _ = tree.query(p1_loc, k=1, distance_upper_bound=4.0)
    m0 = np.isfinite(d0)
    m1 = np.isfinite(d1)
    both = m0 & m1

    # Single-wrap drift: distinct windings assigned across points touching w00
    w_touch = np.concatenate([pairs["w0"][m0], pairs["w1"][m1]])
    if len(w_touch):
        vals, cnts = np.unique(w_touch, return_counts=True)
        maj_frac = float(cnts.max() / cnts.sum())
        n_distinct_50 = int((cnts >= max(10, int(0.01 * cnts.sum()))).sum())
    else:
        maj_frac, n_distinct_50 = 0.0, 0

    same_jump_err = float((np.abs(pairs["dw"][both]) > 0.5).mean()) if both.any() else 0.0
    # Evaluate villa-fitted spiral coherence directly on human w00 sheet
    w00_sw = eval_spiral_field_at_points(fit, w00_pts_local, umb_xy_at_z, lo_xyz)
    return {
        "w00_touch_endpoints": int(len(w_touch)),
        "w00_same_wrap_pairs": int(both.sum()),
        "w00_same_wrap_jump_error_rate": round(same_jump_err, 4),
        "w00_majority_winding_frac": round(maj_frac, 4),
        "w00_distinct_windings_ge1pct": n_distinct_50,
        "spiral_w00_std_wraps": round(float(np.std(w00_sw)), 4),
        "spiral_w00_p90_p10_wraps": round(float(np.percentile(w00_sw, 90) - np.percentile(w00_sw, 10)), 4),
    }


def _raised_cosine_3d(tile: int = 192) -> np.ndarray:
    c = np.maximum(np.hanning(tile).astype(np.float32), 0.05)
    return c[:, None, None] * c[None, :, None] * c[None, None, :]


def ensure_pherc0125_wsm() -> tuple[Path, Path]:
    """Run real `winding_surface_model_v3.pt` tiled inference on PHerc0125 (384x384x192) to Drive."""
    DRIVE_V050.mkdir(parents=True, exist_ok=True)
    out_npz = DRIVE_V050 / "pherc0125_wsm_tiled.npz"
    out_meta = DRIVE_V050 / "pherc0125_wsm_tiled_meta.json"
    if out_npz.exists() and out_meta.exists():
        print(f"[CACHE] Reusing {out_npz} ({out_npz.stat().st_size / 1e6:.1f} MB)")
        return out_npz, out_meta

    d = np.load(LOCAL_CACHE / "PHerc0125.npz")
    ct = d["ct"]
    meta = json.loads((LOCAL_CACHE / "PHerc0125_meta.json").read_text())
    D, H, W = ct.shape  # 192, 384, 384
    assert int(meta["hi_xyz"][2]) < 13893, "PHerc0125 must stay below reserved_z_min=13893!"

    tile = 192
    y_starts = [0, 96, 192]
    x_starts = [0, 96, 192]
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, mmeta = load_wsm_v3(WSM_CKPT, device=dev)
    print(f"[WSM v3] Running 9-tile inference on PHerc0125 {ct.shape} using {dev} (step={mmeta['step']})...")
    win = _raised_cosine_3d(tile)
    bp_acc = np.zeros((D, H, W), dtype=np.float32)
    q_acc = np.zeros((5, D, H, W), dtype=np.float32)
    phi_acc = np.zeros((D, H, W), dtype=np.float32)
    w_acc = np.zeros((D, H, W), dtype=np.float32)
    pw_acc = np.zeros((D, H, W), dtype=np.float32)

    t0 = time.perf_counter()
    for ys in y_starts:
        for xs in x_starts:
            cube = ct[:, ys : ys + tile, xs : xs + tile]
            with torch.no_grad():
                out = model(torch.from_numpy(cube).to(dev)[None])
                if dev.type == "mps":
                    torch.mps.synchronize()
            bp = out["band_p"][0, 0].cpu().numpy()
            qv = out["Q"][0].cpu().numpy()
            ph = out["phi_192"][0, 0].cpu().numpy()

            sl = (slice(None), slice(ys, ys + tile), slice(xs, xs + tile))
            prev_w = w_acc[sl]
            ov_m = (prev_w > 0.05) & (bp >= 0.45)
            if int(ov_m.sum()) >= 200:
                prev_phi = phi_acc[sl][ov_m] / np.maximum(pw_acc[sl][ov_m], 1e-6)
                ph = ph + float(np.median(prev_phi - ph[ov_m]))
            bp_acc[sl] += win * bp
            q_acc[(slice(None),) + sl] += win[None] * qv
            w_acc[sl] += win
            pw = win * (0.20 + np.maximum(bp - 0.30, 0.0))
            phi_acc[sl] += pw * ph
            pw_acc[sl] += pw

    w_safe = np.maximum(w_acc, 1e-6)
    bp_out = (bp_acc / w_safe).astype(np.float16)
    phi_out = (phi_acc / np.maximum(pw_acc, 1e-6)).astype(np.float16)
    nrm_out = _q_to_normal_zyx(q_acc).astype(np.float16)
    np.savez(out_npz, band_p=bp_out, normal_zyx=nrm_out, phase=phi_out, ct=ct)
    out_meta.write_text(json.dumps({**meta, "reserved_z_min": 13893, "prize_allowed": True}))
    print(f"[WSM v3] Saved {out_npz} ({out_npz.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s")
    return out_npz, out_meta


def _run_scroll_comparison(
    name: str,
    ct: np.ndarray,
    m7: np.ndarray,
    wsm: dict[str, np.ndarray],
    umb: np.ndarray,
    lo: np.ndarray,
    work_dir: Path,
    eval_fn,
) -> dict[str, Any]:
    print(f"\n==================== {name} shape={ct.shape} ====================")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    Z = len(umb)
    lo_z = float(lo[2])

    def _z_to_umb_yx(z_global: np.ndarray) -> np.ndarray:
        iz = np.clip(np.rint(z_global - lo_z).astype(np.int32), 0, Z - 1)
        return np.stack([umb[iz, 1], umb[iz, 0]], axis=-1)

    methods_out: dict[str, Any] = {}

    # 1. Raw WSM v3 crossings (evaluate GT on ALL pairs; fit spiral on up to 80k pairs)
    raw_dir = work_dir / "raw_wsm_v3"
    raw_stats = export_raw_wsm_crossings(wsm, umb, lo, raw_dir, scroll=name, seed_stride=10 if ct.shape[0] > 300 else 6)
    raw_pairs_all = load_villa_crossing_pairs(raw_dir, _z_to_umb_yx, max_pairs=None)
    raw_pairs_fit = load_villa_crossing_pairs(raw_dir, _z_to_umb_yx, max_pairs=80000)
    raw_fit = fit_villa_spiral_field(raw_pairs_fit["p0_zyx"], raw_pairs_fit["p1_zyx"], raw_pairs_fit["dw"], umb, lo)
    raw_eval = eval_fn(raw_pairs_all, raw_fit)
    methods_out["Raw_WSM_v3_crossings"] = {
        "spiral_store": raw_pairs_all["audit"],
        "ray_stats": raw_stats,
        "villa_flip_rate": round(raw_pairs_all["flip_rate"], 4),
        "spiral_fit": {k: v for k, v in raw_fit.items() if k not in ("params_c", "log_dr", "r_ref", "th_mean")},
        "gt_eval": raw_eval,
    }
    print("  [Raw WSM v3]", raw_stats, "flip=", round(raw_pairs_all["flip_rate"], 4), "fit=", methods_out["Raw_WSM_v3_crossings"]["spiral_fit"], "gt=", raw_eval)

    # 2-4. Un-locked m7, HoloLock m7, HoloLock WSM
    configs = [
        ("Unlocked_m7_rays", dict(ct=ct, m7=m7, wsm=None, prob_thresh=0.24, use_hodge_holonomy=False, use_precision_cuts=False, use_chart_partition=False, use_defrag=False, use_ct_bridge=False, method_name="Unlocked_m7")),
        ("HoloLock_m7", dict(ct=ct, m7=m7, wsm=None, prob_thresh=0.24, method_name="HoloLock_m7")),
        ("HoloLock_WSM", dict(ct=None, m7=None, wsm=wsm, prob_thresh=0.5, method_name="HoloLock_WSM")),
    ]
    for label, kw in configs:
        res = run_hololock(scroll=name, umb_xy_at_z=umb, lo_xyz=lo, cell_stride=6, mesh_step_vx=2.5, **kw)
        sp_dir = work_dir / label
        export_spiral(res, lo, sp_dir)
        chain = _compute_chain_stats_from_result(res)
        chain["init_tri_bad"] = int(res.diagnostics.get("hol_init_tri_bad", 0))
        chain["init_quad_bad"] = int(res.diagnostics.get("hol_init_quad_bad", 0))
        chain["final_tri_bad"] = int(res.diagnostics.get("hol_final_tri_bad", 0))
        chain["final_quad_bad"] = int(res.diagnostics.get("hol_final_quad_bad", 0))
        pairs_all = load_villa_crossing_pairs(sp_dir, _z_to_umb_yx, max_pairs=None)
        pairs_fit = load_villa_crossing_pairs(sp_dir, _z_to_umb_yx, max_pairs=80000)
        fit = fit_villa_spiral_field(pairs_fit["p0_zyx"], pairs_fit["p1_zyx"], pairs_fit["dw"], umb, lo)
        gt_ev = eval_fn(pairs_all, fit)
        methods_out[label] = {
            "runtime_s": round(res.runtime_s, 3),
            "spiral_store": pairs_all["audit"],
            "chain_stats": chain,
            "villa_flip_rate": round(pairs_all["flip_rate"], 4),
            "spiral_fit": {k: v for k, v in fit.items() if k not in ("params_c", "log_dr", "r_ref", "th_mean")},
            "gt_eval": gt_ev,
        }
        print(
            f"  [{label}] rays={pairs_all['audit']['num_rays']:,} chain={chain['max_consec_wrap_chain']} "
            f"init_qbad={chain['init_quad_bad']} hol={chain['cycle_holonomy']['cycle_defect_rate']*100:.3f}% "
            f"flip={pairs_all['flip_rate']:.4f} dr={fit['dr_per_wrap_vx']:.1f}vx fit_p50={fit['resid_p50_wraps']:.3f}w gt={gt_ev}"
        )

    return methods_out


def main() -> None:
    DRIVE_V050.mkdir(parents=True, exist_ok=True)
    sp_root = DRIVE_V050 / "spiral_h2h"

    # Scroll 1: PHerc0841 w00 (reuses existing Drive tiled WSM v3 cache)
    d_wsm_dir = DRIVE_OLD / "outputs" / "v040_wsm"
    wsm_0841 = load_wsm_npz(d_wsm_dir / "pherc0841_w00_wsm_tiled.npz")
    meta_0841 = json.loads((d_wsm_dir / "pherc0841_w00_wsm_tiled_meta.json").read_text())
    z0, y0, x0 = meta_0841["local_origin_zyx"]
    D, H, W = meta_0841["shape_zyx"]
    with np.load(DRIVE_OLD / "data" / "PHerc0841_w00_roi.npz") as roi:
        ct_0841 = roi["ct"][z0 : z0 + D, y0 : y0 + H, x0 : x0 + W].copy()
        m7_0841 = roi["m7"][z0 : z0 + D, y0 : y0 + H, x0 : x0 + W].copy()
    umb_0841 = np.array(meta_0841["umbilicus_data"]["local_xy_at_z"], dtype=np.float64)
    lo_0841 = np.array(meta_0841["lo_xyz"], dtype=np.float32)

    wx, wy, wz = [tifffile.imread(DRIVE_OLD / "data" / "pherc0841_w00_tifxyz" / f"{c}.tif") for c in "xyz"]
    v_w00 = (wz > 0) & np.isfinite(wz)
    lx_w = wx[v_w00] - lo_0841[0]
    ly_w = wy[v_w00] - lo_0841[1]
    lz_w = wz[v_w00] - lo_0841[2]
    ins_w = (lx_w >= 0) & (lx_w < W) & (ly_w >= 0) & (ly_w < H) & (lz_w >= 0) & (lz_w < D)
    w00_pts = np.stack([lx_w[ins_w], ly_w[ins_w], lz_w[ins_w]], axis=1).astype(np.float32)
    # Dense resample of official w00 surface inside the tiled volume
    r_npz = np.load(DRIVE_OLD / "data" / "pherc0841_w00_ref_sv.npz")
    r0, r1, c0, c1 = int(r_npz["r0"]), int(r_npz["r1"]), int(r_npz["c0"]), int(r_npz["c1"])
    rr, cc = np.meshgrid(
        np.linspace(r0, r1 - 1, 256) * (wx.shape[0] - 1) / 4219.0,
        np.linspace(c0, c1 - 1, 256) * (wx.shape[1] - 1) / 4759.0,
        indexing="ij",
    )
    qx = map_coordinates(wx, [rr, cc], order=1, mode="nearest") - lo_0841[0]
    qy = map_coordinates(wy, [rr, cc], order=1, mode="nearest") - lo_0841[1]
    qz = map_coordinates(wz, [rr, cc], order=1, mode="nearest") - lo_0841[2]
    ok_q = (qx >= 0) & (qx < W) & (qy >= 0) & (qy < H) & (qz >= 0) & (qz < D)
    w00_dense = np.stack([qx[ok_q], qy[ok_q], qz[ok_q]], axis=1).astype(np.float32)
    w00_pts = np.concatenate([w00_pts, w00_dense], axis=0)

    res_0841 = _run_scroll_comparison(
        "PHerc0841_w00",
        ct_0841,
        m7_0841,
        wsm_0841,
        umb_0841,
        lo_0841,
        sp_root / "PHerc0841_w00",
        lambda pairs, fit: _eval_pairs_against_w00(pairs, w00_pts, lo_0841, umb_0841, fit),
    )

    # Scroll 2: PHerc0125 (strictly z=[6905,7097] < reserved_z_min=13893, ATLAS-15k GT wraps!)
    p0125_npz, p0125_meta = ensure_pherc0125_wsm()
    wsm_0125 = load_wsm_npz(p0125_npz)
    meta_0125 = json.loads(p0125_meta.read_text())
    with np.load(LOCAL_CACHE / "PHerc0125.npz") as d125:
        ct_0125, m7_0125 = d125["ct"], d125["m7"]
    with np.load(LOCAL_CACHE / "PHerc0125_gt.npz", allow_pickle=True) as g125:
        gt_pts = g125["points"]
        gt_pid = g125["patch_idx"]
        gt_wids, n_wraps_0125 = cluster_gt_patches_into_wraps(gt_pts, gt_pid, int(g125["num_patches"]))
    umb_0125 = np.array(meta_0125["umbilicus_data"]["local_xy_at_z"], dtype=np.float64)
    lo_0125 = np.array(meta_0125["lo_xyz"], dtype=np.float32)

    res_0125 = _run_scroll_comparison(
        "PHerc0125",
        ct_0125,
        m7_0125,
        wsm_0125,
        umb_0125,
        lo_0125,
        sp_root / "PHerc0125",
        lambda pairs, fit: _eval_pairs_against_atlas_gt(pairs, gt_pts, gt_wids, lo_0125, umb_0125, fit),
    )

    out_json = ROOT / "benchmarks" / "spiral_fitting_v050.json"
    payload = {
        "schema": "ScrollPrize/villa winding_inference_crossings v1",
        "villa_reference": "spiral-fitting/winding_supervision.py (ray_orientation + Huber relative-winding loss)",
        "wsm_checkpoint": "scrollprize/winding_surface_model_v3 (step 29000)",
        "PHerc0841_w00": {
            "shape_zyx": [D, H, W],
            "voxel_um": float(meta_0841["voxel_um"]),
            "prize_allowed": True,
            "methods": res_0841,
        },
        "PHerc0125": {
            "shape_zyx": list(ct_0125.shape),
            "voxel_um": float(meta_0125["voxel_um"]),
            "reserved_z_min": 13893,
            "prize_allowed": True,
            "atlas_gt_wraps": int(n_wraps_0125),
            "atlas_gt_nodes": int(len(gt_pts)),
            "methods": res_0125,
        },
    }
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_json}")

    # ---- Publication-grade 2x3 Comparison Figure ----
    fig_dir = ROOT / "docs" / "figures_v2"
    fig_dir.mkdir(parents=True, exist_ok=True)
    m_order = [
        ("Raw_WSM_v3_crossings", "Raw WSM v3\nround(phi_192)", "#c94c4c"),
        ("Unlocked_m7_rays", "Un-locked\nm7 rays", "#d4882a"),
        ("HoloLock_m7", "HoloLock\n(m7)", "#2c6fb3"),
        ("HoloLock_WSM", "HoloLock\n(WSM v3)", "#1f8a52"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.6), dpi=160)
    x = np.arange(len(m_order))
    colors = [c for _, _, c in m_order]
    labels = [l for _, l, _ in m_order]

    def _bar(ax, vals, title, fmt_str="{:.2f}", ylim=None, ylabel=""):
        bars = ax.bar(x, vals, color=colors, width=0.62, edgecolor="white", linewidth=0.8)
        ymax = max(vals) if any(v > 0 for v in vals) else 1.0
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.025, fmt_str.format(v), ha="center", va="bottom", fontsize=9.0, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.8)
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=8)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=9.2)
        if ylim is not None:
            ax.set_ylim(ylim)
        else:
            ax.set_ylim(0, ymax * 1.24 + 1e-6)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Row 0: PHerc0841 w00
    r8 = res_0841
    _bar(axes[0, 0], [r8[k]["gt_eval"]["w00_same_wrap_jump_error_rate"] * 100 for k, _, _ in m_order],
         "PHerc0841 w00: Same-Wrap False Jumps (%) ↓", "{:.2f}%")
    _bar(axes[0, 1], [r8[k]["gt_eval"]["spiral_w00_std_wraps"] for k, _, _ in m_order],
         "PHerc0841 w00: Fitted Spiral Wrap Std on w00 ↓", "{:.3f} w")
    _bar(axes[0, 2], [r8[k]["spiral_fit"]["resid_p95_wraps"] for k, _, _ in m_order],
         "PHerc0841 w00: villa Huber P95 Residual (wraps) ↓", "{:.3f} w")

    # Row 1: PHerc0125 (ATLAS-15k GT wraps)
    r1 = res_0125
    _bar(axes[1, 0], [r1[k]["gt_eval"]["pairwise_winding_agreement"] * 100 for k, _, _ in m_order],
         "PHerc0125 (ATLAS-15k): Pairwise Winding Agreement (%) ↑", "{:.1f}%", ylim=(0, 115))
    _bar(axes[1, 1], [r1[k]["gt_eval"]["same_wrap_jump_error_rate"] * 100 for k, _, _ in m_order],
         "PHerc0125 (ATLAS-15k): Same-Wrap False Jumps (%) ↓", "{:.2f}%")
    _bar(axes[1, 2], [r1[k]["gt_eval"]["spiral_gt_wrap_std_wraps"] for k, _, _ in m_order],
         "PHerc0125 (ATLAS-15k): Fitted Spiral GT-Wrap Std ↓", "{:.3f} w")

    axes[0, 0].set_ylabel("PHerc0841 w00\n(616×388×592, 9.37 µm)", fontsize=9.8, fontweight="bold")
    axes[1, 0].set_ylabel(f"PHerc0125\n(384×384×192, {n_wraps_0125} GT wraps)", fontsize=9.8, fontweight="bold")

    fig.suptitle(
        "ScrollPrize/villa spiral-fitting Input Head-to-Head — HoloLock vs Raw WSM v3 & Un-locked m7 Rays",
        fontsize=13.2, fontweight="bold", y=0.972,
    )
    fig.subplots_adjust(left=0.075, right=0.98, top=0.895, bottom=0.095, wspace=0.22, hspace=0.34)
    out_png = fig_dir / "spiral_fitting_head_to_head.png"
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
