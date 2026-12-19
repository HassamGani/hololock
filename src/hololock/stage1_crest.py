"""Stage 1: multi-scale CT plate detection, fiber tensors and crest extraction."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import uniform_filter

from . import hololock_core
from .hololock_core import crest_convolve as _conv


def _gauss(sigma, order=0):
    radius = int(math.ceil(3.0 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    g = np.exp(-0.5 * (x / sigma) ** 2)
    g /= g.sum()
    if order == 1:
        return -(x / (sigma * sigma)) * g
    if order == 2:
        return ((x * x) / (sigma**4) - 1.0 / (sigma * sigma)) * g
    return g


def _smooth(vol, g):
    return _conv(_conv(_conv(vol, g, 0), g, 1), g, 2)


def _hessian(vol, sigma):
    g, d, dd = [_gauss(sigma, order) for order in range(3)]
    z = _conv(vol, g, 0)
    xx = _conv(_conv(z, g, 1), dd, 2)
    yy = _conv(_conv(z, dd, 1), g, 2)
    xy = _conv(_conv(z, d, 1), d, 2)
    del z
    zz = _conv(_conv(_conv(vol, dd, 0), g, 1), g, 2)
    dz = _conv(vol, d, 0)
    xz = _conv(_conv(dz, g, 1), d, 2)
    yz = _conv(_conv(dz, d, 1), g, 2)
    return xx, yy, zz, xy, xz, yz


def _structure(vol, sigma, rho):
    g, d = _gauss(sigma), _gauss(sigma, 1)
    z = _conv(vol, g, 0)
    gx = _conv(_conv(z, g, 1), d, 2)
    gy = _conv(_conv(z, d, 1), g, 2)
    del z
    gz = _conv(_conv(_conv(vol, d, 0), g, 1), g, 2)
    kernel = _gauss(rho)
    xx = _smooth(gx * gx, kernel)
    xy = _smooth(gx * gy, kernel)
    gx *= gz
    xz = _smooth(gx, kernel)
    del gx
    yy = _smooth(gy * gy, kernel)
    gy *= gz
    yz = _smooth(gy, kernel)
    del gy
    gz *= gz
    zz = _smooth(gz, kernel)
    return xx, yy, zz, xy, xz, yz


def _ct_levels(ct):
    if ct.dtype == np.uint8:
        hist = np.cumsum(hololock_core.crest_histogram(ct))
        q = (ct.size - 1) * np.array([0.10, 0.50, 0.90])
        lo = np.searchsorted(hist, np.floor(q), side="right")
        hi = np.searchsorted(hist, np.ceil(q), side="right")
        p10, med, p90 = lo + (q - np.floor(q)) * (hi - lo)
    else:
        p10, med, p90 = np.percentile(ct, [10, 50, 90])
    return float(med) / 255.0, max(0.05, float(p90 - p10) / 255.0)


def compute_stage1_features(
    ct: np.ndarray,
    m7: np.ndarray,
    umb_xy_at_z: np.ndarray,
    lo_xyz: np.ndarray,
    use_ct_enhance: bool = True,
    use_junction_gate: bool = True,
    use_mps: bool = True,
    compact=False,
) -> dict[str, Any]:
    """Compute features in C++ on CPU. The use_mps flag remains for API compatibility."""
    if ct.ndim != 3 or not ct.size or m7.shape != ct.shape:
        raise ValueError("Expected nonempty matching 3D CT and mask volumes")
    Z, Y, X = ct.shape
    if umb_xy_at_z.shape != (Z, 2) or np.shape(lo_xyz) != (3,):
        raise ValueError("Expected one umbilicus XY pair per slice and an XYZ origin")
    for vol in (ct, m7):
        if np.issubdtype(vol.dtype, np.floating) and not np.isfinite(vol).all():
            raise ValueError("Expected finite CT and mask intensities")
    ct_f = ct.astype(np.float32)
    ct_f /= 255.0
    m7_np = m7.astype(np.float32)
    m7_np /= 255.0
    g = _gauss(1.0)
    ct_smooth_cpu = _smooth(ct_f, g)
    prob = _smooth(m7_np, g)
    if compact:
        del m7_np
    ct_sheet_np = np.zeros(ct.shape, dtype=np.float32)
    if use_ct_enhance:
        ct_med, ct_iqr = _ct_levels(ct)
        ct_n = ct_f - ct_med
        ct_n /= ct_iqr
        np.clip(ct_n, -3.0, 4.0, out=ct_n)
        for sigma in (1.0, 1.8):
            plate = hololock_core.crest_sheetness(_hessian(ct_n, sigma), sigma * sigma)
            np.maximum(ct_sheet_np, plate, out=ct_sheet_np)
            del plate
        del ct_n
        ct_hi = ct_smooth_cpu - (ct_med + 0.25 * ct_iqr)
        ct_hi /= 0.65 * ct_iqr
        np.clip(ct_hi, 0.0, 1.0, out=ct_hi)
        ct_boost = (ct_sheet_np ** 1.2) * ct_hi
        np.maximum(ct_hi, ct_sheet_np, out=ct_hi)
        ct_hi *= 0.55
        ct_hi += 0.45
        prob *= ct_hi
        np.subtract(1.0, prob, out=prob)
        ct_boost *= 0.55
        np.subtract(1.0, ct_boost, out=ct_boost)
        prob *= ct_boost
        np.subtract(1.0, prob, out=prob)
        del ct_hi, ct_boost
    if compact:
        del ct_sheet_np

    st_j = _structure(prob, 1.0, 2.0)
    st_f = _structure(ct_f, 0.8, 2.5)
    del ct_f
    if use_junction_gate or not compact:
        n_s2, plan_s2 = hololock_core.crest_coarse_frames(st_j)
    s = 2
    if use_junction_gate:
        yy = np.arange(0, Y, s, dtype=np.float32)[None, :, None] + float(lo_xyz[1])
        xx = np.arange(0, X, s, dtype=np.float32)[None, None, :] + float(lo_xyz[0])
        rx = xx - umb_xy_at_z[::s, 0].astype(np.float32)[:, None, None]
        ry = yy - umb_xy_at_z[::s, 1].astype(np.float32)[:, None, None]
        flip = n_s2[..., 0] * rx + n_s2[..., 1] * ry < 0.0
        n_s2[flip] = -n_s2[flip]
        n_mean = np.stack([uniform_filter(n_s2[..., c], size=3) for c in range(3)], axis=-1)
        n_disp = np.clip(1.0 - np.linalg.norm(n_mean, axis=-1), 0.0, 1.0)
        plan_drop = np.clip((0.80 - plan_s2) / 0.45, 0.0, 1.0)
        p_s2 = prob[::s, ::s, ::s]
        p_thick = uniform_filter((p_s2 >= 0.25).astype(np.float32), size=5)
        thick_risk = np.clip((p_thick - 0.45) / 0.35, 0.0, 1.0)
        junc_s2 = np.clip(0.45 * plan_drop + 0.35 * np.clip(n_disp / 0.18, 0.0, 1.0) + 0.20 * thick_risk, 0.0, 1.0)
    else:
        junc_s2 = np.zeros(prob[::s, ::s, ::s].shape, dtype=np.float32)

    features = {
        "prob": prob,
        "ct_smooth": ct_smooth_cpu,
        "st_j": st_j,
        "st_f": st_f,
        "umb_xy_at_z": umb_xy_at_z,
        "lo_xyz": lo_xyz,
        "device": "cpu",
    }
    if compact:
        features["junction_risk_s2"] = junc_s2
    else:
        def upsample(a):
            return a.repeat(s, 0).repeat(s, 1).repeat(s, 2)[:Z, :Y, :X]

        features.update(m7_prob=m7_np, ct_sheet=ct_sheet_np, planarity=upsample(plan_s2),
                        junction_risk=upsample(junc_s2))
    return features


def query_surfel_frames(
    pos_xyz: np.ndarray,
    features: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact (normal, fiber_dir, fiber_coh, planarity, junction_risk) at surfel positions."""
    if len(pos_xyz) == 0:
        z3 = np.zeros((0, 3), np.float32)
        z1 = np.zeros((0,), np.float32)
        return z3, z3, z1, z1, z1

    Z, Y, X = features["prob"].shape
    ix = np.clip(np.rint(pos_xyz[:, 0]).astype(np.int32), 0, X - 1)
    iy = np.clip(np.rint(pos_xyz[:, 1]).astype(np.int32), 0, Y - 1)
    iz = np.clip(np.rint(pos_xyz[:, 2]).astype(np.int32), 0, Z - 1)
    if "wsm" in features:
        from .wsm import wsm_frames
        return wsm_frames(features, iz, iy, ix)

    jxx, jyy, jzz, jxy, jxz, jyz = [a[iz, iy, ix] for a in features["st_j"]]
    m = np.empty((len(pos_xyz), 3, 3), dtype=np.float32)
    m[:, 0, 0], m[:, 0, 1], m[:, 0, 2] = jxx, jxy, jxz
    m[:, 1, 0], m[:, 1, 1], m[:, 1, 2] = jxy, jyy, jyz
    m[:, 2, 0], m[:, 2, 1], m[:, 2, 2] = jxz, jyz, jzz
    w, v = np.linalg.eigh(m)  # ascending
    normal = v[:, :, 2].astype(np.float32)
    planarity = np.clip((w[:, 2] - w[:, 1]) / (w[:, 2] + 1e-6), 0.0, 1.0).astype(np.float32)

    # Orient outward from umbilicus
    umb = features["umb_xy_at_z"]
    lo = features["lo_xyz"]
    ux = umb[iz, 0]
    uy = umb[iz, 1]
    rx = (pos_xyz[:, 0] + float(lo[0])) - ux
    ry = (pos_xyz[:, 1] + float(lo[1])) - uy
    rlen = np.hypot(rx, ry) + 1e-6
    dot = normal[:, 0] * (rx / rlen) + normal[:, 1] * (ry / rlen)
    normal[dot < 0.0] = -normal[dot < 0.0]

    fiber_dir, fiber_coh = project_fibers(features, normal, iz, iy, ix)
    if "junction_risk_s2" in features:
        j_risk = features["junction_risk_s2"][iz // 2, iy // 2, ix // 2]
    else:
        j_risk = features["junction_risk"][iz, iy, ix].astype(np.float32)
    return normal, fiber_dir, fiber_coh, planarity, j_risk


def project_fibers(features, normal, iz, iy, ix):
    # Project CT fiber structure tensor onto the local tangent plane orthogonal to `normal`
    fxx, fyy, fzz, fxy, fxz, fyz = [a[iz, iy, ix] for a in features["st_f"]]
    fm = np.empty((len(normal), 3, 3), dtype=np.float32)
    fm[:, 0, 0], fm[:, 0, 1], fm[:, 0, 2] = fxx, fxy, fxz
    fm[:, 1, 0], fm[:, 1, 1], fm[:, 1, 2] = fxy, fyy, fyz
    fm[:, 2, 0], fm[:, 2, 1], fm[:, 2, 2] = fxz, fyz, fzz
    # Build tangent frame (t1, t2) orthogonal to normal
    ref = np.zeros_like(normal)
    ref[:, 2] = 1.0
    alt = np.abs(normal[:, 2]) > 0.9
    ref[alt] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    t1 = np.cross(ref, normal)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True) + 1e-9
    t2 = np.cross(normal, t1)
    # 2x2 projected fiber tensor: fiber runs along MIN gradient variance eigenvector!
    ft1 = np.einsum("nij,nj->ni", fm, t1)
    ft2 = np.einsum("nij,nj->ni", fm, t2)
    c11 = np.sum(t1 * ft1, axis=1)
    c22 = np.sum(t2 * ft2, axis=1)
    c12 = np.sum(t1 * ft2, axis=1)
    tr = c11 + c22
    disc = np.sqrt(np.maximum(0.0, (c11 - c22) ** 2 + 4.0 * c12 * c12))
    lam_max = 0.5 * (tr + disc)
    lam_min = 0.5 * (tr - disc)
    fiber_coh = np.clip((lam_max - lam_min) / (lam_max + 1e-6), 0.0, 1.0).astype(np.float32)
    # Eigenvector for lam_min (along fiber axis)
    ang = 0.5 * np.arctan2(2.0 * c12, c11 - c22) + 0.5 * math.pi
    fiber_dir = (np.cos(ang)[:, None] * t1 + np.sin(ang)[:, None] * t2).astype(np.float32)
    fiber_dir /= np.linalg.norm(fiber_dir, axis=1, keepdims=True) + 1e-9

    return fiber_dir, fiber_coh


def extract_crest_surfels(
    features: dict[str, Any],
    cell_stride: int = 5,
    prob_thresh: float = 0.22,
    use_ct_peak_snap: bool = True,
) -> dict[str, np.ndarray]:
    """Extract one oriented sub-voxel crest surfel per cell along the enhanced surface ridge."""
    prob = features["prob"]
    ct_smooth = features["ct_smooth"]
    Z, Y, X = prob.shape

    if cell_stride <= 0:
        raise ValueError("cell_stride must be positive")
    gz = Z // cell_stride
    gy = Y // cell_stride
    gx = X // cell_stride
    cropped = prob[: gz * cell_stride, : gy * cell_stride, : gx * cell_stride]
    blocks = cropped.reshape(gz, cell_stride, gy, cell_stride, gx, cell_stride).transpose(0, 2, 4, 1, 3, 5)
    flat = blocks.reshape(gz, gy, gx, cell_stride ** 3)
    best_val = flat.max(axis=-1)
    best_idx = flat.argmax(axis=-1)
    keep = best_val >= prob_thresh

    cz, cy, cx = np.nonzero(keep)
    bi = best_idx[cz, cy, cx]
    oz = bi // (cell_stride * cell_stride)
    oy = (bi // cell_stride) % cell_stride
    ox = bi % cell_stride

    pos = np.stack(
        [
            cx * cell_stride + ox,
            cy * cell_stride + oy,
            cz * cell_stride + oz,
        ],
        axis=1,
    ).astype(np.float32)
    score = best_val[cz, cy, cx].astype(np.float32)

    normal, fiber_dir, fiber_coh, planarity, j_risk = query_surfel_frames(pos, features)

    # Reject non-crest side voxels via 1D parabolic peak snapping along local normal (±2.5 vx)
    if len(pos) > 0 and use_ct_peak_snap:
        # Check probability profile at [-2, -1, 0, +1, +2] along normal
        ts = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)
        p_prof = np.empty((len(pos), len(ts)), dtype=np.float32)
        for ti, t in enumerate(ts):
            q = pos + t * normal
            qx = np.clip(np.rint(q[:, 0]).astype(np.int32), 0, X - 1)
            qy = np.clip(np.rint(q[:, 1]).astype(np.int32), 0, Y - 1)
            qz = np.clip(np.rint(q[:, 2]).astype(np.int32), 0, Z - 1)
            p_prof[:, ti] = prob[qz, qy, qx]
        best_t = p_prof.argmax(axis=1)
        # Parabolic sub-voxel refinement around peak index
        delta = ts[best_t].copy()
        mid = (best_t > 0) & (best_t < len(ts) - 1)
        if mid.any():
            im = np.nonzero(mid)[0]
            ym = p_prof[im, best_t[im] - 1]
            y0 = p_prof[im, best_t[im]]
            yp = p_prof[im, best_t[im] + 1]
            denom = ym - 2.0 * y0 + yp
            safe_d = np.where(np.abs(denom) > 1e-5, denom, 1.0)
            shift = np.where(np.abs(denom) > 1e-5, 0.5 * (ym - yp) / safe_d, 0.0)
            delta[im] += np.clip(shift, -0.75, 0.75)
        extent = np.array([X, Y, Z], dtype=np.float32)
        margin = (extent >= 3).astype(np.float32)
        pos = np.clip(pos + delta[:, None] * normal, margin, extent - 1 - margin)
        # Drop duplicate surfels that snapped within 2.1 vx of another higher-scoring surfel
        # (prevents double-layered walls on thick m7 bands!)
        order = np.argsort(-score)
        keep_mask = hololock_core.crest_deduplicate(pos, order)
        pos = pos[keep_mask]
        score = score[keep_mask]
        normal = normal[keep_mask]
        fiber_dir = fiber_dir[keep_mask]
        fiber_coh = fiber_coh[keep_mask]
        planarity = planarity[keep_mask]
        j_risk = j_risk[keep_mask]
    ix = np.clip(np.rint(pos[:, 0]).astype(np.int32), 0, X - 1)
    iy = np.clip(np.rint(pos[:, 1]).astype(np.int32), 0, Y - 1)
    iz = np.clip(np.rint(pos[:, 2]).astype(np.int32), 0, Z - 1)
    ct_val = ct_smooth[iz, iy, ix].astype(np.float32)

    # Also compute true radial spiral angle theta around umbilicus (for diagnostics & UV init)
    umb = features["umb_xy_at_z"]
    lo = features["lo_xyz"]
    dx_u = pos[:, 0] + float(lo[0]) - umb[iz, 0]
    dy_u = pos[:, 1] + float(lo[1]) - umb[iz, 1]
    theta = np.arctan2(dy_u, dx_u).astype(np.float32)
    # Unwrap within crop around median angle
    th0 = float(np.median(theta)) if len(theta) else 0.0
    theta = th0 + np.angle(np.exp(1j * (theta - th0))).astype(np.float32)

    return {
        "pos": pos,
        "normal": normal,
        "fiber_dir": fiber_dir,
        "fiber_coh": fiber_coh,
        "planarity": planarity,
        "junction_risk": j_risk,
        "score": score,
        "ct_val": ct_val,
        "theta": theta,
    }
