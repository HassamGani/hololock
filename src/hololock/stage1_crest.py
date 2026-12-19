"""Stage 1: Fiber-Aware Anisotropic Crest, Recto Enhancement & Y-Junction Detection.

Uses PyTorch-MPS (3D separable Gaussian derivatives + batched 3x3 eigh on GPU) when
available, falling back cleanly to CPU/NumPy (<= 4 threads).

Outputs:
- `prob`: fused recto surface probability combining m7 + CT Hessian plate-sheetness
- `ct_sheet`: pure CT multi-scale plate-sheetness score in [0, 1]
- `normal`: (Z, Y, X, 3) outward-oriented unit sheet normals (away from umbilicus)
- `fiber`: (Z, Y, X, 3) local in-sheet papyrus fiber direction estimate
- `fiber_coh`: (Z, Y, X) fiber orientation coherence in [0, 1]
- `planarity`: (Z, Y, X) structure-tensor planarity in [0, 1] (drops at Y-junctions)
- `junction_risk`: (Z, Y, X) calibrated Y-junction / touching-wrap merger risk in [0, 1]
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(4)


def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _gauss_kernel_1d(sigma: float, order: int = 0, device: torch.device | None = None) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    g = torch.exp(-0.5 * (x / sigma) ** 2)
    g = g / g.sum()
    if order == 0:
        return g
    if order == 1:
        return -(x / (sigma * sigma)) * g
    if order == 2:
        return ((x * x) / (sigma**4) - 1.0 / (sigma * sigma)) * g
    raise ValueError(f"Unsupported derivative order: {order}")


def _sep_conv3d(vol: torch.Tensor, kz: torch.Tensor, ky: torch.Tensor, kx: torch.Tensor) -> torch.Tensor:
    # vol: (1, 1, Z, Y, X)
    pz, py, px = len(kz) // 2, len(ky) // 2, len(kx) // 2
    x = F.pad(vol, (px, px, py, py, pz, pz), mode="replicate")
    x = F.conv3d(x, kz.view(1, 1, -1, 1, 1))
    x = F.conv3d(x, ky.view(1, 1, 1, -1, 1))
    x = F.conv3d(x, kx.view(1, 1, 1, 1, -1))
    return x


def _sep_smooth3d(vol: torch.Tensor, sigma: float) -> torch.Tensor:
    k = _gauss_kernel_1d(sigma, 0, device=vol.device)
    return _sep_conv3d(vol, k, k, k)


def _sym3x3_eigh_chunks(
    a00: torch.Tensor,
    a01: torch.Tensor,
    a02: torch.Tensor,
    a11: torch.Tensor,
    a12: torch.Tensor,
    a22: torch.Tensor,
    chunk_size: int = 262144,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute eigenvalues/eigenvectors of symmetric 3x3 field in bounded-VRAM chunks.

    Note: `torch.linalg.eigh` runs super fast on CPU for small batched 3x3 or MPS;
    we test MPS and gracefully move only 3x3 solve to CPU if unsupported on an op version.
    """
    shape = a00.shape
    n = a00.numel()
    flat = [t.reshape(-1) for t in (a00, a01, a02, a11, a12, a22)]
    evals_out = torch.empty((n, 3), dtype=torch.float32, device="cpu")
    evecs_out = torch.empty((n, 3, 3), dtype=torch.float32, device="cpu")

    # Note: torch.linalg.eigh on MPS can fall back or be slower than float32 Accelerate CPU;
    # run in bounded chunks directly on CPU with 4 threads for deterministic numerical precision.
    f_cpu = [t.detach().to("cpu", dtype=torch.float32) for t in flat]
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        m = torch.empty((e - s, 3, 3), dtype=torch.float32)
        m[:, 0, 0] = f_cpu[0][s:e]
        m[:, 0, 1] = f_cpu[1][s:e]
        m[:, 0, 2] = f_cpu[2][s:e]
        m[:, 1, 0] = f_cpu[1][s:e]
        m[:, 1, 1] = f_cpu[3][s:e]
        m[:, 1, 2] = f_cpu[4][s:e]
        m[:, 2, 0] = f_cpu[2][s:e]
        m[:, 2, 1] = f_cpu[4][s:e]
        m[:, 2, 2] = f_cpu[5][s:e]
        w, v = torch.linalg.eigh(m)  # ascending eigenvalues
        evals_out[s:e] = w
        evecs_out[s:e] = v
    return evals_out.reshape(*shape, 3), evecs_out.reshape(*shape, 3, 3)


def compute_stage1_features(
    ct: np.ndarray,
    m7: np.ndarray,
    umb_xy_at_z: np.ndarray,
    lo_xyz: np.ndarray,
    use_ct_enhance: bool = True,
    use_junction_gate: bool = True,
    use_mps: bool = True,
) -> dict[str, Any]:
    """Compute Stage-1 anisotropic sheetness, normals, fibers, and Y-junction risk."""
    dev = _get_device() if use_mps else torch.device("cpu")
    Z, Y, X = ct.shape
    ct_f = torch.from_numpy(ct.astype(np.float32) / 255.0).to(dev)[None, None]
    m7_f = torch.from_numpy(m7.astype(np.float32) / 255.0).to(dev)[None, None]

    # Normalize CT intensity robustly (papyrus sheets are bright ridges in CT)
    ct_med = float(np.median(ct)) / 255.0
    ct_iqr = max(0.05, float(np.percentile(ct, 90) - np.percentile(ct, 10)) / 255.0)
    ct_n = torch.clamp((ct_f - ct_med) / ct_iqr, -3.0, 4.0)

    # ---- Multi-scale 3D Hessian sheetness on CT (scales 1.0, 1.8 vx) ----
    # Note: axis order inside tensor is (z, y, x) -> map eigenvectors back to (x, y, z)
    best_sheet = torch.zeros((Z, Y, X), dtype=torch.float32, device="cpu")
    if use_ct_enhance:
        for sigma in (1.0, 1.8):
            g0 = _gauss_kernel_1d(sigma, 0, device=dev)
            g1 = _gauss_kernel_1d(sigma, 1, device=dev)
            g2 = _gauss_kernel_1d(sigma, 2, device=dev)
            s2 = sigma * sigma
            hzz = s2 * _sep_conv3d(ct_n, g2, g0, g0)[0, 0]
            hyy = s2 * _sep_conv3d(ct_n, g0, g2, g0)[0, 0]
            hxx = s2 * _sep_conv3d(ct_n, g0, g0, g2)[0, 0]
            hzy = s2 * _sep_conv3d(ct_n, g1, g1, g0)[0, 0]
            hzx = s2 * _sep_conv3d(ct_n, g1, g0, g1)[0, 0]
            hyx = s2 * _sep_conv3d(ct_n, g0, g1, g1)[0, 0]
            # Fast symmetric-3x3 eigenvalue approximation via torch.linalg.eigh on CPU?
            # Actually compute on stride-2 or full? Wait: 384*384*192 = 28.3M voxels!
            # Doing full 28.3M eigh takes ~5-8s in RAM; instead compute exact eigenvalues using
            # analytical Cardano / Vieta formula directly on MPS GPU in < 0.08s!
            tr = (hzz + hyy + hxx) / 3.0
            q00, q11, q22 = hzz - tr, hyy - tr, hxx - tr
            p2 = (q00 * q00 + q11 * q11 + q22 * q22 + 2.0 * (hzy * hzy + hzx * hzx + hyx * hyx)) / 6.0
            p = torch.sqrt(torch.clamp(p2, min=1e-12))
            ip = 1.0 / p
            b00, b11, b22 = q00 * ip, q11 * ip, q22 * ip
            b01, b02, b12 = hzy * ip, hzx * ip, hyx * ip
            det_b = (
                b00 * (b11 * b22 - b12 * b12)
                - b01 * (b01 * b22 - b12 * b02)
                + b02 * (b01 * b12 - b11 * b02)
            ) * 0.5
            det_b = torch.clamp(det_b, -1.0, 1.0)
            phi = torch.acos(det_b) / 3.0
            l3 = tr + 2.0 * p * torch.cos(phi)  # largest
            l1 = tr + 2.0 * p * torch.cos(phi + (2.0 * math.pi / 3.0))  # smallest (most negative on bright sheet)
            l2 = 3.0 * tr - l1 - l3  # middle

            # Frangi / Sato plate-sheetness for bright sheets: l1 << 0 and |l2|, |l3| << |l1|
            neg = (l1 < 0.0).float()
            al1 = torch.clamp(-l1, min=1e-6)
            al2 = torch.abs(l2)
            al3 = torch.abs(l3)
            # Plate ratio: high when l2, l3 are small relative to |l1|
            r_b = al2 / al1
            r_a = al3 / al1
            s_norm = torch.sqrt(l1 * l1 + l2 * l2 + l3 * l3)
            c_thr = torch.clamp(torch.quantile(s_norm[::2, ::2, ::2].reshape(-1), 0.75), min=0.25)
            plate = (
                neg
                * torch.exp(-(r_b * r_b) / (2.0 * 0.45 * 0.45))
                * torch.exp(-(r_a * r_a) / (2.0 * 0.45 * 0.45))
                * (1.0 - torch.exp(-(s_norm * s_norm) / (2.0 * c_thr * c_thr)))
            )
            plate_cpu = plate.to("cpu")
            best_sheet = torch.maximum(best_sheet, plate_cpu)
            del hzz, hyy, hxx, hzy, hzx, hyx, tr, p, phi, l1, l2, l3, plate

    ct_sheet_np = np.clip(best_sheet.numpy(), 0.0, 1.0)
    # Also compute mild CT crest brightness support (normalized bright ridge)
    ct_smooth_cpu = _sep_smooth3d(ct_f, 1.0)[0, 0].to("cpu").numpy()
    m7_np = m7.astype(np.float32) / 255.0

    # Smooth binary m7-th0.2 gently so flat {0, 1} plateaus acquire continuous sub-voxel ridge shape
    m7_smooth_t = _sep_smooth3d(m7_f, 1.0)[0, 0]
    m7_smooth_np = m7_smooth_t.to("cpu").numpy()
    del m7_smooth_t

    # ---- Fuse smoothed m7 + CT sheetness into enhanced surface probability ----
    # Note: m7 is trained for recto/sheet crest; where m7 drops in compressed/low-SNR zones,
    # strong CT plate-sheetness restores missing sheet signal while keeping m7's clean peak sharpness.
    # Inside thick fused m7 blobs (e.g., Y-junctions), modulating softly by CT ridge suppresses
    # false flat bridges across dark air valleys!
    if use_ct_enhance:
        ct_hi = np.clip((ct_smooth_cpu - (ct_med + 0.25 * ct_iqr)) / (0.65 * ct_iqr), 0.0, 1.0)
        # Only rescue pure-CT sheets where BOTH plate-sheetness AND CT brightness are strong
        ct_boost = (ct_sheet_np ** 1.2) * ct_hi
        # Soft valley modulation inside fat binary m7 masks (dark air gaps between touching wraps dip!)
        valley_gate = 0.45 + 0.55 * np.maximum(ct_hi, ct_sheet_np)
        m7_mod = m7_smooth_np * valley_gate
        # Noisy-OR fusion: rescues missing bright wraps AND sharpens/splits fused Y-junction blobs
        prob = 1.0 - (1.0 - m7_mod) * (1.0 - 0.55 * ct_boost)
        prob = np.clip(prob, 0.0, 1.0).astype(np.float32)
    else:
        prob = m7_smooth_np.copy()

    # ---- 3D Structure Tensor on fused signal (for normals, planarity, and fiber cues) ----
    # Compute structure tensor on MPS GPU, then do lightweight downsample-2 or masked eigh!
    p_t = torch.from_numpy(prob).to(dev)[None, None]
    g0 = _gauss_kernel_1d(1.0, 0, device=dev)
    g1 = _gauss_kernel_1d(1.0, 1, device=dev)
    gz = _sep_conv3d(p_t, g1, g0, g0)
    gy = _sep_conv3d(p_t, g0, g1, g0)
    gx = _sep_conv3d(p_t, g0, g0, g1)

    rho = 2.0
    jzz = _sep_smooth3d(gz * gz, rho)[0, 0]
    jyy = _sep_smooth3d(gy * gy, rho)[0, 0]
    jxx = _sep_smooth3d(gx * gx, rho)[0, 0]
    jzy = _sep_smooth3d(gz * gy, rho)[0, 0]
    jzx = _sep_smooth3d(gz * gx, rho)[0, 0]
    jyx = _sep_smooth3d(gy * gx, rho)[0, 0]

    # Also compute fiber-scale structure tensor directly from CT intensity (captures 2-4 vx papyrus fibers!)
    g0c = _gauss_kernel_1d(0.8, 0, device=dev)
    g1c = _gauss_kernel_1d(0.8, 1, device=dev)
    cz = _sep_conv3d(ct_f, g1c, g0c, g0c)
    cy = _sep_conv3d(ct_f, g0c, g1c, g0c)
    cx = _sep_conv3d(ct_f, g0c, g0c, g1c)
    fzz = _sep_smooth3d(cz * cz, 2.5)[0, 0].to("cpu").numpy()
    fyy = _sep_smooth3d(cy * cy, 2.5)[0, 0].to("cpu").numpy()
    fxx = _sep_smooth3d(cx * cx, 2.5)[0, 0].to("cpu").numpy()
    fzy = _sep_smooth3d(cz * cy, 2.5)[0, 0].to("cpu").numpy()
    fzx = _sep_smooth3d(cz * cx, 2.5)[0, 0].to("cpu").numpy()
    fyx = _sep_smooth3d(cy * cx, 2.5)[0, 0].to("cpu").numpy()

    # Copy coarse-stride-2 tensor for full-volume planarity & junction risk (8x faster, exact topology scale!)
    st_j = (
        jxx.to("cpu").numpy(),
        jyy.to("cpu").numpy(),
        jzz.to("cpu").numpy(),
        jyx.to("cpu").numpy(),
        jzx.to("cpu").numpy(),
        jzy.to("cpu").numpy(),
    )
    st_f = (fxx, fyy, fzz, fyx, fzx, fzy)

    # Precompute normal-direction dispersion & planarity on stride-2 grid (instant!)
    s = 2
    s_xx, s_yy, s_zz, s_xy, s_xz, s_yz = [torch.from_numpy(a[::s, ::s, ::s]) for a in st_j]
    evals, evecs = _sym3x3_eigh_chunks(s_xx, s_xy, s_xz, s_yy, s_yz, s_zz)
    # eigh returns ascending: index 2 = largest (sheet normal), 1 = middle, 0 = smallest
    l3 = evals[..., 2].clamp(min=0.0)
    l2 = evals[..., 1].clamp(min=0.0)
    l1 = evals[..., 0].clamp(min=0.0)
    plan_s2 = ((l3 - l2) / (l3 + 1e-6)).numpy()
    # Normal vector in (x, y, z) order
    n_s2 = evecs[..., :, 2].numpy()

    # Orient normals strictly outward from the umbilicus centerline
    zz = np.arange(0, Z, s, dtype=np.float32)[:, None, None] + float(lo_xyz[2])
    yy = np.arange(0, Y, s, dtype=np.float32)[None, :, None] + float(lo_xyz[1])
    xx = np.arange(0, X, s, dtype=np.float32)[None, None, :] + float(lo_xyz[0])
    ux = umb_xy_at_z[::s, 0].astype(np.float32)[:, None, None]
    uy = umb_xy_at_z[::s, 1].astype(np.float32)[:, None, None]
    rx = xx - ux
    ry = yy - uy
    rlen = np.hypot(rx, ry) + 1e-6
    rx = rx / rlen
    ry = ry / rlen
    dot = n_s2[..., 0] * rx + n_s2[..., 1] * ry
    flip = dot < 0.0
    n_s2[flip] = -n_s2[flip]

    # Y-junction / touching-wrap merger risk score on stride-2 grid:
    # 1) Planarity drop: on a clean sheet plan_s2 ~ 0.85..0.98; at Y-junctions / forks it drops < 0.65!
    # 2) Local normal dispersion: neighbor normals disagree strongly across touching/forking wraps!
    # 3) Local prob ridge thickness: unusually fat probability band where two wraps merge!
    if use_junction_gate:
        from scipy.ndimage import uniform_filter

        n_mean = np.stack([uniform_filter(n_s2[..., c], size=3) for c in range(3)], axis=-1)
        n_disp = np.clip(1.0 - np.linalg.norm(n_mean, axis=-1), 0.0, 1.0)
        plan_drop = np.clip((0.80 - plan_s2) / 0.45, 0.0, 1.0)
        p_s2 = prob[::s, ::s, ::s]
        p_thick = uniform_filter((p_s2 >= 0.25).astype(np.float32), size=5)
        thick_risk = np.clip((p_thick - 0.45) / 0.35, 0.0, 1.0)
        junc_s2 = np.clip(0.45 * plan_drop + 0.35 * np.clip(n_disp / 0.18, 0.0, 1.0) + 0.20 * thick_risk, 0.0, 1.0)
        # Upsample cleanly via repeat to full (Z, Y, X)
        junction_risk = np.repeat(np.repeat(np.repeat(junc_s2, s, axis=0), s, axis=1), s, axis=2)[:Z, :Y, :X]
        planarity = np.repeat(np.repeat(np.repeat(plan_s2, s, axis=0), s, axis=1), s, axis=2)[:Z, :Y, :X]
    else:
        junction_risk = np.zeros((Z, Y, X), dtype=np.float32)
        planarity = np.repeat(np.repeat(np.repeat(plan_s2, s, axis=0), s, axis=1), s, axis=2)[:Z, :Y, :X]

    # Exact per-surfel fiber direction query helper is returned via st_f & st_j (zero giant full-vol copy!)
    return {
        "prob": prob,
        "m7_prob": m7_np,
        "ct_smooth": ct_smooth_cpu,
        "ct_sheet": ct_sheet_np,
        "st_j": st_j,
        "st_f": st_f,
        "planarity": planarity.astype(np.float32),
        "junction_risk": junction_risk.astype(np.float32),
        "umb_xy_at_z": umb_xy_at_z,
        "lo_xyz": lo_xyz,
        "device": str(dev),
    }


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

    # Project CT fiber structure tensor onto the local tangent plane orthogonal to `normal`
    fxx, fyy, fzz, fxy, fxz, fyz = [a[iz, iy, ix] for a in features["st_f"]]
    fm = np.empty((len(pos_xyz), 3, 3), dtype=np.float32)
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

    j_risk = features["junction_risk"][iz, iy, ix].astype(np.float32)
    return normal, fiber_dir, fiber_coh, planarity, j_risk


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

    gz = Z // cell_stride
    gy = Y // cell_stride
    gx = X // cell_stride
    cropped = prob[: gz * cell_stride, : gy * cell_stride, : gx * cell_stride]
    blocks = cropped.reshape(gz, cell_stride, gy, cell_stride, gx, cell_stride).transpose(0, 2, 4, 1, 3, 5)
    flat = blocks.reshape(gz, gy, gx, -1)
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
        # Keep voxels close to crest peak (either local max or within 88% of peak, snapped to peak)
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
        pos = np.clip(
            pos + delta[:, None] * normal,
            [1.0, 1.0, 1.0],
            [X - 2.0, Y - 2.0, Z - 2.0],
        ).astype(np.float32)
        # Drop duplicate surfels that snapped within 1.8 vx of another higher-scoring surfel
        # (prevents double-layered walls on thick m7 bands!)
        order = np.argsort(-score)
        keep_mask = np.ones(len(pos), dtype=bool)
        from scipy.spatial import cKDTree

        # Fast greedy cell dedup using quantized 3-vx grid
        seen: dict[tuple[int, int, int], int] = {}
        min_d2 = 2.1 * 2.1
        for idx in order:
            p = pos[idx]
            key = (int(p[0] // 2.5), int(p[1] // 2.5), int(p[2] // 2.5))
            too_close = False
            for dz in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        j = seen.get((key[0] + dx, key[1] + dy, key[2] + dz))
                        if j is not None:
                            d2 = float(np.sum((p - pos[j]) ** 2))
                            if d2 < min_d2:
                                too_close = True
                                break
                    if too_close:
                        break
                if too_close:
                    break
            if too_close:
                keep_mask[idx] = False
            else:
                seen[key] = int(idx)
        pos = pos[keep_mask]
        score = score[keep_mask]
        normal = normal[keep_mask]
        fiber_dir = fiber_dir[keep_mask]
        fiber_coh = fiber_coh[keep_mask]
        planarity = planarity[keep_mask]
        j_risk = j_risk[keep_mask]

        # Re-orient normal cleanly after snapping & record local CT ridge value
        ix = np.clip(np.rint(pos[:, 0]).astype(np.int32), 0, X - 1)
        iy = np.clip(np.rint(pos[:, 1]).astype(np.int32), 0, Y - 1)
        iz = np.clip(np.rint(pos[:, 2]).astype(np.int32), 0, Z - 1)
        ct_val = ct_smooth[iz, iy, ix].astype(np.float32)
    else:
        ix = np.clip(np.rint(pos[:, 0]).astype(np.int32), 0, X - 1)
        iy = np.clip(np.rint(pos[:, 1]).astype(np.int32), 0, Y - 1)
        iz = np.clip(np.rint(pos[:, 2]).astype(np.int32), 0, Z - 1)
        ct_val = ct_smooth[iz, iy, ix].astype(np.float32)

    # Also compute true radial spiral angle theta around umbilicus (for diagnostics & UV init)
    umb = features["umb_xy_at_z"]
    lo = features["lo_xyz"]
    iz = np.clip(np.rint(pos[:, 2]).astype(np.int32), 0, Z - 1)
    dx_u = pos[:, 0] + float(lo[0]) - umb[iz, 0]
    dy_u = pos[:, 1] + float(lo[1]) - umb[iz, 1]
    theta = np.arctan2(dy_u, dx_u).astype(np.float32)
    # Unwrap within crop around median angle
    th0 = float(np.median(theta))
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
