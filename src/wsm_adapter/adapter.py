"""Pure WSM v3 -> HoloLock C++20 holonomy lock + coupled tifxyz adapter.

Directly addresses the two documented open gaps of
`scrollprize/winding_surface_model_v3`:
  (a) greedy phase-histogram clustering drifts/merges past ~6 windings;
  (b) local uncoupled 49x49 planar decoders produce non-isometric, overlapping
      meshes without cross-slab stitching.

Design invariant: keep WSM v3 crossings pure on every ray (do NOT mix `windcon`
or binary `m7` crossings into the same ray graph, avoiding the ~23% coincidence
disagreement observed on overlapping rays).
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from eval.metrics import SheetResult
from hololock import hololock_core
from hololock.stage2_holonomy import (
    _decouple_overlapping_patches_mincut,
    compute_hodge_curl_residual,
    contract_to_patch_graph,
)
from hololock.stage3_mesh import export_grids_to_tifxyz, optimize_coupled_sheets
from hololock.stage4_render import render_sheets


@dataclass
class WSMInput:
    """Dense output tensors from `AtlasWindingModel` (WSM v3 / v4)."""

    band_p: np.ndarray       # (Z, Y, X) float32 in [0, 1]
    normal_zyx: np.ndarray   # (3, Z, Y, X) float32 unit normals in (z, y, x) order
    embedding: np.ndarray    # (C, Z, Y, X) float32 L2-normalized embedding (C=32)
    phase: np.ndarray        # (Z, Y, X) float32 continuous winding phase (~1.0/wrap)
    ct: np.ndarray | None = None  # optional (Z, Y, X) uint8/float32 CT for strip rendering


def load_wsm_npz(path: str | Path, ct_path: str | Path | None = None) -> WSMInput:
    """Load dense WSM v3 tensors from a .npz bundle."""
    d = np.load(path)
    band_p = np.asarray(d["band_p"], dtype=np.float32)
    if "normal_zyx" in d:
        normal_zyx = np.asarray(d["normal_zyx"], dtype=np.float32)
    elif "normal_xyz" in d:
        nxyz = np.asarray(d["normal_xyz"], dtype=np.float32)
        normal_zyx = nxyz[[2, 1, 0]]
    else:
        raise KeyError("Expected 'normal_zyx' or 'normal_xyz' in WSM .npz bundle")
    embedding = np.asarray(d["embedding"], dtype=np.float32)
    phase = np.asarray(d["phase"], dtype=np.float32)

    ct = None
    if ct_path is not None:
        cd = np.load(ct_path)
        ct = np.asarray(cd["ct"] if "ct" in cd else cd[cd.files[0]])
    elif "ct" in d:
        ct = np.asarray(d["ct"])

    return WSMInput(
        band_p=band_p,
        normal_zyx=normal_zyx,
        embedding=embedding,
        phase=phase,
        ct=ct,
    )


def _orient_normals_outward(
    pos_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    umb_xy_at_z: np.ndarray | None,
    lo_xyz: np.ndarray,
) -> np.ndarray:
    """Orient unit normals consistently outward away from the umbilicus."""
    out = nrm_xyz.copy().astype(np.float32)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    out = out / np.maximum(norms, 1e-6)
    if len(pos_xyz) == 0:
        return out

    if umb_xy_at_z is not None and len(umb_xy_at_z) > 0:
        iz = np.clip(np.rint(pos_xyz[:, 2]).astype(np.int32), 0, len(umb_xy_at_z) - 1)
        rx = pos_xyz[:, 0] + float(lo_xyz[0]) - umb_xy_at_z[iz, 0]
        ry = pos_xyz[:, 1] + float(lo_xyz[1]) - umb_xy_at_z[iz, 1]
        rlen = np.hypot(rx, ry) + 1e-6
        rad = np.stack([rx / rlen, ry / rlen, np.zeros_like(rx)], axis=1).astype(np.float32)
        dot = np.sum(out * rad, axis=1)
        flip = dot < 0.0
        out[flip] = -out[flip]
    else:
        # Canonical fallback when umbilicus is absent: align with dominant radial axis
        med_n = np.median(out, axis=0)
        axis = int(np.argmax(np.abs(med_n)))
        ref = np.zeros(3, dtype=np.float32)
        ref[axis] = 1.0 if med_n[axis] >= 0.0 else -1.0
        flip = (out @ ref) < 0.0
        out[flip] = -out[flip]
    return out


def extract_wsm_surfels(
    wsm: WSMInput,
    umb_xy_at_z: np.ndarray | None = None,
    lo_xyz: np.ndarray | None = None,
    cell_stride: int = 6,
    band_thresh: float = 0.50,
    nms_radius_vx: float = 2.5,
) -> dict[str, np.ndarray]:
    """Extract strided crest surfels carrying pure WSM v3 normal, 32-D embedding, and phase."""
    Z, Y, X = wsm.band_p.shape
    lo = np.zeros(3, dtype=np.float32) if lo_xyz is None else np.asarray(lo_xyz, dtype=np.float32)

    band_s = gaussian_filter(np.clip(wsm.band_p, 0.0, 1.0).astype(np.float32), sigma=0.7)
    n_z, n_y, n_x = wsm.normal_zyx
    emb_vol = wsm.embedding
    phase_vol = wsm.phase
    c_dim = emb_vol.shape[0]

    pos_list: list[tuple[float, float, float]] = []
    nrm_list: list[tuple[float, float, float]] = []
    emb_list: list[np.ndarray] = []
    phi_list: list[float] = []
    scr_list: list[float] = []

    half = max(1, cell_stride // 2)
    for cz in range(half, Z - half, cell_stride):
        for cy in range(half, Y - half, cell_stride):
            for cx in range(half, X - half, cell_stride):
                patch = band_s[
                    max(0, cz - half) : min(Z, cz + half + 1),
                    max(0, cy - half) : min(Y, cy + half + 1),
                    max(0, cx - half) : min(X, cx + half + 1),
                ]
                flat_i = int(np.argmax(patch))
                pv = float(patch.ravel()[flat_i])
                if pv < band_thresh:
                    continue
                dz, dy, dx = np.unravel_index(flat_i, patch.shape)
                vz = max(0, cz - half) + int(dz)
                vy = max(0, cy - half) + int(dy)
                vx = max(0, cx - half) + int(dx)

                nx = float(n_x[vz, vy, vx])
                ny = float(n_y[vz, vy, vx])
                nz = float(n_z[vz, vy, vx])
                nlen = float(np.sqrt(nx * nx + ny * ny + nz * nz))
                if nlen < 1e-4:
                    continue
                nx, ny, nz = nx / nlen, ny / nlen, nz / nlen

                # Sub-voxel parabolic crest refinement along local normal
                fx, fy, fz = float(vx), float(vy), float(vz)
                def _sample_b(px: float, py: float, pz: float) -> float:
                    ix = int(np.clip(round(px), 0, X - 1))
                    iy = int(np.clip(round(py), 0, Y - 1))
                    iz = int(np.clip(round(pz), 0, Z - 1))
                    return float(band_s[iz, iy, ix])

                bm = _sample_b(fx - nx, fy - ny, fz - nz)
                bp = _sample_b(fx + nx, fy + ny, fz + nz)
                denom = bm - 2.0 * pv + bp
                if abs(denom) > 1e-4:
                    shift = float(np.clip(0.5 * (bm - bp) / denom, -0.6, 0.6))
                    fx = float(np.clip(fx + shift * nx, 0.0, X - 1.0))
                    fy = float(np.clip(fy + shift * ny, 0.0, Y - 1.0))
                    fz = float(np.clip(fz + shift * nz, 0.0, Z - 1.0))

                iz0, iy0, ix0 = int(round(fz)), int(round(fy)), int(round(fx))
                ev = emb_vol[:, iz0, iy0, ix0].astype(np.float32)
                ev /= max(float(np.linalg.norm(ev)), 1e-6)

                pos_list.append((fx, fy, fz))
                nrm_list.append((nx, ny, nz))
                emb_list.append(ev)
                phi_list.append(float(phase_vol[iz0, iy0, ix0]))
                scr_list.append(pv)

    if not pos_list:
        return {
            "pos": np.zeros((0, 3), np.float32),
            "normal": np.zeros((0, 3), np.float32),
            "emb": np.zeros((0, c_dim), np.float32),
            "phase": np.zeros((0,), np.float32),
            "score": np.zeros((0,), np.float32),
            "fiber_dir": np.zeros((0, 3), np.float32),
            "fiber_coh": np.zeros((0,), np.float32),
            "junction_risk": np.zeros((0,), np.float32),
        }

    pos = np.asarray(pos_list, dtype=np.float32)
    nrm = _orient_normals_outward(pos, np.asarray(nrm_list, dtype=np.float32), umb_xy_at_z, lo)
    emb = np.asarray(emb_list, dtype=np.float32)
    phi = np.asarray(phi_list, dtype=np.float32)
    scr = np.asarray(scr_list, dtype=np.float32)

    # Deduplicate near-identical cell-boundary peaks by score priority
    if nms_radius_vx > 0 and len(pos) > 1:
        order = np.argsort(-scr)
        tree = cKDTree(pos)
        suppressed = np.zeros(len(pos), dtype=bool)
        keep_idx = []
        for idx in order:
            if suppressed[idx]:
                continue
            keep_idx.append(int(idx))
            nbrs = tree.query_ball_point(pos[idx], r=nms_radius_vx)
            for nb in nbrs:
                if nb != idx:
                    suppressed[nb] = True
        keep = np.asarray(keep_idx, dtype=np.int32)
        pos, nrm, emb, phi, scr = pos[keep], nrm[keep], emb[keep], phi[keep], scr[keep]

    # Placeholder fiber fields compatible with HoloLock Stage-2/3 helpers
    fdir = np.zeros_like(nrm)
    fdir[:, 2] = 1.0
    fcoh = np.zeros(len(pos), dtype=np.float32)
    jrisk = np.zeros(len(pos), dtype=np.float32)
    return {
        "pos": pos,
        "normal": nrm,
        "emb": emb,
        "phase": phi,
        "score": scr,
        "fiber_dir": fdir,
        "fiber_coh": fcoh,
        "junction_risk": jrisk,
    }


def build_wsm_surfel_graph(
    surfels: dict[str, np.ndarray],
    band_p: np.ndarray,
    cell_stride: int = 6,
    link_radius: float = 10.5,
    ray_min: float = 4.2,
    ray_max: float = 34.0,
    emb_same_thresh: float = 0.45,
    phase_same_tol: float = 0.45,
    use_emb_phase_gate: bool = True,
) -> dict[str, np.ndarray]:
    """Build pure WSM signed winding 1-form graph using 32-D embeddings + relative phase.

    Crucially, inter-sheet ray edges encode RELATIVE `+1` integer steps rather than
    global phase values, eliminating phase-drift collapse past ~6 windings!
    """
    pos = surfels["pos"]
    nrm = surfels["normal"]
    emb = surfels["emb"]
    phi = surfels["phase"]
    scr = surfels["score"]
    n = len(pos)
    if n == 0:
        ei = np.zeros((0,), np.int32)
        ef = np.zeros((0,), np.float32)
        return {"u": ei, "v": ei, "k": ei, "w": ef, "kind": np.zeros((0,), np.uint8)}

    Z, Y, X = band_p.shape
    tree = cKDTree(pos)
    pairs = tree.query_pairs(r=link_radius, output_type="ndarray")
    edge_map: dict[tuple[int, int], tuple[int, float, int]] = {}

    if len(pairs) > 0:
        u = pairs[:, 0].astype(np.int32)
        v = pairs[:, 1].astype(np.int32)
        diff = pos[v] - pos[u]
        dist = np.linalg.norm(diff, axis=1) + 1e-9
        n_cos = np.sum(nrm[u] * nrm[v], axis=1)
        n_avg = nrm[u] + nrm[v]
        n_avg /= np.linalg.norm(n_avg, axis=1, keepdims=True) + 1e-9
        oop = np.abs(np.sum(diff * n_avg, axis=1))
        ok = (n_cos >= 0.80) & (oop <= 2.4) & (oop / dist <= 0.30)
        u, v, dist, n_cos, oop = u[ok], v[ok], dist[ok], n_cos[ok], oop[ok]

        if len(u) > 0:
            # 5-point minimum valley check on WSM band probability
            min_p = np.full(len(u), 1e9, dtype=np.float32)
            mean_p = np.zeros(len(u), dtype=np.float32)
            for frac in (0.17, 0.33, 0.50, 0.67, 0.83):
                q = pos[u] + frac * (pos[v] - pos[u])
                qx = np.clip(np.rint(q[:, 0]).astype(np.int32), 0, X - 1)
                qy = np.clip(np.rint(q[:, 1]).astype(np.int32), 0, Y - 1)
                qz = np.clip(np.rint(q[:, 2]).astype(np.int32), 0, Z - 1)
                pv_f = band_p[qz, qy, qx]
                min_p = np.minimum(min_p, pv_f)
                mean_p += pv_f
            mean_p /= 5.0
            bridge_ok = (min_p >= 0.25) & (mean_p >= 0.35) & (min_p >= 0.45 * np.minimum(scr[u], scr[v]))
            u, v, dist, n_cos, oop, mean_p = (
                u[bridge_ok], v[bridge_ok], dist[bridge_ok], n_cos[bridge_ok], oop[bridge_ok], mean_p[bridge_ok]
            )

        if len(u) > 0:
            emb_cos = np.sum(emb[u] * emb[v], axis=1)
            dphi = np.abs(phi[v] - phi[u])
            if use_emb_phase_gate:
                # Reject edges where BOTH embedding diverges AND phase jumps across a wrap;
                # also reject hard embedding flips even if phase drifts flat past 6+ wraps!
                same_ok = (emb_cos >= emb_same_thresh) & (dphi <= phase_same_tol)
                # Rescue local seams where phase drifted smoothly slowly but embedding strongly matches:
                rescue_ok = (emb_cos >= 0.72) & (dphi <= 0.70) & (oop <= 1.5)
                gate = same_ok | rescue_ok
                u, v, dist, n_cos, oop, mean_p, emb_cos, dphi = (
                    u[gate], v[gate], dist[gate], n_cos[gate], oop[gate], mean_p[gate], emb_cos[gate], dphi[gate]
                )

        if len(u) > 0:
            n_term = np.clip((n_cos - 0.65) / 0.35, 0.05, 1.0) ** 1.4
            d_term = np.exp(-0.5 * (oop / 1.9) ** 2) * np.exp(-0.25 * (dist / (cell_stride * 1.45)) ** 2)
            emb_term = np.clip((emb_cos + 0.1) / 1.1, 0.15, 1.2)
            phi_term = np.exp(-0.5 * (dphi / 0.35) ** 2) if use_emb_phase_gate else np.ones_like(n_term)
            w_sheet = (n_term * d_term * np.clip(mean_p / 0.75, 0.2, 1.2) * emb_term * (0.45 + 0.55 * phi_term)).astype(np.float32)

            for ui, vi, wi in zip(u.tolist(), v.tolist(), w_sheet.tolist()):
                if wi >= 0.05:
                    a, b = (ui, vi) if ui < vi else (vi, ui)
                    edge_map[(a, b)] = (0, float(wi), 0)

    # Pure WSM outward normal-ray edges (relative +1 integer winding step!)
    nbr_lists = tree.query_ball_point(pos, r=ray_max)
    for ui in range(n):
        cands = nbr_lists[ui]
        if len(cands) <= 1:
            continue
        carr = np.asarray(cands, dtype=np.int32)
        carr = carr[carr != ui]
        diff = pos[carr] - pos[ui]
        dist = np.linalg.norm(diff, axis=1)
        ok_r = (dist >= ray_min) & (dist <= ray_max)
        if not ok_r.any():
            continue
        carr, diff, dist = carr[ok_r], diff[ok_r], dist[ok_r]
        proj = diff @ nrm[ui]
        ok_fwd = proj >= ray_min
        if not ok_fwd.any():
            continue
        carr, diff, dist, proj = carr[ok_fwd], diff[ok_fwd], dist[ok_fwd], proj[ok_fwd]
        perp = np.sqrt(np.maximum(0.0, dist * dist - proj * proj))
        ncos = nrm[carr] @ nrm[ui]
        ok_c = (perp <= 4.0) & (ncos >= 0.76)
        if not ok_c.any():
            continue
        carr, proj, perp, ncos = carr[ok_c], proj[ok_c], perp[ok_c], ncos[ok_c]
        best_j = int(np.argmin(proj))
        vi = int(carr[best_j])
        rdist = float(proj[best_j])
        rcos = float(ncos[best_j])
        rperp = float(perp[best_j])

        # Require an air/background valley in band_p between distinct wraps
        steps = np.linspace(0.25, 0.75, 5, dtype=np.float32)
        qs = pos[ui][None, :] + steps[:, None] * (pos[vi] - pos[ui])[None, :]
        qx = np.clip(np.rint(qs[:, 0]).astype(np.int32), 0, X - 1)
        qy = np.clip(np.rint(qs[:, 1]).astype(np.int32), 0, Y - 1)
        qz = np.clip(np.rint(qs[:, 2]).astype(np.int32), 0, Z - 1)
        min_p = float(band_p[qz, qy, qx].min())
        end_p = float(min(scr[ui], scr[vi]))
        valley = float(np.clip((end_p - min_p) / max(0.15, end_p), 0.0, 1.0))
        if rdist < 7.0 and valley < 0.25:
            continue

        # Local phase-difference consistency bonus (tolerant to global drift / wrap saturation!)
        dphi_r = float(phi[vi] - phi[ui])
        emb_c_r = float(np.dot(emb[ui], emb[vi]))
        if use_emb_phase_gate:
            # Ideal outward adjacent wrap has dphi ≈ +1.0 and lower embedding cosine
            phi_bonus = float(np.exp(-0.5 * ((dphi_r - 1.0) / 0.55) ** 2))
            sep_bonus = float(np.clip(1.0 - max(0.0, emb_c_r), 0.25, 1.0))
            w_ray = 0.95 * float(np.clip((rcos - 0.68) / 0.32, 0.15, 1.0)) * float(np.exp(-0.5 * (rperp / 2.5) ** 2)) * (0.45 + 0.55 * max(valley, 0.45)) * (0.40 + 0.40 * phi_bonus + 0.20 * sep_bonus)
        else:
            w_ray = 0.90 * float(np.clip((rcos - 0.68) / 0.32, 0.15, 1.0)) * float(np.exp(-0.5 * (rperp / 2.5) ** 2)) * (0.45 + 0.55 * max(valley, 0.45))

        if w_ray >= 0.08:
            a, b, k = (ui, vi, +1) if ui < vi else (vi, ui, -1)
            prev = edge_map.get((a, b))
            if prev is None or (prev[2] == 0 and rdist >= 5.5 and w_ray > prev[1] * 0.70) or (prev[2] == 1 and w_ray > prev[1]):
                edge_map[(a, b)] = (k, float(w_ray), 1)

    if not edge_map:
        ei = np.zeros((0,), np.int32)
        ef = np.zeros((0,), np.float32)
        return {"u": ei, "v": ei, "k": ei, "w": ef, "kind": np.zeros((0,), np.uint8)}

    keys = sorted(edge_map.keys())
    return {
        "u": np.array([a for a, _ in keys], dtype=np.int32),
        "v": np.array([b for _, b in keys], dtype=np.int32),
        "k": np.array([edge_map[k][0] for k in keys], dtype=np.int32),
        "w": np.array([edge_map[k][1] for k in keys], dtype=np.float32),
        "kind": np.array([edge_map[k][2] for k in keys], dtype=np.uint8),
    }


def trace_wsm_cube(
    scroll: str,
    wsm: WSMInput,
    umb_xy_at_z: np.ndarray | None = None,
    lo_xyz: np.ndarray | None = None,
    cell_stride: int = 6,
    mesh_step_vx: float = 3.0,
    band_thresh: float = 0.50,
    d_min_vx: float = 4.5,
    half_slab_vx: float = 5.0,
    min_sheet_surfels: int = 16,
    use_emb_phase_gate: bool = True,
    use_coupled_opt: bool = True,
    export_tifxyz_dir: str | Path | None = None,
    use_mps: bool = True,
) -> SheetResult:
    """Solve arbitrary-winding cycle-consistent sheets & coupled tifxyz grids from pure WSM v3."""
    t0 = time.perf_counter()
    Z, Y, X = wsm.band_p.shape
    lo = np.zeros(3, dtype=np.float32) if lo_xyz is None else np.asarray(lo_xyz, dtype=np.float32)
    if umb_xy_at_z is None:
        # Place virtual umbilicus far outside along -dominant normal if none supplied
        umb_arr = np.full((Z, 2), -1e4, dtype=np.float64)
    else:
        umb_arr = np.asarray(umb_xy_at_z, dtype=np.float64)

    surfels = extract_wsm_surfels(
        wsm, umb_xy_at_z=umb_xy_at_z, lo_xyz=lo, cell_stride=cell_stride, band_thresh=band_thresh
    )
    graph = build_wsm_surfel_graph(
        surfels, wsm.band_p, cell_stride=cell_stride, use_emb_phase_gate=use_emb_phase_gate
    )
    n = len(surfels["pos"])
    eu, ev, ek, ew, ekind = graph["u"], graph["v"], graph["k"], graph["w"], graph["kind"]

    diag: dict[str, Any] = {
        "mode": "wsm",
        "pure_wsm_source": True,
        "num_surfels_raw": n,
        "init_edges": int(len(eu)),
        "init_sheet_edges": int((ekind == 0).sum()),
        "init_ray_edges": int((ekind == 1).sum()),
    }

    if n == 0 or len(eu) == 0:
        return SheetResult(
            method="HoloLock_WSM",
            scroll=scroll,
            pos=surfels["pos"],
            normal=surfels["normal"],
            sheet_id=np.full(n, -1, np.int32),
            winding=np.zeros(n, np.int32),
            edge_u=eu,
            edge_v=ev,
            edge_k=ek,
            edge_kind=ekind,
            grids=[],
            runtime_s=time.perf_counter() - t0,
            diagnostics=diag,
        )

    # Helmholtz-Hodge decomposition + C++20 holonomy lock + Hodge-damped neck min-cut
    _, hodge_res = compute_hodge_curl_residual(n, eu, ev, ek, ew)
    lock_res = hololock_core.holonomy_lock(n, eu, ev, ek, ew, hodge_res, max_rounds=80, res_weight=4.5)
    alive = lock_res["alive"].astype(bool)
    curl_ok = alive & ~((ekind == 0) & (hodge_res >= 0.30))
    sub_eu, sub_ev, sub_ek, sub_ew, sub_ekind = (
        eu[curl_ok], ev[curl_ok], ek[curl_ok], ew[curl_ok], ekind[curl_ok]
    )
    sub_res = hodge_res[curl_ok]
    merge_mask = (sub_ekind == 0) & (sub_res < 0.20)
    merge_mask, mc_cuts = _decouple_overlapping_patches_mincut(
        surfels["pos"], surfels["normal"], sub_eu, sub_ev, sub_ew, sub_ekind, sub_res, merge_mask
    )

    node_pid, n_patches, pu, pv, pk, pw, _ = contract_to_patch_graph(
        n, sub_eu, sub_ev, sub_ek, sub_ew, sub_ekind, merge_mask
    )
    p_wind = hololock_core.solve_l1_winding(n_patches, pu, pv, pk, pw, max_iters=80)
    winding = p_wind[node_pid]
    # Shift minimum winding to 0 for readable integer indexing
    winding = winding - int(winding.min())

    consistent = (winding[sub_ev] - winding[sub_eu]) == sub_ek
    c_eu, c_ev, c_ek, c_ekind = (
        sub_eu[consistent], sub_ev[consistent], sub_ek[consistent], sub_ekind[consistent]
    )

    # Connected components over strictly cycle-consistent k==0 sheet edges
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    sheet_mask = c_ekind == 0
    for a, b in zip(c_eu[sheet_mask].tolist(), c_ev[sheet_mask].tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)

    sheet_id = np.full(n, -1, dtype=np.int32)
    nxt = 0
    for _, members in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(members) >= min_sheet_surfels:
            sheet_id[members] = nxt
            nxt += 1

    # Stage 3: Coupled multi-sheet isometric tifxyz optimization (replaces local uncoupled 49x49 grids!)
    # Zero-copy read-only broadcast views satisfy query_surfel_frames with 4 bytes of extra RAM.
    zero_view = np.broadcast_to(np.zeros((), dtype=np.float32), (Z, Y, X))
    st_zero = (zero_view,) * 6
    features_wsm = {
        "prob": wsm.band_p.astype(np.float32),
        "ct_smooth": (wsm.ct.astype(np.float32) if wsm.ct is not None else wsm.band_p.astype(np.float32)),
        "st_j": st_zero,
        "st_f": st_zero,
        "junction_risk": zero_view,
        "umb_xy_at_z": umb_arr,
        "lo_xyz": lo,
    }
    grids = optimize_coupled_sheets(
        surfels,
        sheet_id,
        winding,
        features_wsm,
        step_vx=mesh_step_vx,
        use_coupled_opt=use_coupled_opt,
        d_min_vx=d_min_vx,
        use_mps=use_mps,
        use_ct_refine=False,
    )

    # Stage 4: Adaptive Voronoi-clamped slab rendering (using CT if supplied, else band_p preview)
    render_vol = wsm.ct if wsm.ct is not None else (np.clip(wsm.band_p, 0.0, 1.0) * 255.0).astype(np.uint8)
    grids = render_sheets(render_vol, grids, adaptive_clamp=True, half_slab_vx=half_slab_vx)

    if export_tifxyz_dir is not None:
        export_grids_to_tifxyz(grids, export_tifxyz_dir, lo, prefix=f"{scroll}_wsm")

    w_span = int(winding[sheet_id >= 0].max() - winding[sheet_id >= 0].min() + 1) if (sheet_id >= 0).any() else 0
    diag.update(
        {
            "hol_init_tri_bad": int(lock_res["init_tri_bad"]),
            "hol_final_tri_bad": int(lock_res["final_tri_bad"]),
            "hol_init_quad_bad": int(lock_res["init_quad_bad"]),
            "hol_final_quad_bad": int(lock_res["final_quad_bad"]),
            "hol_short_edges_cut": int(lock_res["edges_cut"]),
            "mincut_neck_edges_cut": int(mc_cuts),
            "inconsistent_dropped": int((~consistent).sum()),
            "n_patches": int(n_patches),
            "num_sheets": nxt,
            "num_windings_spanned": w_span,
            "emb_dim": int(surfels["emb"].shape[1]),
        }
    )

    return SheetResult(
        method="HoloLock_WSM",
        scroll=scroll,
        pos=surfels["pos"],
        normal=surfels["normal"],
        sheet_id=sheet_id,
        winding=winding,
        edge_u=c_eu,
        edge_v=c_ev,
        edge_k=c_ek,
        edge_kind=c_ekind,
        grids=grids,
        runtime_s=time.perf_counter() - t0,
        diagnostics=diag,
    )


def stitch_wsm_slabs(
    scroll: str,
    slabs: list[tuple[int, int, WSMInput]],
    umb_xy_at_z: np.ndarray | None = None,
    lo_xyz: np.ndarray | None = None,
    voxel_um: float = 8.64,
    cell_stride: int = 6,
    mesh_step_vx: float = 3.0,
    emb_seam_cos_min: float = 0.40,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Stitch overlapping WSM v3 slabs using geometry + normals + 32-D embedding cosine similarity."""
    t0 = time.perf_counter()
    if not slabs:
        raise ValueError("slabs list must be non-empty")
    total_z = max(z1 for _, z1, _ in slabs)
    _, Y, X = slabs[0][2].band_p.shape
    lo = np.zeros(3, dtype=np.float32) if lo_xyz is None else np.asarray(lo_xyz, dtype=np.float32)

    slab_nodes: list[dict[str, Any]] = []
    for si, (z0, z1, wsm_s) in enumerate(slabs):
        slab_lo = np.array([lo[0], lo[1], lo[2] + z0], dtype=np.float32)
        umb_s = None if umb_xy_at_z is None else umb_xy_at_z[z0:z1]
        surf = extract_wsm_surfels(wsm_s, umb_xy_at_z=umb_s, lo_xyz=slab_lo, cell_stride=cell_stride)
        res = trace_wsm_cube(
            scroll=f"{scroll}_s{si}",
            wsm=wsm_s,
            umb_xy_at_z=umb_s,
            lo_xyz=slab_lo,
            cell_stride=cell_stride,
            mesh_step_vx=mesh_step_vx,
            use_coupled_opt=False,
        )
        act = res.sheet_id >= 0
        pos_v = res.pos.copy()
        pos_v[:, 2] += float(z0)
        # Re-query exact embeddings at active surfels
        iz = np.clip(np.rint(res.pos[act, 2]).astype(np.int32), 0, wsm_s.band_p.shape[0] - 1)
        iy = np.clip(np.rint(res.pos[act, 1]).astype(np.int32), 0, Y - 1)
        ix = np.clip(np.rint(res.pos[act, 0]).astype(np.int32), 0, X - 1)
        emb_a = wsm_s.embedding[:, iz, iy, ix].T.astype(np.float32)
        emb_a /= np.maximum(np.linalg.norm(emb_a, axis=1, keepdims=True), 1e-6)
        slab_nodes.append(
            {
                "z0": z0,
                "z1": z1,
                "pos": pos_v[act],
                "normal": res.normal[act],
                "emb": emb_a,
                "sheet_id": res.sheet_id[act],
                "winding": res.winding[act],
            }
        )

    # Index global sheet nodes
    sheet_map: dict[tuple[int, int], int] = {}
    sheet_local_w: list[int] = []
    sheet_sizes: list[int] = []
    for si, sn in enumerate(slab_nodes):
        for lsid in sorted(int(v) for v in np.unique(sn["sheet_id"])):
            ms = sn["sheet_id"] == lsid
            gid = len(sheet_map)
            sheet_map[(si, lsid)] = gid
            vals, cnts = np.unique(sn["winding"][ms], return_counts=True)
            sheet_local_w.append(int(vals[np.argmax(cnts)]))
            sheet_sizes.append(int(ms.sum()))

    n_sheets_all = len(sheet_map)
    seam_votes: list[tuple[int, int, int, float, float, float]] = []
    for si in range(len(slabs) - 1):
        za0, za1, _ = slabs[si]
        zb0, zb1, _ = slabs[si + 1]
        ov_lo, ov_hi = max(za0, zb0), min(za1, zb1)
        if ov_hi <= ov_lo:
            continue
        sa, sb = slab_nodes[si], slab_nodes[si + 1]
        ma = (sa["pos"][:, 2] >= ov_lo + 1) & (sa["pos"][:, 2] <= ov_hi - 1)
        mb = (sb["pos"][:, 2] >= ov_lo + 1) & (sb["pos"][:, 2] <= ov_hi - 1)
        pa, na, ea_s, sida = sa["pos"][ma], sa["normal"][ma], sa["emb"][ma], sa["sheet_id"][ma]
        pb, nb, eb_s, sidb = sb["pos"][mb], sb["normal"][mb], sb["emb"][mb], sb["sheet_id"][mb]
        if len(pa) == 0 or len(pb) == 0:
            continue
        tree_b = cKDTree(pb)
        dists, nn = tree_b.query(pa, k=1, distance_upper_bound=4.5)
        fin = np.isfinite(dists)
        ia = np.nonzero(fin)[0]
        ib = nn[ia]
        ncos = np.sum(na[ia] * nb[ib], axis=1)
        ecos = np.sum(ea_s[ia] * eb_s[ib], axis=1)
        ok = (ncos >= 0.82) & (ecos >= emb_seam_cos_min)
        ia, ib, dk, ncos, ecos = ia[ok], ib[ok], dists[ia[ok]], ncos[ok], ecos[ok]

        pair_d: dict[tuple[int, int], list[float]] = defaultdict(list)
        pair_nc: dict[tuple[int, int], list[float]] = defaultdict(list)
        pair_ec: dict[tuple[int, int], list[float]] = defaultdict(list)
        for u_i, v_i, d_v, nc_v, ec_v in zip(ia.tolist(), ib.tolist(), dk.tolist(), ncos.tolist(), ecos.tolist()):
            ga = sheet_map[(si, int(sida[u_i]))]
            gb = sheet_map[(si + 1, int(sidb[v_i]))]
            pair_d[(ga, gb)].append(float(d_v))
            pair_nc[(ga, gb)].append(float(nc_v))
            pair_ec[(ga, gb)].append(float(ec_v))
        for (ga, gb), dlist in pair_d.items():
            if len(dlist) >= 4:
                seam_votes.append((ga, gb, len(dlist), float(np.median(dlist)), float(np.median(pair_nc[(ga, gb)])), float(np.median(pair_ec[(ga, gb)]))))

    # Solve global integer winding shifts across WSM slab seams via C++20 holonomy_lock + solve_l1_winding
    edge_dedup: dict[tuple[int, int], tuple[int, float, int]] = {}
    for ga, gb, cnt, md, mc, ec in seam_votes:
        a, b, k = (ga, gb, sheet_local_w[ga] - sheet_local_w[gb]) if ga < gb else (gb, ga, sheet_local_w[gb] - sheet_local_w[ga])
        w_e = float(cnt) * mc * max(0.2, ec) / (1.0 + 0.35 * md)
        prev = edge_dedup.get((a, b))
        if prev is None or w_e > prev[1]:
            edge_dedup[(a, b)] = (k, w_e, 0)

    for si, sn in enumerate(slab_nodes):
        s_gids = [sheet_map[(si, int(ls))] for ls in sorted(np.unique(sn["sheet_id"]))]
        if len(s_gids) >= 2:
            hub = max(s_gids, key=lambda g: sheet_sizes[g])
            for g in s_gids:
                if g == hub:
                    continue
                a, b = (hub, g) if hub < g else (g, hub)
                if (a, b) not in edge_dedup:
                    edge_dedup[(a, b)] = (0, 1.0, 1)

    if edge_dedup:
        keys = sorted(edge_dedup.keys())
        eu = np.array([a for a, _ in keys], dtype=np.int32)
        ev = np.array([b for _, b in keys], dtype=np.int32)
        ek = np.array([edge_dedup[k][0] for k in keys], dtype=np.int32)
        ew = np.array([edge_dedup[k][1] for k in keys], dtype=np.float32)
        ekd = np.array([edge_dedup[k][2] for k in keys], dtype=np.uint8)
        lock = hololock_core.holonomy_lock(n_sheets_all, eu, ev, ek, ew, np.zeros(len(eu), np.float32), max_rounds=40, res_weight=1.0)
        alive = lock["alive"].astype(bool)
        shifts = hololock_core.solve_l1_winding(n_sheets_all, eu[alive], ev[alive], ek[alive], ew[alive], max_iters=80)
        global_w = np.array([sheet_local_w[g] + int(shifts[g]) for g in range(n_sheets_all)], dtype=np.int32)
        global_w -= int(global_w.min())
        sm = ekd == 0
        seam_consistency = float(((shifts[ev[sm]] - shifts[eu[sm]]) == ek[sm]).mean()) if sm.any() else 1.0
    else:
        global_w = np.array(sheet_local_w, dtype=np.int32)
        seam_consistency = 1.0

    # Union mutually agreed seam-matched sheets
    parent = list(range(n_sheets_all))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for ga, gb, cnt, md, _, _ in sorted(seam_votes, key=lambda t: -t[2]):
        if global_w[ga] == global_w[gb] and cnt >= 4 and md <= 3.5:
            ra, rb = find(ga), find(gb)
            if ra != rb:
                parent[rb] = ra

    all_pos, all_nrm, all_sid, all_wind = [], [], [], []
    for si, sn in enumerate(slab_nodes):
        za0, za1, _ = slabs[si]
        keep_lo = za0 if si == 0 else (slabs[si - 1][1] + za0) // 2
        keep_hi = za1 if si == len(slabs) - 1 else (za1 + slabs[si + 1][0]) // 2
        mz = (sn["pos"][:, 2] >= keep_lo) & (sn["pos"][:, 2] < keep_hi)
        if not mz.any():
            continue
        all_pos.append(sn["pos"][mz])
        all_nrm.append(sn["normal"][mz])
        all_sid.append(np.array([find(sheet_map[(si, int(ls))]) for ls in sn["sheet_id"][mz].tolist()], dtype=np.int32))
        all_wind.append(np.array([global_w[sheet_map[(si, int(ls))]] for ls in sn["sheet_id"][mz].tolist()], dtype=np.int32))

    cat_pos = np.concatenate(all_pos, axis=0)
    cat_nrm = np.concatenate(all_nrm, axis=0)
    cat_sid_raw = np.concatenate(all_sid, axis=0)
    cat_wind = np.concatenate(all_wind, axis=0)

    vals, cnts = np.unique(cat_sid_raw, return_counts=True)
    order = np.argsort(-cnts)
    remap = {int(vals[i]): idx for idx, i in enumerate(order) if cnts[i] >= 16}
    cat_sid = np.array([remap.get(int(s), -1) for s in cat_sid_raw.tolist()], dtype=np.int32)
    act_m = cat_sid >= 0

    umb_arr = np.full((total_z, 2), -1e4, dtype=np.float64) if umb_xy_at_z is None else np.asarray(umb_xy_at_z, dtype=np.float64)
    zero_view = np.broadcast_to(np.zeros((), dtype=np.float32), (total_z, Y, X))
    st_zero = (zero_view,) * 6
    feat_lite = {
        "prob": zero_view,
        "st_j": st_zero,
        "st_f": st_zero,
        "junction_risk": zero_view,
        "umb_xy_at_z": umb_arr,
        "lo_xyz": lo,
    }
    grids = optimize_coupled_sheets(
        {"pos": cat_pos[act_m].astype(np.float32), "normal": cat_nrm[act_m].astype(np.float32)},
        cat_sid[act_m],
        cat_wind[act_m],
        feat_lite,
        step_vx=mesh_step_vx,
        use_coupled_opt=False,
    )
    if out_dir is not None:
        export_grids_to_tifxyz(grids, Path(out_dir) / "tifxyz", lo, prefix=f"{scroll}_wsm_stitched")

    w_span = int(cat_wind[act_m].max() - cat_wind[act_m].min() + 1) if act_m.any() else 0
    return {
        "report": {
            "scroll": scroll,
            "mode": "wsm",
            "num_slabs": len(slabs),
            "num_stitched_sheets": len(grids),
            "num_windings_spanned": w_span,
            "seam_links": len(seam_votes),
            "seam_winding_consistency": round(seam_consistency, 4),
            "runtime_s": round(time.perf_counter() - t0, 3),
        },
        "grids": grids,
    }
