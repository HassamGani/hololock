import numpy as np
from scipy.special import expit


def _q_to_normal_zyx(q: np.ndarray) -> np.ndarray:
    """Convert 5-ch traceless symmetric orientation tensor `(q_zz, q_yy, q_zy, q_zx, q_yx)` to unit ZYX normals."""
    q_zz, q_yy, q_zy, q_zx, q_yx = [q[i].astype(np.float32, copy=False) for i in range(5)]
    q_xx = -(q_zz + q_yy)
    p2 = q_zz * q_zz + q_yy * q_yy + q_xx * q_xx + 2.0 * (q_zy * q_zy + q_zx * q_zx + q_yx * q_yx)
    p = np.sqrt(np.maximum(p2 * (1.0 / 6.0), 1e-14))
    inv_p = 1.0 / p
    b00, b11, b22 = q_zz * inv_p, q_yy * inv_p, q_xx * inv_p
    b01, b02, b12 = q_zy * inv_p, q_zx * inv_p, q_yx * inv_p
    det_b = (
        b00 * (b11 * b22 - b12 * b12)
        - b01 * (b01 * b22 - b12 * b02)
        + b02 * (b01 * b12 - b11 * b02)
    )
    phi = np.arccos(np.clip(0.5 * det_b, -1.0, 1.0)) * (1.0 / 3.0)
    mu1 = np.where(p2 < 1e-12, 0.0, 2.0 * p * np.cos(phi)).astype(np.float32)

    m00, m11, m22 = q_zz - mu1, q_yy - mu1, q_xx - mu1
    r0 = np.stack((m00, q_zy, q_zx), axis=-1)
    r1 = np.stack((q_zy, m11, q_yx), axis=-1)
    r2 = np.stack((q_zx, q_yx, m22), axis=-1)
    c0 = np.cross(r0, r1)
    c1 = np.cross(r0, r2)
    c2 = np.cross(r1, r2)
    n0 = np.sum(c0 * c0, axis=-1, keepdims=True)
    n1 = np.sum(c1 * c1, axis=-1, keepdims=True)
    n2 = np.sum(c2 * c2, axis=-1, keepdims=True)
    best = np.where(n0 >= n1, c0, c1)
    bn = np.maximum(n0, n1)
    best = np.where(n2 > bn, c2, best)
    bn = np.maximum(bn, n2)
    fb = np.zeros_like(best)
    fb[..., 0] = 1.0
    vec = np.where(bn > 1e-18, best / np.sqrt(np.maximum(bn, 1e-18)), fb).astype(np.float32)
    return np.moveaxis(vec, -1, 0)


def load_wsm_npz(path):
    with np.load(path, allow_pickle=False) as data:
        def field(*names, channels=False):
            keys = [name for name in names if name in data.files]
            if len(keys) != 1:
                raise ValueError(f"Expected exactly one of {names}")
            a = np.asarray(data[keys[0]], dtype=np.float32)
            while a.ndim > (4 if channels else 3) and a.shape[0] == 1:
                a = a[0]
            if a.ndim != (4 if channels else 3) or not a.size or not np.isfinite(a).all():
                raise ValueError(f"Expected finite single-crop {keys[0]} tensor")
            return a

        prob = field("band_p", "band")
        if "band" in data.files:
            prob = expit(prob)
        if prob.min() < 0 or prob.max() > 1:
            raise ValueError("band_p must be in [0, 1]")

        norm_keys = [k for k in ("normal_xyz", "normal_zyx", "normal", "Q") if k in data.files]
        if len(norm_keys) != 1:
            raise ValueError("Expected exactly one of ('normal_xyz', 'normal_zyx', 'normal', 'Q')")
        nk = norm_keys[0]
        if nk == "Q":
            q_arr = field("Q", channels=True)
            if q_arr.shape != (5, *prob.shape):
                raise ValueError("WSM Q tensor must have shape (5, Z, Y, X)")
            normal = _q_to_normal_zyx(q_arr)[::-1]
        else:
            normal = field(nk, channels=True)
            if nk == "normal_zyx":
                normal = normal[::-1]

        phase = field("phase", "phi_192")
        emb = field("embedding", channels=True) if "embedding" in data.files else None
        ct = field("ct") if "ct" in data.files else None
    if (normal.shape != (3, *prob.shape) or phase.shape != prob.shape or
            (emb is not None and emb.shape[1:] != prob.shape) or (ct is not None and ct.shape != prob.shape)):
        raise ValueError("WSM tensors must share one ZYX grid with three normal channels")
    return dict(prob=prob, normal=normal, phase=phase, embedding=emb, ct=ct)


def wsm_features(wsm, umb, lo):
    p = wsm["prob"]
    if umb.shape != (len(p), 2) or lo.shape != (3,) or not np.isfinite(umb).all() or not np.isfinite(lo).all():
        raise ValueError("Expected one finite umbilicus XY pair per slice and a finite XYZ origin")
    valid = np.einsum("i...,i...->...", wsm["normal"], wsm["normal"]) > 1e-8
    prob = np.where(valid, p, 0)
    return dict(wsm=wsm, prob=prob, ct_smooth=prob, umb_xy_at_z=umb, lo_xyz=lo, device="cpu")


def wsm_frames(features, iz, iy, ix):
    normal = features["wsm"]["normal"][:, iz, iy, ix].T
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
    radial = np.column_stack((ix, iy)) + features["lo_xyz"][:2] - features["umb_xy_at_z"][iz]
    normal[np.einsum("ij,ij->i", radial, normal[:, :2]) < 0] *= -1
    zero = np.zeros(len(ix), np.float32)
    return normal, np.zeros_like(normal), zero, features["prob"][iz, iy, ix], zero


def filter_wsm_links(graph, pos, wsm):
    shape_zyx = wsm["phase"].shape
    zyx = np.rint(pos).astype(np.intp).T[::-1]
    z = np.clip(zyx[0], 0, shape_zyx[0] - 1)
    y = np.clip(zyx[1], 0, shape_zyx[1] - 1)
    x = np.clip(zyx[2], 0, shape_zyx[2] - 1)
    phase = wsm["phase"][z, y, x]
    # Only tangent links require a common phase (and embedding when supplied by the model).
    # Outward rays carry relative integer steps even where absolute model phase drifts or saturates.
    tangent = graph["kind"] == 0
    u, v = graph["u"][tangent], graph["v"][tangent]
    keep = ~tangent
    ok = np.abs(phase[u] - phase[v]) < .45
    if wsm.get("embedding") is not None:
        emb = wsm["embedding"][:, z, y, x].T
        emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-6)
        ok = ok & (np.einsum("ij,ij->i", emb[u], emb[v]) >= .45)
    keep[tangent] = ok
    return {key: values[keep] for key, values in graph.items()}
