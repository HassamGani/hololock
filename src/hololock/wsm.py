import numpy as np
from scipy.special import expit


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
        normal = field("normal_xyz", "normal_zyx", "normal", channels=True)
        if "normal_zyx" in data.files:
            normal = normal[::-1]
        phase = field("phase")
        emb = field("embedding", channels=True)
        ct = field("ct") if "ct" in data.files else None
    if (normal.shape != (3, *prob.shape) or phase.shape != prob.shape or
            emb.shape[1:] != prob.shape or (ct is not None and ct.shape != prob.shape)):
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
    z, y, x = np.rint(pos).astype(np.intp).T[::-1]
    emb = wsm["embedding"][:, z, y, x].T
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-6)
    phase = wsm["phase"][z, y, x]
    # Only tangent links require a common phase. Outward rays carry relative
    # integer steps even where absolute model phase drifts or saturates.
    tangent = graph["kind"] == 0
    u, v = graph["u"][tangent], graph["v"][tangent]
    keep = ~tangent
    keep[tangent] = ((np.einsum("ij,ij->i", emb[u], emb[v]) >= .45)
                     & (np.abs(phase[u] - phase[v]) < .45))
    return {key: values[keep] for key, values in graph.items()}
