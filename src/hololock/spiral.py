import hashlib
import json
from pathlib import Path

import numpy as np


def export_spiral(result, lo_xyz, path):
    """Write villa's winding_inference_crossings v1 store, one two-point ray per retained step."""
    u, v, k = result.edge_u, result.edge_v, result.edge_k
    valid = ((result.edge_kind == 1) & (np.abs(k) == 1)
             & (result.sheet_id[u] >= 0) & (result.sheet_id[v] >= 0)
             & (result.sheet_id[u] != result.sheet_id[v])
             & (result.winding[v] - result.winding[u] == k))
    i = np.where(k[valid] > 0, u[valid], v[valid])
    j = np.where(k[valid] > 0, v[valid], u[valid])
    if not len(i):
        raise ValueError("No active inter-sheet winding pairs to export")
    points = np.asarray(result.pos, np.float32) + np.asarray(lo_xyz, np.float32)
    n = len(i)
    arrays = {
        "ray_origin_zyx": points[i, ::-1],
        "ray_step_zyx": (points[j] - points[i])[:, ::-1],
        "crossing_t": np.tile(np.array([0, 1], np.float32), n),
        "crossing_level": np.tile(np.array([0, 1], np.int16), n),
        "seed_winding": result.winding[i].astype(np.int32),
        "crossing_offsets": np.arange(0, 2 * n + 1, 2, dtype=np.int64),
    }
    out = Path(path)
    shard = out / "shard-00000"
    shard.mkdir(parents=True, exist_ok=False)
    descriptions = {}
    for key, a in arrays.items():
        file = shard / f"{key}.npy"
        np.save(file, a, allow_pickle=False)
        descriptions[key] = dict(file=file.name, dtype=a.dtype.str, shape=list(a.shape),
                                 sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    manifest = dict(artifact_type="winding_inference_crossings", format_version=1,
                    coordinate_order="zyx", num_rays=n, num_crossings=2 * n,
                    scroll=result.scroll, method=result.method,
                    shards=[dict(name=shard.name, arrays=descriptions)])
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    manifest["fingerprint"] = hashlib.sha256(encoded).hexdigest()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return n
