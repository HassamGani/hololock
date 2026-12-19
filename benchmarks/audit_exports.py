import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import label

from run_benchmarks import SCROLLS


def audit_sheet(path):
    meta = json.loads((path / "meta.json").read_text())
    if meta.get("format") != "tifxyz" or meta.get("scale") != [.4, .4]:
        raise ValueError(f"{path}: unexpected format or spacing")
    axes = [tifffile.imread(path / f"{axis}.tif") for axis in "xyz"]
    if not all(a.ndim == 2 and a.dtype == np.float32 and np.isfinite(a).all() for a in axes):
        raise ValueError(f"{path}: invalid coordinates")
    xyz = np.stack(axes, -1)
    valid = xyz[..., 2] > 0
    if list(valid.shape) != meta["shape_hw"] or valid.sum() != meta["valid_nodes"]:
        raise ValueError(f"{path}: incorrect shape or node count")
    if label(valid)[1] != 1 or (xyz[~valid] != -1).any():
        raise ValueError(f"{path}: disconnected mask or bad sentinel")
    w = tifffile.imread(path / "winding.tif")
    if w.shape != valid.shape or (w[valid] != meta["winding"]).any() or (w[~valid] != -32768).any():
        raise ValueError(f"{path}: inconsistent winding")
    points = xyz[valid]
    if not np.array_equal(meta["bbox"], [points.min(0), points.max(0)]):
        raise ValueError(f"{path}: inconsistent bounding box")
    quads = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    if not quads.any():
        raise ValueError(f"{path}: no quads")
    return len(points), int(quads.sum()), float(points[:, 2].min())


def main():
    parser = argparse.ArgumentParser(description="Verify the four development crops' raw exported TIFF channels")
    parser.add_argument("tifxyz", type=Path)
    root = parser.parse_args().tifxyz
    report = {}
    for scroll in SCROLLS:
        paths = sorted(p for p in (root / scroll).iterdir() if p.is_dir())
        if len(paths) != 40:
            raise ValueError(f"{scroll}: expected 40 meshes, found {len(paths)}")
        vertices, quads, z = zip(*(audit_sheet(p) for p in paths))
        report[scroll] = dict(meshes=len(paths), vertices=sum(vertices), quads=sum(quads), min_z=min(z))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
