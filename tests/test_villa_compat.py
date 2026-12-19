"""Tests for ScrollPrize/villa compatibility exporter & multi-slab planner."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.append(str(ROOT / "src"))

from eval.metrics import SheetResult
from stitch.multi_slab import plan_slabs
from villa_compat.exporter import export_spiral_fitting_bundle, verify_with_villa_rules
from hololock.tifxyz_io import write_tifxyz


def test_plan_slabs_coverage() -> None:
    slabs = plan_slabs(768, slab_z=320, overlap_z=96)
    assert slabs[0][0] == 0 and slabs[-1][1] == 768
    for (a0, a1), (b0, b1) in zip(slabs[:-1], slabs[1:]):
        assert a1 - b0 >= 96


def test_villa_compat_export_and_verify() -> None:
    u, v = np.meshgrid(np.arange(12, dtype=np.float32) * 3.0 + 10.0, np.arange(10, dtype=np.float32) * 3.0 + 20.0)
    n0 = np.broadcast_to(np.array([0.0, 0.0, 1.0], np.float32), (10, 12, 3)).copy()
    g0 = {"xyz": np.stack([u, v, np.full_like(u, 100.0)], axis=-1), "nrm": n0, "valid": np.ones((10, 12), bool), "step_vx": 3.0, "sheet_id": 0, "winding": 0}
    g1 = {"xyz": np.stack([u, v, np.full_like(u, 112.0)], axis=-1), "nrm": n0, "valid": np.ones((10, 12), bool), "step_vx": 3.0, "sheet_id": 1, "winding": 1}
    pos = np.concatenate([g0["xyz"].reshape(-1, 3), g1["xyz"].reshape(-1, 3)], axis=0)
    nrm = np.concatenate([g0["nrm"].reshape(-1, 3), g1["nrm"].reshape(-1, 3)], axis=0)
    sid = np.concatenate([np.zeros(120, np.int32), np.ones(120, np.int32)])
    wind = sid.copy()
    ei = np.zeros((0,), np.int32)
    res = SheetResult("HoloLock", "test", pos, nrm, sid, wind, ei, ei, ei, np.zeros((0,), np.uint8), [g0, g1], 0.1, {})
    with tempfile.TemporaryDirectory() as td:
        info = export_spiral_fitting_bundle(res, np.array([100, 200, 500], np.float32), td)
        assert info["num_tracks"] >= 2
        assert info["num_rel_pairs"] > 0
        assert info["wrap_check"]["global_surfel_dup_wrap_rate"] == 0.0
        assert (Path(td) / "surface_tracks.json").exists()
        assert (Path(td) / "relative_winding_pairs.json").exists()
        tpath = write_tifxyz(Path(td) / "s0", g0["xyz"] + np.array([100, 200, 500], np.float32), g0["valid"], step_vx=3.0)
        aud = verify_with_villa_rules(tpath)
        assert aud["ok"] is True and aud["scale_reciprocal_ok"] is True


if __name__ == "__main__":
    test_plan_slabs_coverage()
    test_villa_compat_export_and_verify()
    print("VILLA COMPAT + MULTI-SLAB TESTS PASSED!")
