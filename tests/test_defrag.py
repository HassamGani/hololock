"""Unit tests for CT bridge linking and safe post-continuation chart defragmentation."""

import numpy as np
import pytest

from hololock import hololock_core
from hololock.seams import ct_bridge_edges, defrag_charts


def _two_panels(gap: float = 14.0, minor_cols: int = 3, major_cols: int = 6, rows: int = 5):
    x1, y1 = np.meshgrid(4.0 + np.arange(major_cols) * 5.0, 4.0 + np.arange(rows) * 5.0)
    x2, y2 = np.meshgrid(
        4.0 + (major_cols - 1) * 5.0 + gap + np.arange(minor_cols) * 5.0,
        4.0 + np.arange(rows) * 5.0,
    )
    p1 = np.stack([x1, y1, np.full_like(x1, 10.0)], axis=-1).reshape(-1, 3)
    p2 = np.stack([x2, y2, np.full_like(x2, 10.0)], axis=-1).reshape(-1, 3)
    pos = np.concatenate([p1, p2], axis=0).astype(np.float32)
    chart = np.concatenate([np.zeros(len(p1), np.int32), np.ones(len(p2), np.int32)])
    winding = np.full(len(pos), 3, dtype=np.int32)
    n = len(pos)
    ct = np.zeros((21, int(pos[:, 1].max()) + 8, int(pos[:, 0].max()) + 8), dtype=np.float32)
    ct[10] = 1.0
    surfels = {
        "pos": pos,
        "normal": np.tile([0.0, 0.0, 1.0], (n, 1)).astype(np.float32),
        "fiber_dir": np.tile([1.0, 0.0, 0.0], (n, 1)).astype(np.float32),
        "fiber_coh": np.ones(n, dtype=np.float32),
        "planarity": np.ones(n, dtype=np.float32),
        "junction_risk": np.zeros(n, dtype=np.float32),
        "theta": np.zeros(n, dtype=np.float32),
    }
    return surfels, chart, winding, ct.copy(), ct


def test_defrag_merges_safe_same_winding_shard():
    sf, chart, winding, prob, ct = _two_panels(gap=14.0, minor_cols=3, major_cols=6)
    merged, links, n_merges = defrag_charts(sf, chart, winding, prob, ct, [], [])
    assert n_merges == 1
    assert np.unique(merged).size == 1
    assert links.shape[0] == 2 and links.shape[1] >= 1
    np.testing.assert_array_equal(winding[links[0]], winding[links[1]])


@pytest.mark.parametrize("reason", ["winding", "cut", "ct_gap", "prob_gap", "collision", "normal", "fiber", "risk", "gap", "major_pair"])
def test_defrag_rejects_unsafe_merges(reason):
    gap = 26.0 if reason == "gap" else 14.0
    minor = 14 if reason == "major_pair" else 3
    sf, chart, winding, prob, ct = _two_panels(gap=gap, minor_cols=minor, major_cols=15 if reason == "major_pair" else 6)
    right = chart == 1
    cut_u, cut_v = [], []
    if reason == "winding":
        winding[right] += 1
    elif reason == "cut":
        cut_u, cut_v = [0], [int(np.nonzero(right)[0][0])]
    elif reason == "ct_gap":
        ct[:, :, 31:41] = 0.0
    elif reason == "prob_gap":
        prob[:, :, 31:41] = 0.0
    elif reason == "collision":
        # Place one point of chart 1 directly 8 vx above chart 0 (radial collision)
        idx_r = int(np.nonzero(right)[0][0])
        sf["pos"][idx_r] = sf["pos"][0] + [0.0, 0.0, 8.0]
    elif reason == "normal":
        sf["normal"][right] = [0.6, 0.0, 0.8]
    elif reason == "fiber":
        sf["fiber_dir"][right] = [0.0, 1.0, 0.0]
    elif reason == "risk":
        sf["junction_risk"][right] = 0.8
    merged, links, n_merges = defrag_charts(sf, chart, winding, prob, ct, cut_u, cut_v)
    assert n_merges == 0
    assert links.size == 0
    np.testing.assert_array_equal(merged, chart)


def test_defrag_mixed_winding_raises():
    sf, chart, winding, prob, ct = _two_panels()
    winding[0] += 1
    with pytest.raises(ValueError):
        defrag_charts(sf, chart, winding, prob, ct, [], [])


def test_ct_bridge_edges_connects_cracked_components_only_with_ridge():
    sf, chart, _, _, ct = _two_panels(gap=16.0, minor_cols=3, major_cols=4)
    pos = sf["pos"]
    u, v = np.where(np.triu(np.linalg.norm(pos[:, None] - pos, axis=2) <= 6.0, 1))
    graph = {
        "u": u.astype(np.int32),
        "v": v.astype(np.int32),
        "k": np.zeros(len(u), dtype=np.int32),
        "w": np.ones(len(u), dtype=np.float32),
        "kind": np.zeros(len(u), dtype=np.uint8),
    }
    comp_before = hololock_core.components(len(pos), graph["u"], graph["v"], graph["kind"] == 0)
    assert len(np.unique(comp_before)) == 2

    # Missing CT ridge across the gap -> zero bridge edges added
    ct_gap = ct.copy()
    ct_gap[:, :, 21:33] = 0.0
    g_no = ct_bridge_edges(sf, graph, ct_gap, d_min=11.5, d_max=22.0)
    assert len(g_no["u"]) == len(graph["u"])

    # Continuous CT ridge across the gap -> components bridged with k=0 edges
    g_br = ct_bridge_edges(sf, graph, ct, d_min=11.5, d_max=22.0)
    assert len(g_br["u"]) > len(graph["u"])
    assert np.all(g_br["k"][len(graph["u"]) :] == 0)
    comp_after = hololock_core.components(len(pos), g_br["u"], g_br["v"], g_br["kind"] == 0)
    assert len(np.unique(comp_after)) == 1
