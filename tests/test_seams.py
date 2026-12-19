import numpy as np
import pytest
from scipy.ndimage import label

from eval.metrics import SheetResult, evaluate_result
from hololock import hololock_core
from hololock.seams import grow, link_strength, stitch_charts
from hololock.stage2_holonomy import solve_hololock_stage2
from hololock.stage3_mesh import optimize_coupled_sheets


def panels(count=2, gap=12):
    x, y = np.meshgrid(5 + np.arange(4) * 5, 5 + np.arange(5) * 5)
    p = np.stack([x, y, np.full_like(x, 9)], axis=-1).reshape(-1, 3)
    pos = np.concatenate([p + [i * (15 + gap), 0, 0] for i in range(count)]).astype(np.float32)
    n = len(pos)
    chart = np.repeat(np.arange(count, dtype=np.int32), len(p))
    ct = np.zeros((20, 32, int(pos[:, 0].max()) + 6), np.float32)
    ct[9] = 1
    sf = dict(pos=pos, normal=np.tile([0, 0, 1], (n, 1)).astype(np.float32),
              fiber_dir=np.tile([1, 0, 0], (n, 1)).astype(np.float32),
              fiber_coh=np.ones(n, np.float32), planarity=np.ones(n, np.float32),
              junction_risk=np.zeros(n, np.float32), theta=np.zeros(n, np.float32))
    return sf, chart, np.full_like(chart, -3), ct.copy(), ct


def test_tangent_seam_with_reversed_fiber_axes():
    sf, chart, winding, prob, ct = panels()
    sf["fiber_dir"][chart == 1] *= -1
    merged, (u, v) = stitch_charts(sf, chart, winding, prob, ct, [], [])
    assert np.unique(merged).size == 1
    assert len(set(u)) == len(set(v)) == 2
    np.testing.assert_array_equal(winding[u], winding[v])


@pytest.mark.parametrize("reason", ["level", "cut", "fiber", "normal", "junction", "ct", "gap", "step"])
def test_reject_bad_seams(reason):
    sf, chart, winding, prob, ct = panels(gap=20 if reason == "gap" else 12)
    right = chart == 1
    if reason == "level":
        winding[right] += 1
    if reason == "fiber":
        sf["fiber_dir"][right] = [0, 1, 0]
    if reason == "normal":
        sf["normal"][right] = [.6, 0, .8]
    if reason == "junction":
        sf["junction_risk"][right] = 1
    if reason == "ct":
        ct[:, :, 21:32] = 0
    if reason == "step":
        sf["pos"][right, 2] += 2
    cut = ([3], [20]) if reason == "cut" else ([], [])
    merged, links = stitch_charts(sf, chart, winding, prob, ct, *cut)
    assert not links.size
    np.testing.assert_array_equal(merged, chart)


def test_collision_blocks_indirect_stitch():
    sf, chart, winding, prob, ct = panels(3)
    sf["pos"][-1] = sf["pos"][0] + [0, 0, 6]
    merged, links = stitch_charts(sf, chart, winding, prob, ct, [], [])
    assert links.shape == (2, 2)
    assert len(set(merged)) == 2 and merged[0] != merged[-1]


def test_mixed_winding_and_invalid_native_arrays():
    sf, chart, winding, prob, ct = panels()
    winding[0] += 1
    with pytest.raises(ValueError):
        stitch_charts(sf, chart, winding, prob, ct, [], [])
    with pytest.raises(ValueError):
        hololock_core.seam_pairs(sf["pos"], sf["normal"], chart[:-1], winding)


def test_precision_penalizes_curvature_and_incoherent_fibers():
    sf, *_ = panels()
    u, v = np.array([0, 4, 8]), np.array([1, 5, 9])
    sf["normal"][5] = [0, .6, .8]
    sf["fiber_dir"][9] = [0, 1, 0]
    straight, bent, crossed = link_strength(sf, u, v, np.ones(3))
    assert 0 < bent < straight and 0 < crossed < straight
    seeds = np.array([0, -1, -1, -1, 1])
    np.testing.assert_array_equal(grow(seeds, [0, 1, 2, 3], [1, 2, 3, 4], np.array([1, .01, .01, 1])),
                                  [0, 0, -1, 1, 1])


def test_stitch_reduces_measured_fragmentation_without_losing_surfels():
    sf, chart, _, prob, ct = panels()
    pos = sf["pos"]
    u, v = np.where(np.triu(np.linalg.norm(pos[:, None] - pos, axis=2) <= 5, 1))
    graph = dict(u=u, v=v, w=np.ones(len(u), np.float32), k=np.zeros(len(u), np.int32),
                 kind=np.zeros(len(u), np.uint8))
    features = dict(prob=prob, ct_smooth=ct, umb_xy_at_z=np.zeros((20, 2)), lo_xyz=np.zeros(3))
    scores = []
    for stitch in [False, True]:
        solution = solve_hololock_stage2(sf, graph, features=features, use_stitching=stitch)
        ids, wind = solution["sheet_id"], solution["winding"]
        assert (ids >= 0).all()
        a, b, k = (solution[key] for key in ("edge_u", "edge_v", "edge_k"))
        np.testing.assert_array_equal(wind[b] - wind[a], k)
        grids = optimize_coupled_sheets(sf, ids, wind, features, step_vx=3, use_coupled_opt=False)
        assert all(label(g["valid"])[1] == 1 for g in grids)
        result = SheetResult("seam", "flat", pos, sf["normal"], ids, wind, a, b, k,
                             solution["edge_kind"], grids, 0., solution["diagnostics"])
        scores.append(evaluate_result(result, pos, chart, np.zeros_like(chart), 1, 9.362))
    assert [m["num_sheets"] for m in scores] == [2, 1]
    assert scores[1]["largest_jump_free_sheet_cm2"] > scores[0]["largest_jump_free_sheet_cm2"]
    assert scores[1]["cycle_holonomy_defect_rate"] == scores[1]["dup_wrap_violation_rate"] == 0
