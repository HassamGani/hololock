import numpy as np
import pytest

from hololock.seams import continue_charts


@pytest.mark.parametrize("case", ["unique", "fork", "cut", "bend", "offset", "winding", "collision", "weak"])
def test_uncut_continuation(case):
    pos = np.array([[5*i, 0, 0] for i in range(5)], np.float32)
    n = np.tile(np.array([0, 0, 1], np.float32), (len(pos), 1))
    chart = np.array([0, -1, -1, 1, 0], np.int32)
    w = np.full(len(pos), -2, np.int32)
    edges = [(0, 1), (1, 2)]
    cut = np.empty((2, 0), np.int32)
    if case == "fork":
        edges.append((2, 3))
    elif case == "cut":
        cut = np.array([[2], [4]])
    elif case == "bend":
        n[0] = [0., .6, .8]
    elif case == "offset":
        pos[0, 2] = 2
    elif case == "winding":
        w[1:3] += 1
    elif case == "collision":
        pos[4] = pos[2] + [0, 0, 6]
    for order in [edges, edges[::-1]]:
        u, v = np.array(order).T
        strength = np.full(len(u), .01 if case == "weak" else .5)
        result = continue_charts(dict(pos=pos, normal=n), chart, w, u, v, strength, *cut)
        np.testing.assert_array_equal(result, [0, 0, 0, 1, 0] if case == "unique" else chart)


def test_concurrent_attachments_cannot_create_a_collision():
    pos = np.array([[0, 0, 0], [8, 0, 0], [8, 0, 5], [16, 0, 5]], np.float32)
    sf = dict(pos=pos, normal=np.tile([0., 0., 1.], (4, 1)))
    ids = np.array([0, -1, -1, 0], np.int32)
    result = continue_charts(sf, ids, np.zeros_like(ids), np.array([0, 2]), np.array([1, 3]),
                             np.ones(2), np.array([], int), np.array([], int))
    np.testing.assert_array_equal(result, ids)


@pytest.mark.parametrize("gate", [False, True])
def test_compact_features_preserve_crest_samples(gate):
    from hololock import hololock_core
    from hololock.stage1_crest import compute_stage1_features, extract_crest_surfels

    rng = np.random.default_rng(42)
    ct = rng.integers(0, 256, size=(17, 21, 23), dtype=np.uint8)
    mask = (ct > 128).astype(np.uint8) * 255
    np.testing.assert_array_equal(hololock_core.crest_histogram(ct), np.bincount(ct.ravel(), minlength=256))
    args = (ct, mask, np.zeros((17, 2)), np.ones(3))
    full, compact = [compute_stage1_features(*args, use_junction_gate=gate, compact=c) for c in (False, True)]
    sf, reduced = [extract_crest_surfels(f) for f in (full, compact)]
    assert len(sf["pos"])
    for key in sf:
        np.testing.assert_array_equal(sf[key], reduced[key])


def test_continuation_stops_at_unsupported_grid_boundary():
    from hololock.stage3_mesh import _parameterize_sheet_to_grid

    x, y = np.meshgrid(np.arange(24, 56, 5), np.arange(24, 51, 5))
    pos = np.stack([x, y, np.full_like(x, 10)], axis=-1).reshape(-1, 3).astype(np.float32)
    normals = np.tile([0., 0., 1.], (len(pos), 1))
    volume = np.zeros((21, 80, 80), np.float32)
    volume[10, 24:50, 12:55] = 1.
    grid = _parameterize_sheet_to_grid(pos, normals, np.zeros((21, 2)), np.zeros(3), step_vx=2.5,
                                       support=dict(prob=volume, ct_smooth=volume))
    xyz = grid["xyz"][grid["valid"]]
    assert 11 <= xyz[:, 0].min() < 16
    assert xyz[:, 0].max() <= 55
    assert (grid["xyz"][~grid["valid"]] == -1).all()
