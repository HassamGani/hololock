import numpy as np
import pytest

from hololock import hololock_core


@pytest.mark.parametrize("sizes", [(2048,) * 4, (7000, 1000, 192)])
def test_parallel_contact_gradients_match_single_owner(sizes):
    rng = np.random.default_rng(42)
    n = sum(sizes)
    pts = rng.uniform(10, 20, (n, 3)).astype(np.float32)
    normals = np.tile(np.array([0, 0, 1], np.float32), (n, 1))
    target = rng.uniform(-1, 1, n).astype(np.float32)
    confidence = rng.uniform(.1, 1, n).astype(np.float32)
    u, v = rng.integers(0, n, (2, n * 2), dtype=np.int32)

    def solve(offsets):
        return hololock_core.optimize_mesh(
            pts, normals, target, confidence, [], [], [], u, v, offsets,
            [0] * len(offsets), (32, 32, 32), 2.5, 4.5, 12,
        )

    expected, violations = solve([0, n])
    actual, count = solve(np.cumsum((0, *sizes)).tolist())
    np.testing.assert_array_equal(actual, expected)
    assert count == violations
