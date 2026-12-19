import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from hololock.cli import main
from hololock.spiral import export_spiral
from hololock.tifxyz_io import validate_tifxyz
from hololock.wsm import filter_wsm_links, load_wsm_npz


def test_wsm_forward_tensor_layout(tmp_path):
    path = tmp_path / "one.npz"
    band = np.zeros((1, 1, 2, 3, 4), np.float32)
    normal = np.repeat(band, 3, axis=1)
    normal[:, 0] = 1
    np.savez(path, band=band, phase=band, normal=normal, embedding=np.repeat(band, 32, axis=1))
    wsm = load_wsm_npz(path)
    np.testing.assert_array_equal(wsm["prob"], np.full((2, 3, 4), .5))
    assert wsm["embedding"].shape == (32, 2, 3, 4)
    assert wsm["normal"][:, 1, 2, 3].tolist() == [1, 0, 0]


@pytest.mark.parametrize("field,value", [
    ("normal_xyz", np.ones((2, 4, 4, 4))),
    ("band_p", np.full((4, 4, 4), 2.)),
    ("phase", np.full((4, 4, 4), np.nan)),
    ("embedding", np.ones((32, 4, 4, 3))),
])
def test_wsm_invalid_inputs(tmp_path, field, value):
    path = tmp_path / "bad.npz"
    data = dict(normal_xyz=np.ones((3, 4, 4, 4)), band_p=np.ones((4, 4, 4)),
                phase=np.ones((4, 4, 4)), embedding=np.ones((32, 4, 4, 4)))
    data[field] = value
    np.savez(path, **data)
    with pytest.raises(ValueError):
        load_wsm_npz(path)


def test_wsm_gates_both_tangent_cues_and_keeps_relative_rays():
    graph = dict(u=np.zeros(4, int), v=np.arange(1, 5), kind=np.array([0, 0, 0, 1]))
    pos = np.zeros((5, 3))
    pos[:, 0] = np.arange(5)
    wsm = dict(embedding=np.array([1., 1., -1., 1., -1.]).reshape(1, 1, 1, 5),
               phase=np.array([0., .1, 0., 1., 0.]).reshape(1, 1, 5))
    kept = filter_wsm_links(graph, pos, wsm)
    assert kept["v"].tolist() == [1, 4]


def test_wsm_atlas_v14_q_tensor_and_optional_embedding(tmp_path):
    # Atlas v14 / WSM v3 outputs (band, Q, phi_192) without a dedicated embedding head.
    path = tmp_path / "atlas_v14.npz"
    band = np.zeros((4, 4, 4), np.float32)
    n_zyx = np.array([0.0, 0.6, 0.8], dtype=np.float32)[:, None, None, None]
    third = 1.0 / 3.0
    q = np.empty((5, 4, 4, 4), np.float32)
    q[0] = n_zyx[0] * n_zyx[0] - third
    q[1] = n_zyx[1] * n_zyx[1] - third
    q[2] = n_zyx[0] * n_zyx[1]
    q[3] = n_zyx[0] * n_zyx[2]
    q[4] = n_zyx[1] * n_zyx[2]
    np.savez(path, band=band, Q=q, phi_192=np.zeros((4, 4, 4), np.float32))
    wsm = load_wsm_npz(path)
    assert wsm["embedding"] is None
    np.testing.assert_allclose(np.abs(wsm["normal"][:, 2, 2, 2]), [0.8, 0.6, 0.0], atol=1e-4)
    # Boundary clamping + phase-only tangent gate when embedding is omitted
    graph = dict(u=np.array([0, 0]), v=np.array([1, 2]), kind=np.array([0, 0]))
    pos = np.array([[10.0, 2.0, 2.0], [10.0, 2.0, 2.0], [0.0, 2.0, 2.0]], np.float32)
    phase = np.zeros((4, 4, 4), np.float32)
    phase[2, 2, 0] = 1.0
    wsm["phase"] = phase
    kept = filter_wsm_links(graph, pos, wsm)
    assert kept["v"].tolist() == [1]


def test_wsm_repeated_phase_planes_cli(tmp_path, monkeypatch):
    band = np.zeros((30, 30, 144), np.float32)
    band[..., 3::12] = 1
    normal = np.zeros((3, *band.shape), np.float32)
    normal[2] = -1
    np.savez(tmp_path / "wsm.npz", band_p=band, phase=np.zeros_like(band),
             embedding=band[None], normal_zyx=normal)
    meta = dict(lo_xyz=[100, 200, 300], umbilicus_data=dict(local_xy_at_z=[[0, 200]] * 30))
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    monkeypatch.setattr(sys, "argv", ["hololock", "trace", "--mode", "wsm", "--wsm-npz",
                                     str(tmp_path / "wsm.npz"), "--meta-json", str(tmp_path / "meta.json"),
                                     "--out-dir", str(tmp_path), "--export-spiral"])
    main()
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["diagnostics"]["render_source"] == "band_p"
    assert report["num_sheets"] == 12 and report["spiral_rays"] > 0
    sheets = list((tmp_path / "tifxyz").iterdir())
    assert len(sheets) == 12 and all(validate_tifxyz(path)["ok"] for path in sheets)
    levels = sorted(json.loads((path / "meta.json").read_text())["winding"] for path in sheets)
    assert np.all(np.diff(levels) == 1)
    step = np.load(tmp_path / "winding_inference/shard-00000/ray_step_zyx.npy")
    assert np.all(step[:, 2] == 12)


def test_spiral_exports_active_signed_rays_and_verifiable_hashes(tmp_path):
    res = SimpleNamespace(
        pos=np.array([[11, 4, 7], [1, 4, 7], [21, 4, 7]], np.float32),
        edge_u=np.array([0, 0, 0]), edge_v=np.array([1, 2, 1]), edge_k=np.array([-1, 1, 0]),
        edge_kind=np.array([1, 1, 0]), sheet_id=np.array([1, 0, -1]), winding=np.array([1, 0, 2]),
        scroll="test", method="test")
    assert export_spiral(res, [100, 200, 300], tmp_path) == 1
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    digest = manifest.pop("fingerprint")
    assert digest == hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    shard, = manifest["shards"]
    arrays = {}
    for name, record in shard["arrays"].items():
        path = tmp_path / shard["name"] / record["file"]
        assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        a = arrays[name] = np.load(path)
        assert list(a.shape) == record["shape"] and a.dtype.str == record["dtype"]
    assert arrays["crossing_offsets"].tolist() == [0, 2]
    assert arrays["crossing_level"].tolist() == [0, 1]
    pts = arrays["ray_origin_zyx"] + arrays["ray_step_zyx"] * arrays["crossing_t"][:, None]
    assert pts.tolist() == [[307, 204, 101], [307, 204, 111]]
    with pytest.raises(FileExistsError):
        export_spiral(res, [100, 200, 300], tmp_path)
    res.sheet_id[:] = -1
    with pytest.raises(ValueError, match="No active"):
        export_spiral(res, [100, 200, 300], tmp_path)


def test_duplicate_spiral_output_rejected_before_tracing(tmp_path, monkeypatch, capsys):
    (tmp_path / "winding_inference").mkdir()
    monkeypatch.setattr(sys, "argv", ["hololock", "trace", "--out-dir", str(tmp_path), "--export-spiral"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "Winding export already exists" in capsys.readouterr().err
    assert not (tmp_path / "tifxyz").exists()
