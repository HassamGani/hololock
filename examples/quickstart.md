# Trace a Vesuvius crop

Run these three lines from the checkout in a Python 3.11+ environment with a C++20 compiler. Use an empty output directory.

```bash
python -m pip install '.[s3]'
hololock trace --scroll PHerc0125 --ct-zarr PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr/0 --m7-zarr PHerc0125/representations/predictions/surfaces/20250821151825-surface-20260413222639-surface-m7-L0-th0.2.zarr/0 --umbilicus PHerc0125/representations/umbilicus/20250821151825-umbilicus-20260808111524.json --centre-xyz 4306 3756 7001 --size-xyz 384 384 192 --export-spiral --out-dir outputs/PHerc0125
hololock validate-tifxyz outputs/PHerc0125/tifxyz
```

For another [public scan](https://scrollprize.org/data), replace the scroll ID, all three bucket-relative paths and the crop coordinates. Use aligned, full-resolution uint8 CT and m7 OME-Zarr v2 arrays at level `/0` and the same scan's umbilicus. Specify centre and size in XYZ voxels inside the volume. The reader requests intersecting chunks over HTTPS. Check `report.json` for sheet count, timing and exported ray count.

## Open the sheets in VC3D

1. Copy the **individual sheet folders** inside `outputs/PHerc0125/tifxyz/` into the matching scan's `.volpkg/paths/`, keeping each folder intact and avoiding existing names.
2. In [VC3D](https://github.com/ScrollPrize/villa/tree/main/volume-cartographer), choose **File → Open volpkg**, select the package and its full-resolution CT volume, then choose **Reload Surfaces**.
3. Select a surface ID and inspect the overlay around Z = 7001. The [tifxyz](https://github.com/ScrollPrize/villa/blob/main/lasagna/tifxyz_format.md) coordinates already include the crop origin. HoloLock writes up to 40 grids per run.

## Use the rays in spiral-fitting

`--export-spiral` creates `outputs/PHerc0125/winding_inference/`. Each active inter-sheet link with a consistent winding step becomes one inner-to-outer ray with two crossings in global ZYX coordinates. These are predicted relative constraints. Their winding differences are independent of the crop's absolute winding offset. Omit the flag for a single sheet without inter-sheet links.

In an existing [villa spiral dataset](https://github.com/ScrollPrize/villa/tree/main/spiral-fitting) for this scan, set `paths.winding_inference` in `spiral-scroll.json` to the absolute path of that directory. Keep the other dataset inputs, including the outer shell. In the fitting configuration, set `dense_spacing_mode` to `"winding_model"` and `winding_model_relative_pair_delta` to `[1, 1]` so the sampler requests adjacent crossings. Select a Z interval overlapping the crop, here [6905, 7097). The [upstream reader](https://github.com/ScrollPrize/villa/blob/f5798b2092cfb94a07d6b5d09aa1427d614e013d/spiral-fitting/winding_supervision.py) checks the v1 manifest and array hashes. A CPU check with this reader loaded two synthetic rays, sampled both adjacent and relative pairs, and rejected a corrupted shard. A full spiral fit remains untested.

## Trace WSM v3 outputs

For [WSM v3](https://huggingface.co/scrollprize/winding_surface_model_v3), export **one crop** of dense predictions from inference. HoloLock consumes NumPy tensors and runs the geometry solver on CPU. Model inference is separate.

```bash
hololock trace --mode wsm --wsm-npz predictions.npz --meta-json crop_meta.json --out-dir outputs/wsm --export-spiral
```

HoloLock defines the NPZ layout below. It uses the same four fields as the [villa AtlasWindingModel output](https://github.com/ScrollPrize/villa/blob/main/vesuvius/src/vesuvius/neural_tracing/winding_models/legacy/winding_surface_v4/winding_model.py) and accepts a leading singleton batch and singleton scalar channel. Confirm the normal order and use a full-resolution embedding on the same voxel grid as the other outputs. This snippet saves a single-crop PyTorch output dictionary named `pred` with XYZ normals.

```python
import numpy as np
np.savez("predictions.npz", **{k: pred[k].detach().float().cpu().numpy() for k in ("band", "normal", "embedding", "phase")})
```

| Field | Shape | Meaning |
|---|---|---|
| `band_p` or `band` | Z,Y,X | Recto probability in [0,1] or raw logits, respectively |
| `normal_xyz` or `normal_zyx` | 3,Z,Y,X | Normal components in the specified order. The key `normal` assumes XYZ. |
| `embedding` | D,Z,Y,X | Same-winding embedding, typically D = 32 |
| `phase` | Z,Y,X | Continuous winding coordinate in turns |
| `ct` (optional) | Z,Y,X | CT used only for strip rendering. Without it the strips show band probability. |

The crop metadata uses `lo_xyz` for the global voxel origin and `umbilicus_data.local_xy_at_z` for one **global** XY centre per crop slice. The CLI selects band peaks at probability ≥ 0.5 and orients normals away from the umbilicus. Tangent links require embedding cosine ≥ 0.45 and phase difference < 0.45 turns. Ray constraints use relative winding steps. The adapter excludes m7 and disables CT-based seam stitching and refinement.

The integration test uses 12 synthetic planes with repeating phase and embeddings. The four-scroll and held-out benchmark scores use CT and m7. They do not measure WSM v3 prediction quality.
