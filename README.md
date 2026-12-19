# HoloLock

HoloLock traces papyrus sheets through Herculaneum CT volumes. It combines CT ridges with binary `m7` surface masks, separates touching wraps using winding constraints, and exports VC3D `tifxyz` meshes. The MIT-licensed package runs on CPU with Python and C++20.

On four 384 × 384 × 192 development crops, Wave B reduced mean sheet jump from 2.13% to **1.00%** and mean piece count from 135.25 to **54.50**. Each full run exported 40 meshes. The four crops contain 110 ATLAS-15k patches grouped into 91 wraps. All scrolls use the same parameters.

| Method | Pieces | Median vx | R@2 | R@4 | Sheet jump | Same-wrap violations | Jump-free cm² | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A · GrowPatch | 42.75 | 6.221 | 15.54% | 37.47% | 54.68% | 72.447% | 0.301 | 2.007 s |
| B · HerculeX-style | 53.50 | 6.164 | 19.81% | 42.37% | 44.59% | 62.468% | 0.329 | 1.880 s |
| 5249bef | 81.75 | 2.076 | 51.74% | 78.99% | 4.12% | 12.350% | 0.896 | 31.253 s |
| b4c006c | 135.25 | 1.776 | 62.68% | 84.54% | 2.13% | 0.060% | 1.009 | 6.532 s |
| **Wave B** | 54.50 | 1.722 | 65.36% | 80.74% | 1.00% | 0.024% | 0.957 | 5.559 s |

The lower piece count comes largely from filtering uncertain fragments. Mean active surfels fell from 53,232 to 48,442. The largest jump-free area averaged 0.0680 cm². The new 2.5-voxel grid improves nearest-vertex recall. At the earlier 3-voxel spacing, Wave B measured 61.75% R@2. See [individual results, held-out checks, eleven ablations and the export audit](BENCHMARKS.md) and [raw measurements](benchmarks/results.json).

## Installation

Use Python 3.11+ with development headers and a C++20 compiler. The build uses standard C++ threads. Tested with Apple Clang 21 on macOS arm64 and GCC 13 on Linux x86_64.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
hololock --help
```

The default installation supports local crops and mesh validation. For S3 access, figures and testing, install the extras from the source checkout. Set `CXX=clang++` or `CXX=g++` to select the compiler.

```bash
python -m pip install -e '.[fetch,figures,test]'
python -m pytest -q tests
```

The wheel and editable install build the extension automatically. To force an in-place rebuild after editing a header, install `setuptools>=77` and `pybind11>=2.13` in the active environment, then run `python src/hololock/cpp/build_ext.py`.

## Trace a cached crop

The NPZ must contain aligned uint8 `ct` and `m7` arrays in ZYX order. The JSON supplies `lo_xyz` and one umbilicus XY pair per slice under `umbilicus_data.local_xy_at_z`.

```bash
hololock trace --input-npz data/cache/PHerc0800.npz \
  --meta-json data/cache/PHerc0800_meta.json --out-dir outputs/run_pherc0800
hololock validate-tifxyz outputs/run_pherc0800/tifxyz
```

The CLI defaults to `--mesh-step 2.5`. Use `--mesh-step 3` for the previous spacing or `--min-chart-support 0` to disable the planarity filter and recover smaller fragments. The CLI writes a timing report and up to 40 of the largest grids. Each directory contains `x.tif`, `y.tif`, `z.tif`, `winding.tif` and `meta.json`. The Python API `hololock.pipeline.run_hololock` returns all grids and the winding graph.

## Reproduce the benchmark

Use the source checkout with the extras installed. Skip the fetch step when the four cached crops, metadata and GT archives are already present in `data/cache`. Choose an empty output directory for each run.

```bash
python src/hololock/fetch_data.py
python benchmarks/run_benchmarks.py --output-dir /tmp/hololock-run
hololock validate-tifxyz /tmp/hololock-run/tifxyz
python benchmarks/make_figures.py --results-dir /tmp/hololock-run
```

The two held-out crops have a separate fetch and scoring command. Use a fresh directory outside the checkout. The selector reads only the annotation index to choose the crop centers.

```bash
python benchmarks/holdout.py --output-dir /tmp/hololock-heldout --fetch
python benchmarks/holdout.py --output-dir /tmp/hololock-heldout
```

### Trace Any Public Vesuvius S3 OME-Zarr Subvolume

```bash
hololock trace \
  --ct-zarr PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr/0 \
  --m7-zarr PHerc0125/representations/predictions/surfaces/20250821151825-surface-20260413222639-surface-m7-L0-th0.2.zarr/0 \
  --umbilicus PHerc0125/representations/umbilicus/20250821151825-umbilicus-20260808111524.json \
  --centre-xyz 4306 3756 7001 --size-xyz 384 384 192 \
  --scroll PHerc0125 --out-dir outputs/run_pherc0125

# Audit exported VC3D tifxyz directories
hololock validate-tifxyz outputs/run_pherc0125/tifxyz
```

---

## How it works

1. **Crest detection.** Separable Gaussian filters and analytic 3 × 3 eigensolves produce multiscale Hessian sheetness, structure tensors and junction risk. A normal profile refines each crest before spatial deduplication.
2. **Winding and sheet separation.** A spatial index finds tangent and outward ray links. A Hodge solve scores winding residuals. The cycle locker enumerates triangles and mixed quadrilaterals once and updates defect counts as edges fall away. Dinic cuts separate overlapping patches and optimize integer windings. Every retained link agrees with the winding difference. A constrained maximum-weight forest uses uncut links to form mesh charts, rejecting overlapping layers and excessive normal dispersion.
3. **Chart stitching and cuts.** Two spaced links must agree on winding, tangent geometry, fiber axes and CT ridge support. The solver propagates layer conflicts after each merge. High-risk regions grow from coherent cores. The planarity filter removes small unreliable regions and the solver recovers nearby points inside the original unstitched charts.
4. **Mesh optimization.** Cylindrical or PCA coordinates define a regular grid. Tangent correction compensates for asymmetric interpolation near gaps. The solver fits peaks in the combined CT and probability profile while balancing fiber-aligned smoothness, edge lengths and a soft inter-sheet barrier. Tangential relaxation brings 97.75% of grid edges within 10% of their target length.
5. **Rendering.** Each slab is clipped by projected clearance and by the normal-ray bisectors of nearby vertices from other grids, including sub-voxel gaps. The renderer combines a center-weighted mean and upper quartile of CT samples.

## Side-by-Side Visual Comparisons

### Cross-Section Sheet Tracing (4 Scrolls, XY Slice `z=96`)
![Cross-section sheet tracing comparison across 4 scrolls](docs/figures/cross_sections_4scrolls.png)

### Flattened Recto CT Strips (Largest Sheet per Method)
Each panel shows the largest grid for that run. The labels report the method's scores on the entire crop.
![Flattened recto CT strips across 4 scrolls](docs/figures/flattened_strips_4scrolls.png)

### Multi-Scroll Quantitative Summary & Component Ablation
![Benchmark summary bar plots](docs/figures/benchmark_summary.png)
![Component ablation chart](docs/figures/ablation_chart.png)

---

## License & Data Attribution

- Code: [MIT License](LICENSE).
- CT volumes, `m7` surface masks, and umbilicus centerlines: [Vesuvius Challenge Open Data](https://scrollprize.org/data).
- Ground-truth recto patches: [`Qualzz20/ATLAS-15k`](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) (MIT License; all evaluated patches strictly have `3DINK_PRIZE_ALLOWED == True`).
- Baseline B algorithm follows the architecture documented in [`adambetka2/HerculeX`](https://github.com/adambetka2/HerculeX); `tifxyz` conventions follow [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa).
