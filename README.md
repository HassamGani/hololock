# HoloLock

HoloLock traces papyrus sheets in Herculaneum CT volumes on CPU. Use aligned CT and m7 masks or supply dense WSM v3 predictions. The solver separates touching wraps with integer winding constraints, fits regular grids, and exports VC3D `tifxyz` meshes and optional relative winding constraints for villa’s `spiral-fitting`.

[Three-command quickstart](examples/quickstart.md) · [Docker and build instructions](CONTRIBUTING.md) · [Benchmark report](BENCHMARKS.md) · [MIT license](LICENSE)

## Four-scroll results

On PHerc0800, Wave C recovered R@4 from 59.69% to **73.94%** at the same 2.5-voxel spacing. Both endpoints remain assigned on 58 of the 59 original label crossings. One pair is split across charts and 57 pairs still share a chart.

| Method | Pieces | Median vx | R@2 | R@4 | sJump | dupW | JF cm² | Iso10 | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · GrowPatch | 42.75 | 6.221 | 15.54% | 37.47% | 54.684% | 72.447% | 0.3008 | 10.94% | 2.555 |
| B · HerculeX-style | 53.50 | 6.164 | 19.81% | 42.37% | 44.591% | 62.468% | 0.3290 | 16.61% | 2.170 |
| 5249bef | 81.75 | 2.076 | 51.74% | 78.99% | 4.123% | 12.350% | 0.8962 | 84.28% | 31.253 |
| b4c006c | 135.25 | 1.776 | 62.68% | 84.54% | 2.130% | 0.060% | 1.0093 | 92.96% | 6.532 |
| 54ddc82 | 54.50 | 1.722 | 65.36% | 80.74% | 0.998% | 0.024% | 0.9567 | 97.75% | 5.559 |
| Wave C | 186.50 | 1.528 | 68.82% | 85.65% | 0.908% | 0.023% | 1.0508 | 98.03% | 7.462 |

The four 384 × 384 × 192 crops contain 110 ATLAS-15k patches grouped into 91 evaluator-defined wraps. Results use CT and m7. All 160 exported meshes passed validation. The mean number of pieces rose from 54.50 to 186.50 as more small regions survived. Jump-free area sums qualifying grids and can count overlapping margins. The mean largest qualifying sheet was 0.0683 cm².

See [per-crop results, eleven ablations and two held-out scans](BENCHMARKS.md), [development scores](benchmarks/results.json) and [held-out scores](benchmarks/holdout.json).

## Installation

Use Python 3.11+ with development headers and a C++20 compiler. The build uses standard C++ threads. CI builds with warnings treated as errors on Ubuntu and macOS.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
hololock --help
```

The default installation supports local crops and mesh validation. Use `python -m pip install '.[s3]'` for S3 tracing alone. For ATLAS downloads, figures and tests, install the extras from the checkout. Set `CXX=clang++` or `CXX=g++` to select the compiler.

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

The CLI defaults to `--mesh-step 2.5`. Use `--mesh-step 3` for the previous spacing or `--min-chart-support 0` to disable the planarity floor (default 8). The CLI writes a timing report and up to 40 of the largest grids. Each directory contains `x.tif`, `y.tif`, `z.tif`, `winding.tif` and `meta.json`. The Python API `hololock.pipeline.run_hololock` returns all grids and the winding graph.

## Reproduce the benchmark

Use the source checkout with the extras installed. Skip the fetch step when the four cached crops, metadata and GT archives are already present in `data/cache`. Choose an empty output directory for each run.

```bash
python src/hololock/fetch_data.py
python benchmarks/run_benchmarks.py --output-dir /tmp/hololock-run
hololock validate-tifxyz /tmp/hololock-run/tifxyz
python benchmarks/audit_exports.py /tmp/hololock-run/tifxyz
python benchmarks/make_figures.py --results-dir /tmp/hololock-run
```

The two held-out crops have a separate fetch and scoring command. Use a fresh directory outside the checkout. The selector reads only the annotation index to choose the crop centers.

```bash
python benchmarks/holdout.py --output-dir /tmp/hololock-heldout --fetch
python benchmarks/holdout.py --output-dir /tmp/hololock-heldout
```

## Trace a public Vesuvius S3 OME-Zarr subvolume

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
3. **Chart continuation.** Seams need two spaced links that agree on winding, tangent geometry, fiber axes and CT ridge support. After precision cuts, sufficiently large connected remnants can form independent grids. A smaller region joins an existing chart only if its uncut tangent links identify a single compatible owner. The solver checks cut pairs and collisions across simultaneous assignments.
4. **Mesh optimization.** Cylindrical or PCA coordinates define a regular grid. Connected CT ridges can extend the grid up to 20 voxels beyond the surfel footprint. Fiber smoothness, a soft inter-sheet barrier and tangential relaxation bring 98.03% of edges within 10% of their target length.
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
