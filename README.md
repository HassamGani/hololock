# HoloLock

HoloLock traces papyrus sheets through Herculaneum CT volumes. It combines CT ridges with binary `m7` surface masks, separates touching wraps using winding constraints, and exports VC3D `tifxyz` meshes. The MIT-licensed package runs on CPU with Python and C++20.

Across four 384 × 384 × 192 crops, HoloLock 0.2 averaged **6.53 seconds per crop** including 40 mesh exports, a **4.78× speedup** over Phase 1 on an M4 Max. The four crops contain 110 ATLAS-15k patches grouped into 91 wraps. All runs used the same parameters.

| Method | Median error (vx) ↓ | R@2 ↑ | R@4 ↑ | Sheet jump ↓ | Same-wrap violations ↓ | Jump-free area ↑ | Time ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · GrowPatch | 6.22 | 15.54% | 37.47% | 54.68% | 72.45% | 0.30 cm² | 2.03 s |
| B · HerculeX-style | 6.16 | 19.81% | 42.37% | 44.59% | 62.47% | 0.33 cm² | 2.27 s |
| HoloLock Phase 1 | 2.08 | 51.74% | 78.99% | 4.12% | 12.35% | 0.90 cm² | 31.25 s |
| **HoloLock 0.2** | **1.78** | **62.68%** | **84.54%** | **2.13%** | **0.06%** | **1.01 cm²** | **6.53 s** |

The baseline reruns benefit from the same native kernels and skip disk export. HoloLock retained zero measured holonomy defects and zero measured slab bleed. Splitting overlapping sheets increased the number of pieces and reduced the mean largest jump-free sheet from 0.076 to 0.068 cm². See [per-scroll results, stage profiles, all seven ablations and export checks](BENCHMARKS.md) and [raw measurements](benchmarks/results.json).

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

The CLI writes a timing report and up to 40 of the largest grids. Each directory contains `x.tif`, `y.tif`, `z.tif`, `winding.tif` and `meta.json`. The Python API `hololock.pipeline.run_hololock` returns all grids and the winding graph.

## Reproduce the benchmark

Use the source checkout with the extras installed. Skip the fetch step when the four cached crops, metadata and GT archives are already present in `data/cache`. Choose an empty output directory for each run.

```bash
python src/hololock/fetch_data.py
python benchmarks/run_benchmarks.py --output-dir /tmp/hololock-run
hololock validate-tifxyz /tmp/hololock-run/tifxyz
python benchmarks/make_figures.py --results-dir /tmp/hololock-run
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
3. **Mesh optimization.** Cylindrical or PCA coordinates define a regular grid. Tangent correction compensates for asymmetric interpolation near gaps. The solver fits peaks in the combined CT and probability profile while balancing fiber-aligned smoothness, edge lengths and a soft inter-sheet barrier. Tangential relaxation brings 92.96% of grid edges within 10% of their target length.
4. **Rendering.** Each slab is clipped by projected clearance and by the normal-ray bisectors of nearby vertices from other grids, including sub-voxel gaps. The renderer combines a center-weighted mean and upper quartile of CT samples.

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
