# HoloLock

HoloLock traces papyrus sheets in Herculaneum CT volumes on CPU. Use aligned CT and m7 masks or supply dense WSM v3 predictions. The solver separates touching wraps with integer winding constraints, fits regular grids, and exports VC3D `tifxyz` meshes and optional relative winding constraints for villa’s `spiral-fitting`.

[![CI](https://github.com/HassamGani/hololock/actions/workflows/ci.yml/badge.svg)](https://github.com/HassamGani/hololock/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HassamGani/hololock/blob/main/examples/hololock_colab_quickstart.ipynb)

**HoloLock 0.3.1** · [Colab quickstart](examples/hololock_colab_quickstart.ipynb) · [Three-command quickstart](examples/quickstart.md) · [Docker and build instructions](CONTRIBUTING.md) · [Benchmark report](BENCHMARKS.md) · [MIT license](LICENSE)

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

## Real Upstream `HerculeX` Head-to-Head, Multi-Slab Stitching & Greek-Letter Ink Proof

Benchmarked on **6 diverse Herculaneum scrolls** (`143` human-verified `ATLAS-15k` physical wraps, `2.38M` GT nodes, strictly `3DINK_PRIZE_ALLOWED == True`) against the **real compiled `adambetka2/HerculeX` C11+Metal binary** (`d1d5c6cf`), **multi-slab `768`-slice stitching**, and **live `Reader-V3` (`508/508` exact weights)** on two unseen prize-allowed scrolls:

### 6-Scroll Head-to-Head (real compiled `adambetka2/HerculeX` `d1d5c6cf`)
| Method | GT Med (`vx` / `µm`) ↓ | R@2 vx ↑ | R@4 vx ↑ | sJump ↓ | dupW ↓ | hol ↓ | jfArea ↑ | iso10 ↑ | Bleed ↓ | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline A (`m7 + GrowPatch`) | 5.835 / 53.0 | 14.42% | 37.63% | 56.45% | 77.319% | 0.000%* | 0.230 cm² | 11.15% | 0.42% | 2.16 s |
| Upstream `HerculeX` (raw `6-vx`) | 3.069 / 28.0 | 16.63% | 77.49% | 4.42% | 1.114% | 0.000% | 0.964 cm² | 97.75% | 4.42% | **0.75 s** |
| Upstream `HerculeX` (`3-vx` interp control) | 1.995 / 18.2 | 52.32% | 84.49% | 4.42% | 1.114% | 0.000% | 0.964 cm² | **98.16%** | 2.00% | 0.75 s |
| HoloLock v2 (`b4c006c`, step=3.0) | 1.712 / 15.6 | 65.58% | 87.06% | 3.91% | 0.048% | **0.000%** | 1.044 cm² | 93.11% | **0.00%** | 5.92 s |
| `HerculeX + HoloLock S3/4` (Hybrid) | 1.699 / 15.5 | 65.81% | **88.43%** | 4.42% | 1.114% | **0.000%** | **1.084 cm²** | 92.75% | **0.00%** | 5.09 s |
| **HoloLock 0.3.0 / 0.3.1 (Standalone, step=2.5)** | **1.482 / 13.5** | **71.20%** | 87.93% | **3.09%** | **0.018%** | **0.000%** | 1.074 cm² | 97.83% | **0.00%** | 5.01 s |

*Fresh 6-scroll results: [`benchmarks/results_6scrolls_v030.json`](benchmarks/results_6scrolls_v030.json) (`fCoh=0.395`, `2` CPU threads + MPS). HoloLock 0.3.0 improves **11/12** metrics vs `b4c006c` (`+5.62 pp R@2`, `−0.230 vx` median error, `62.6×` lower `dupW` than `HerculeX 3-vx`). Tradeoff: mean pieces rise `122.0 → 156.8` (`+34.8`) as stricter cuts preserve uncut sheets on compressed regions such as `PHerc0800`.*

![6-scroll summary benchmark: HoloLock 0.3.0 vs b4c006c and real upstream HerculeX](docs/figures_v2/benchmark_6scrolls_v030.png)
![6-scroll cross-section overlays vs real upstream HerculeX](docs/figures_v2/cross_sections_6scrolls_b4c006c.png)

### Standalone CPU Tracer vs Drop-In Booster

HoloLock is designed to work either end-to-end on CPU or as a modular geometry/rendering upgrade on top of existing meshes:

- **Standalone CPU tracer (`hololock trace`)**: shines when you want zero GPU requirement, exact integer-winding holonomy (`0.000%` cycle defects across 1,005,920 retained edges), minimal duplicate-wrap merges (`0.018%` vs `1.114%`, `62.6×` lower than `HerculeX`), high 2-vx recall (`71.20%` vs `52.32%`), zero cross-wrap bleed (`0.00%`), and crisp recto ink separation (`+33.7%` CNR and `4.7×` lower false-ink background than `HerculeX` on `PHerc0841 w00` vs the `2.403 µm` answer key). *Honest tradeoffs*: `5–7 s/crop` on CPU vs `0.75 s` Metal for `HerculeX`, and higher piece counts on heavily cracked crops (`PHerc0800`).
- **Drop-in Voronoi + Recto-Snap booster (`src/ink_eval/recto_snap.py` + Stage 3/4)**: shines when you already have `HerculeX` or VC3D `tifxyz` meshes and want to keep their sub-second speed and larger sheet continuity while eliminating inter-sheet ink bleed (`25.77% → 0.00%` on `PHerc1447 w058`) and lifting ink `Dice` (`0.623 → 0.715` in the `HerculeX + HoloLock Recto-Snap + Voronoi` hybrid).

### Multi-Slab Overlapping Seam Stitching (`PHerc1447 w058` & `PHerc0841 w00`)
- **`PHerc1447 w058`** (`512×512×768`, 3 slabs × `320z`, `96z` overlap, `8.64 µm`): **`100.0%` global seam winding consistency** (`159` seam links, `Bad 4-Cycles: 83 → 0`), median residual **`1.14 vx` (`9.8 µm`)**, `6.91 cm²` (**26 full-height sheets**) in **`66.1 s`** (`11.5×` faster than initial `759.3 s`).
- **`PHerc0841 w00`** (`638×475×694`, 3 slabs × `320z`, `96z` overlap, `9.37 µm`): **`99.9%` seam consistency**, **`1.02 vx` (`9.6 µm`)** median residual, **`8.54 cm²`** (**`3.20 cm²` largest sheet**, `3.1×` larger than `54ddc82`'s `1.04 cm²`) in **`108.8 s`**.

![Multi-slab 768-slice stitching showcase](docs/figures_v2/multislab_stitch_showcase.png)

### Two-Scroll Live `Reader-V3` Greek-Letter Ink Knockout & Forward-vs-Reversed Control
Using same-sheet MLS tangent-plane projection (`src/ink_eval/recto_snap.py`), native `1.0-vx` 17-layer spacing, and Voronoi clamping (zero training overlap, strictly `3DINK_PRIZE_ALLOWED == True`):
- **`PHerc0841 w00` vs `2.403 µm` Answer Key**: **`HoloLock` (CT Recto-Snap + Voronoi)** reaches **`r=0.739`**, **`CNR=4.51` (`+33.7%` vs `HerculeX`'s `3.38`)**, **`AUC=0.981`**, **`false_ink_bg=2.92%`** (vs `HerculeX`'s `13.77%`, human ref `4.06%`), **`bleed=0.00%`** (vs `28.91%`).
- **`PHerc1447 w058` vs Official Ref**: **`HoloLock` CT Recto-Snap** cuts signed offset **`+1.73 → +0.41 vx`** (`d_med=1.88 vx`), `Dice 0.585 → 0.643`, **`bleed=0.00%`**. Drop-in **Hybrid `HerculeX + HoloLock Recto-Snap + Voronoi`** hits **`r=0.749, AUC=0.969, CNR=3.38, Dice=0.715`** (`+0.092` vs `HerculeX` fixed `0.623`, **`0.00%` bleed vs `25.77%`**).
- **Forward-vs-Reversed CT-Layer-Order Control (`HoloLock 0.3.0`)**: reversing depth order collapses `FG-BG` contrast by **`102.2%`** (`PHerc1447 w058` NoSnap: `0.286 → -0.006, AUC 0.941 → 0.505, r 0.636 → 0.002`; Recto-Snap: `70.2%`) and **`79.9%` / `79.6%`** (`PHerc0841 w00` vs `2.4 µm` key).

![Reader-V3 ink knockout on PHerc1447 w058](docs/figures_v2/ink_knockout_pherc1447_w058.png)
![Reader-V3 ink knockout on PHerc0841 w00](docs/figures_v2/ink_knockout_pherc0841_w00.png)
![Forward vs Reversed CT-layer-order control](docs/figures_v2/depth_reversal_control.png)

*Note on repository modules:* `src/hololock/wsm.py` provides the packaged Wave C WSM v3 adapter integrated into the `hololock` CLI; `src/wsm_adapter/` holds the standalone `scrollprize/winding_surface_model_v3` adapter demo (`--mode wsm`).

---

## License & Data Attribution

- Code: [MIT License](LICENSE).
- CT volumes, `m7` surface masks, and umbilicus centerlines: [Vesuvius Challenge Open Data](https://scrollprize.org/data).
- Ground-truth recto patches: [`Qualzz20/ATLAS-15k`](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) (MIT License; all evaluated patches strictly have `3DINK_PRIZE_ALLOWED == True`).
- Baseline B algorithm follows the architecture documented in [`adambetka2/HerculeX`](https://github.com/adambetka2/HerculeX); `tifxyz` conventions follow [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa).
