# HoloLock

HoloLock traces papyrus sheets in Herculaneum CT volumes on CPU. Use aligned CT and m7 masks or supply dense WSM v3 predictions. The solver separates touching wraps with integer winding constraints, fits regular grids, and exports VC3D `tifxyz` meshes and optional relative winding constraints for villa’s `spiral-fitting`.

[![CI](https://github.com/HassamGani/hololock/actions/workflows/ci.yml/badge.svg)](https://github.com/HassamGani/hololock/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HassamGani/hololock/blob/main/examples/hololock_colab_quickstart.ipynb)

**HoloLock 0.5.1** · [Colab quickstart](examples/hololock_colab_quickstart.ipynb) · [Three-command quickstart](examples/quickstart.md) · [Docker and build instructions](CONTRIBUTING.md) · [Benchmark report](BENCHMARKS.md) · [MIT license](LICENSE)

### Highlights in `0.5.1`
- **Intrinsic Conformal (LSCM) + ARAP + Symmetric Dirichlet (SLIM) UV flattening (`hololock flatten`, `--flatten`)**: Upgrades extrinsic `(arc_theta, arc_z)` grids to flip-free, near-isometric parameterizations with C++20 barycentric UV rasterization (`hololock_core.rasterize_uv_mesh`), vectorized 4-connected pinch splitting, cached `V×V` sparse-LU ARAP, and exact quadratic-root flip-free SLIM line search.
  - `PHerc1447` top stitched sheet (`1.09 cm²`, `w+28`): **`Iso10 49.60% → 99.98%`**, median shear **`50.96° → 0.41°`** (`p90 78.3° → 1.03°`), Symmetric Dirichlet **`12.295 → 4.0010`**, conformal **`3.046 → 1.0119`**, **`0` flips**, **`0.00%` bleed**, normal deviation **`0.087 vx (0.75 µm)`** in **`0.92s`**.
  - `PHerc0841 w00` fiber sheet (`16.4 mm²`): **`Iso10 60.40% → 99.63%`**, median shear **`24.04° → 0.71°`** (`p90 50.6° → 2.19°`), Symmetric Dirichlet **`5.179 → 4.0052`**, conformal **`1.591 → 1.0205`**, **`0` flips**, **`0.00%` bleed** in **`0.24s`**.
- **Native end-to-end `Reader-V3` directly on HoloLock's own UV grids (zero reference-mesh projection)**:
  - `PHerc1447 w058` (`sheet 009`, `1.0 vx`): extrinsic → LSCM+ARAP+SLIM lifts **`r: 0.294 → 0.583` (`2.0×`)**, **`CNR: 1.23 → 2.73` (`2.22×`)**, **`AUC: 0.710 → 0.904`** (`fwd_auc 0.752 → 0.912`), **`Dice: 0.348 → 0.479`**, `fwd_fg_minus_bg 0.052 → 0.249` (`4.83×`), `rev drop 98.8%`, `0.00%` bleed.
  - `PHerc0841 w00` vs independent `2.403 µm` answer key: **`Iso10 98.37% → 99.98%`**, shear **`1.12° → 0.43°`**, **`CNR: 5.96 → 12.45` (`2.09×`)**, false ink background **`4.57% → 0.02%`**, `r=0.836`, `AUC=0.989` (`fwd_auc 0.993`), `rev drop 90.2%`, `0.00%` bleed.
- **Radial-coupled multi-block global winding solve & 3D normal-ray seam audit**: Couples `8,489` intra-block radial `k = ±1` wrap-adjacency edges directly into the global Hodge + holonomy-lock + L1 winding solve alongside normal-offset seam matching (`dn ≤ 2.4 vx`) and radial-order monotonicity guards, eliminating collapsed multi-wrap winding clusters (`PHerc1447 1024×1024×1,536`, `16` blocks, `28` seams):
  - **`0 / 28` duplicate windings at `y=512, z=13520`** (`100%` strictly monotone `+54 → +18`, high-contrast alternating cyclic palette).
  - 3D outward normal-ray audit: duplicate adjacent winding rate dropped **`110×` (`46.73% → 0.43%`, `7,181/15,366 → 65/15,247`)**, monotone outward rate jumped **`50.22% → 99.50%` (`15,171/15,247`)**, **`0 / 126` Z-band radial swaps** (vs `1` in `0.5.0`).
  - **`50.12 cm²`** (`45` full-height sheets, `1.09 cm²` largest), **`18,482,030` consistent edges (`0.000%` holonomy)**, **`dupW=0.006%`**, **`Iso10=98.29%`**, `edge_stretch_med=0.0040`, **`0` flips**, **`0.00%` bleed**, **`80/80` valid `tifxyz`**, **`1,247,576` SHA-256 verified `villa` `spiral-fitting` rays (`2.47×` `0.5.0`)**.
- **Multi-block `hololock unwrap --mode wsm` on real tiled `scrollprize/winding_surface_model_v3`**: Extends zero-holonomy multi-slab + XY-tiled unwrapping to WSM v3 phase-field bundles (`PHerc0841 w00`, `616×388×592`, `6` blocks, `3` Z-slabs × `2` X-tiles): **`48` active wraps**, **`8.10 cm²`** (`7` full-height), **`dup adj = 1/8,232 (0.01%)`**, **`99.98%` monotone outward**, **`0 / 79` Z-band swaps**, **`0.000%` holonomy**, **`0.00%` bleed**, **`Iso10=97.27%`**, median shear **`2.35°`**, **`0` flips**, **`40/40` valid `tifxyz`**, **`250,592` SHA-256 verified `villa` `spiral-fitting` rays** in `184s`.
- **Distortion-gated pipeline & 4-scroll GT check**: `hololock trace` applies intrinsic flattening adaptively (`shear > 4.0°`, `Iso10 < 92%`, or `SymDir > 4.10`), preserving `sJump=0.889%`, `dupW=0.014%`, `bleed=0.00%`, `R@4=85.87%`, `R@2=69.12%`, `0` flips, while lifting mean `Iso10` **`97.90% → 98.38%`** and cutting median shear **`1.43° → 1.24°`**.

### Highlights in `0.5.0`
- **One-command `hololock unwrap` CLI (`62.12 cm²`, `16` blocks, `0.000%` holonomy)**: Scales multi-slab + XY-tiled zero-holonomy unwrapping across `PHerc1447 w058` (`1024×1024×1,536`, `8.85×8.85×13.27 mm`, `16` blocks, `28` seams) to **`62.12 cm²`** total area (`52` full-height sheets, **`9` sheets `≥ 1.0 cm²`**, largest **`1.234 cm²`**), `99.51%` seam consistency (`601 → 0` bad quads), **`17,732,771` consistent edges (`0.000%` holonomy)**, `0.00%` bleed, **`80/80` valid `tifxyz`**, **`504,523` `villa` `spiral-fitting` rays** (`6/6` SHA-256 verified), and **`100.0%` `w058` purity** (`98.1%` depth-reversal contrast drop). Also unwraps `10.78 cm²` on `PHerc0841 w00` (`0.000%` holonomy, `0.00%` bleed, `40/40` `tifxyz`).
- **Direct `ScrollPrize/villa` `spiral-fitting` input head-to-head**: Benchmarks `HoloLock --mode wsm --export-spiral` and `HoloLock (m7)` head-to-head against raw `scrollprize/winding_surface_model_v3` crossings and unlocked `m7` rays across `PHerc0841 w00` and `PHerc0125` (`20` `ATLAS-15k` GT wraps). Raw WSM v3 exhibits **`23.90%` / `24.80%` non-unit step errors**; `HoloLock_WSM` achieves **`0.00%` non-unit step errors**, **`116,446` rays** (`4.0×` raw WSM) with **`100.0%` `w00` purity (`0` false jump pairs)** on `PHerc0841`, and **`27` consecutive wraps** (`2.7×` raw WSM, best Huber `0.0306` & P50 `0.1709 w`) on `PHerc0125`. `HoloLock_m7` hits **`99.89%` pairwise agreement (`30.4×` fewer duplicate pairs than raw WSM v3)**.
- **Side-by-side papyrus-fiber surface + same-region XY cross-section vs real compiled `HerculeX` (`d1d5c6cf`)**: Shows single crest-locked HoloLock sheets with crisp woven papyrus fibers and `0.00%` bleed alongside zoomed XY cross-sections vs fragmented, bleed-jumping `HerculeX` traces on both `PHerc1447 w058` (`16.78 mm²`, `0.00%` bleed vs `3` pieces, `5.87%` bleed) and `PHerc0841 w00` (`18.32 mm²`, `0.00%` bleed vs `6` pieces, `10.00 mm²`, `7.90%` bleed).
- **Real `scrollprize/winding_surface_model_v3` → `hololock trace --mode wsm`**: Tracks **37 consecutive adjacent windings** across a full tiled `PHerc0841 w00` volume with `0.000%` retained cycle holonomy (`1,922,593` edges), `0.00%` bleed, `40/40` valid `tifxyz`, `184,991` `villa` `spiral-fitting` rays, and live `Reader-V3` ink surpassing the official human mesh against the independent `2.403 µm` answer key (`r=0.824` vs `0.816`, `Dice=0.757` vs `0.752`, `AUC=0.995`).
- **CT-bridge + safe defragmentation & 1-command `hololock refine` CLI**: 6-scroll `R@2=71.69%`, `R@4=88.31%`, med err `1.469 vx` (`13.37 µm`), `sJump=2.91%`, `dupW=0.016%`, mean pieces `156.8 → 146.7`, `0.000%` holonomy/bleed; standalone beats `HerculeX` on `PHerc1447 w058` (`r=0.766, CNR=4.67, Dice=0.660, bg_FP=3.55%, 0% bleed`) and beats the human mesh on `PHerc0841 w00` vs `2.403 µm` (`r=0.821, CNR=6.83, AUC=0.998, bg_FP=1.06%`); `HerculeX + hololock refine` hits **`r=0.830, CNR=5.31, AUC=0.992, Dice=0.756, 0.00% bleed`**.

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
| **HoloLock 0.4.0** | **173.25** | **1.513** | **69.35%** | **86.08%** | **0.889%** | **0.014%** | **1.0558** | 97.89% | **5.345** |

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

For multi-slab, XY-tiled zero-holonomy unwrapping on dense WSM v3 phase-field bundles with LSCM+ARAP+SLIM flattening, 3D normal-ray wrap audit, and `villa` `spiral-fitting` export:

```bash
hololock unwrap --mode wsm --wsm-npz path/to/wsm_tiled.npz \
  --meta-json path/to/wsm_tiled_meta.json --slab-z 320 --overlap-z 96 \
  --tile-xy 384 --overlap-xy 96 --flatten lscm_slim --export-spiral \
  --render-fibers --out-dir outputs/wsm_unwrap
```

And to flatten any existing VC3D `tifxyz` directory intrinsically:

```bash
hololock flatten --tifxyz-dir outputs/run_pherc0800/tifxyz \
  --out-dir outputs/run_pherc0800_flat --slim-iters 8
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
| **HoloLock 0.3.0 / 0.3.1 (Standalone, step=2.5)** | 1.482 / 13.5 | 71.20% | 87.93% | 3.09% | 0.018% | **0.000%** | 1.074 cm² | 97.83% | **0.00%** | 5.01 s |
| **HoloLock 0.4.0 (Standalone, CT-bridge + defrag)** | **1.469 / 13.4** | **71.69%** | 88.31% | **2.91%** | **0.016%** | **0.000%** | **1.087 cm²** | 97.74% | **0.00%** | 5.28 s |

*6-scroll results: [`benchmarks/results_6scrolls_v040.json`](benchmarks/results_6scrolls_v040.json) (`fCoh=0.394`, `2` CPU threads + MPS). HoloLock 0.4.0 improves median error (`1.482 → 1.469 vx`), `R@2` (`71.20% → 71.69%`), `R@4` (`87.93% → 88.31%`), `sJump` (`3.09% → 2.91%`), `dupW` (`0.018% → 0.016%`, `69.6×` lower than `HerculeX 3-vx`), `jfArea` (`1.074 → 1.087 cm²`), and mean pieces (`156.8 → 146.7`) while keeping `0.000%` holonomy and `0.00%` bleed.*

![6-scroll summary benchmark: HoloLock 0.4.0 vs v0.3.1 and real upstream HerculeX](docs/figures_v2/benchmark_6scrolls_v040.png)
![6-scroll cross-section overlays vs real upstream HerculeX](docs/figures_v2/cross_sections_6scrolls_b4c006c.png)

### Standalone CPU Tracer vs Drop-In Booster (`hololock refine`)

HoloLock works either end-to-end on CPU or as a modular geometry and rendering upgrade on top of any existing VC3D `tifxyz` directory:

- **Standalone CPU tracer (`hololock trace`)**: zero GPU requirement, exact integer-winding holonomy (`0.000%` cycle defects), minimal duplicate-wrap merges (`0.016%` vs `1.114%`, `69.6×` lower than `HerculeX`), high 2-vx recall (`71.69%` vs `52.32%`), zero cross-wrap bleed (`0.00%`), and crisp recto ink separation (`r=0.821, CNR=6.83, AUC=0.998, bg_FP=1.06%` vs the `2.403 µm` answer key on `PHerc0841 w00`).
- **Drop-in Voronoi + Recto-Snap booster (`hololock refine`)**: upgrades existing `HerculeX`, `villa`, or WSM VC3D `tifxyz` meshes in one command, eliminating inter-sheet ink bleed (`25.77% → 0.00%` on `PHerc1447 w058`) and boosting `HerculeX` ink accuracy to **`r=0.830, CNR=5.31, AUC=0.992, Dice=0.756`**.

```bash
hololock refine \
  --tifxyz-dir path/to/existing_tifxyz \
  --ct-npz data/cache/PHerc1447_w058.npz \
  --out-dir outputs/refined_pherc1447
```

### One-Command `hololock unwrap` (`62.12 cm²`, `16` Blocks, `0.000%` Holonomy)

Promote multi-slab + XY-tiled zero-holonomy stitching to a single CLI command exporting VC3D `tifxyz`, `ScrollPrize/villa` `spiral-fitting` rays, and Voronoi-clamped recto fiber renders (`src/hololock/unwrap.py`, [`benchmarks/unwrap_v050.json`](benchmarks/unwrap_v050.json)):

```bash
hololock unwrap \
  --input-npz PHerc1447_w058_1024x1536.npz \
  --slab-z 448 --overlap-z 84 --tile-xy 576 --overlap-xy 128 \
  --mesh-step 3.0 --max-grids 1600 --max-export 80 \
  --export-spiral --render-fibers
```

- **`PHerc1447 w058` (`1024×1024×1,536`, `8.85×8.85×13.27 mm`, `16` blocks, `28` seams, `8.64 µm`, `prize_allowed=true`)**: **`62.12 cm²`** total unwrapped across `1,600` stitched sheets (**`52` full-height**, `30 ≥ 0.5 cm²`, **`9 ≥ 1.0 cm²`**, largest **`1.234 cm²`**), `55` unique / `59` span windings, **`99.51%` seam consistency** (`4,491` links, `601 → 0` bad quads, med residual `1.325 vx` / `11.45 µm`), **`17,732,771` consistent retained edges (`0.000%` holonomy)**, `dupW=0.025%`, **`bleed=0.00%`**, **`80/80` valid `tifxyz`**, **`504,523` `villa` `spiral-fitting` rays (`6/6` SHA-256 verified)**, and live `Reader-V3` **`100.0%` `w058` purity** (`27,391` matched vertices, `r=0.6392`, `CNR=3.804`, `AUC=0.9301`, `bg_FP=3.22%`, **`98.1%` depth-reversal contrast drop**).
- **`PHerc0841 w00` (`694×475×638`, `9.366 µm`, `3` Z-slabs)**: **`10.781 cm²`** across `688` sheets (`9` full-height), `99.69%` seam consistency (`72 → 0` bad quads, med `1.023 vx` / `9.58 µm`), `2,657,809` retained edges (`0.000%` holonomy), `0.00%` bleed, `40/40` valid `tifxyz`, `33,806` spiral rays (`6/6` SHA-256 verified).

![HoloLock v0.5.0 unwrap 62.1 cm² showcase](docs/figures_v2/unwrap_v050_showcase.png)

### Direct `ScrollPrize/villa` `spiral-fitting` Input Head-to-Head

Evaluated on the exact `winding_inference_crossings` v1 schema (`6/6` SHA-256 verified, `scripts/run_spiral_head_to_head.py`, [`benchmarks/spiral_fitting_v050.json`](benchmarks/spiral_fitting_v050.json)):

| Scroll & Method | Verified Rays | Non-Unit Step Errors ↓ | Max Consec Wraps ↑ | GT / `w00` Quality | Spiral Huber / P50 / P95 ↓ |
|---|---:|---:|---:|---|---|
| `PHerc0841 w00` · Raw WSM v3 (`round(phi_192)`) | `28,812` | `23.90%` | `11` (med `4`) | `67.26%` `w00` purity (`58` false jumps) | `—` / `0.2549` / `1.0314 w` |
| `PHerc0841 w00` · Unlocked `m7` rays | `4,026` | `0.00%` | `4` | `flip=1.52%` | `—` / `0.3526` / `—` |
| `PHerc0841 w00` · `HoloLock (m7)` | `19,052` | `0.00%` | `8` | `13,489 → 0` bad cycles, `flip=0.75%` | `—` / `0.3672` / `1.0127 w` |
| **`PHerc0841 w00` · `HoloLock (WSM v3)`** | **`116,446`** | **`0.00%`** | **`15`** | **`100.0%` `w00` purity (`0` false jumps)**, `16,982 → 0` bad | `—` / `0.3816` / `—` |
| `PHerc0125` · Raw WSM v3 (`round(phi_192)`) | `28,337` | `24.80%` | `10` (med `4`) | `96.66%` agree (`3.34%` dup) | `0.0319` / `0.1835` / `0.6329 w` |
| `PHerc0125` · Unlocked `m7` rays | `8,018` | `0.00%` | `4` | `99.30%` agree (`0.70%` dup) | `0.0485` / `0.2862` / `0.7190 w` |
| **`PHerc0125` · `HoloLock (m7)`** | `33,167` | **`0.00%`** | `14` | **`99.89%` agree (`0.11%` dup, `30.4×` lower)** | `—` / `—` / **`0.5654 w`** |
| **`PHerc0125` · `HoloLock (WSM v3)`** | **`58,196`** | **`0.00%`** | **`27`** | `4,464 → 0` bad quads (`2.7×` Raw WSM span) | **`0.0306`** / **`0.1709 w`** / `—` |

![ScrollPrize/villa spiral-fitting input head-to-head](docs/figures_v2/spiral_fitting_head_to_head.png)

### Papyrus-Fiber Surfaces & Same-Region XY Cross-Sections vs Real Compiled `HerculeX`

Side-by-side comparison against the real compiled `adambetka2/HerculeX` binary (`d1d5c6cf`, `scripts/make_judge_fiber_comparison.py`, [`benchmarks/fiber_vs_herculex_v050.json`](benchmarks/fiber_vs_herculex_v050.json)):

- **`PHerc1447 w058` (`8.64 µm`, `z=14032`)**: HoloLock single continuous crest-locked sheet **`16.78 mm²`, `0.00%` bleed** vs **`3` overlapping `HerculeX` pieces** (`16.11 mm²`, **`5.87%` bleed** jumping onto adjacent wrap).
- **`PHerc0841 w00` (`9.366 µm`, `z=15144`)**: HoloLock single continuous crest-locked sheet **`18.32 mm²` (`1.83×` larger), `0.00%` bleed** vs **`6` overlapping `HerculeX` pieces** (`10.00 mm²`, **`7.90%` bleed** scattering across 3 adjacent wraps).

![Papyrus-fiber surfaces and same-region XY cross-sections vs real HerculeX](docs/figures_v2/fiber_and_xsec_vs_herculex.png)

### Real `scrollprize/winding_surface_model_v3` → `hololock trace --mode wsm`

Running the real ungated [`scrollprize/winding_surface_model_v3`](https://huggingface.co/scrollprize/winding_surface_model_v3) checkpoint (`step 29000`, pure-PyTorch Atlas v14 loader in `scripts/wsm_v3_model.py`, `324/324` exact weights) on `PHerc0841 w00` (`9.366 µm`, `3DINK_PRIZE_ALLOWED == True`) and piping its dense predictions directly through `hololock trace --mode wsm`:

- **Single `192³` CLI (`hololock trace --mode wsm --export-spiral`)**: `1.136 s`, **`23` consecutive adjacent windings**, `798 → 0` quad defects (`0.000%`), `iso10=93.45%`, `40/40` valid `tifxyz`, **`16,184` spiral rays** (`6/6` SHA-256 verified).
- **Tiled full Greek ROI (`48` tiles, `616×388×592`)**: **`37` consecutive adjacent windings**, **`0.000%` retained cycle holonomy** (`1,922,593` consistent edges), `dupW=0.008%`, `bleed=0.00%`, `40/40` valid `tifxyz`, **`184,991` `villa` `spiral-fitting` rays** (`6/6` SHA-256 verified).
- **Live `Reader-V3` vs independent `2.403 µm` answer key**: beats the official human mesh on correlation (`r=0.8236` vs `0.8159`) and Dice (`0.7567` vs `0.7523`), with `AUC=0.9954`, `signed=+0.34 vx`, `bleed=0.00%`, and **`84.2%` depth-reversal contrast drop** (`AUC 0.9956 → 0.6616`). Reproducibility: `scripts/run_wsm_v3_real_scroll.py` and [`benchmarks/wsm_v3_real_scroll.json`](benchmarks/wsm_v3_real_scroll.json).

![Real WSM v3 to HoloLock to Reader-V3 on PHerc0841 w00](docs/figures_v2/wsm_v3_real_scroll_hero.png)

### Large Continuous 5-Slab Unwrap (`15.38 cm²`, `1,536` Slices)

Multi-slab HoloLock `0.4.0` stitch across `PHerc1447 w058` (`512×512×1,536`, `8.64 µm`, `13.27 × 4.42 × 4.42 mm`, 5 overlapping `384`-slice slabs, `96`-slice overlap, `3DINK_PRIZE_ALLOWED == True`):

- **`15.379 cm²` total unwrapped surface area** across `600` stitched sheets (`17` full-height, `4` sheets `≥ 0.5 cm²`, largest **`0.591 cm²`**), **`35` unique / `36` span windings**.
- **`100.0%` global seam winding consistency** (`479` seam links, `173,046` matched pairs), **`263 → 0` bad seam 4-cycles**, median seam residual **`0.009 vx` (`0.08 µm`)**, P90 `1.351 vx`.
- **`4,570,795 / 4,570,795` retained edges consistent (`0.000%` holonomy)**, `dupW=0.025%`, `bleed=0.00%`, **`40/40` valid `tifxyz`**, **`148,673` `villa` `spiral-fitting` rays** (`6/6` SHA-256 verified) in **`141.66 s` (`0.1086 cm²/s` CPU)**.
- **Live `Reader-V3` ink proof (`258,846` px)**: `r=0.7284`, `CNR=3.913`, `AUC=0.9658`, `Dice@top15=0.6160`, `false_ink_bg=4.93%`, `bleed=0.00%`, and **`100.6%` depth-reversal contrast drop** (`0.3549 → -0.0020`, `AUC 0.9735 → 0.5810`). Reproducibility: `scripts/run_large_unwrap.py` and [`benchmarks/large_unwrap_v040.json`](benchmarks/large_unwrap_v040.json).

![Large continuous 5-slab 15.4 cm² unwrap showcase](docs/figures_v2/large_unwrap_showcase.png)

### Multi-Slab Overlapping Seam Stitching (`PHerc1447 w058` & `PHerc0841 w00`)
- **`PHerc1447 w058`** (`512×512×768`, 3 slabs × `320z`, `96z` overlap, `8.64 µm`, [`benchmarks/multislab_report_v2.json`](benchmarks/multislab_report_v2.json)): **`100.0%` global seam winding consistency** (`223` seam links, `Bad 4-Cycles: 104 → 0`), median residual **`1.14 vx` (`9.85 µm`)**, **`6.984 cm²`** (`35` stitched sheets, `25` full-height, largest **`0.908 cm²`**) in **`65.43 s`**.
- **`PHerc0841 w00`** (`638×475×694`, 3 slabs × `320z`, `96z` overlap, `9.37 µm`): **`99.9%` seam consistency**, **`1.02 vx` (`9.6 µm`)** median residual, **`8.54 cm²`** (**`3.20 cm²` largest sheet**, `3.1×` larger than `54ddc82`'s `1.04 cm²`) in **`108.8 s`**.

![Multi-slab 768-slice stitching showcase](docs/figures_v2/multislab_stitch_showcase.png)

### Two-Scroll Live `Reader-V3` Ink Knockout & Forward-vs-Reversed Control
Using intrinsic 3D Taubin normal fairing, dominant-sheet MLS tangent-plane projection, macroscopic CT Recto-Snap (`smooth_sigma=12.0`), and Voronoi clamping (`src/hololock/refine.py`, strictly `3DINK_PRIZE_ALLOWED == True`, [`benchmarks/ink_knockout_wave_c.json`](benchmarks/ink_knockout_wave_c.json), [`benchmarks/depth_reversal_control.json`](benchmarks/depth_reversal_control.json)):
- **`PHerc0841 w00` vs `2.403 µm` Answer Key**: standalone **`HoloLock 0.4.0`** hits **`r=0.8210`**, **`CNR=6.831`**, **`AUC=0.9979`**, **`Dice=0.7216`**, **`false_ink_bg=1.06%`**, **`bleed=0.00%`** — surpassing the official human mesh (`r=0.8163, CNR=5.840, AUC=0.9962, bg_FP=4.06%`) and upstream `HerculeX` (`r=0.7209, CNR=3.405, AUC=0.9887, Dice=0.7059, bg_FP=13.66%, bleed=28.91%`). Against official `ref_sv`: `r=0.8012, CNR=5.172, AUC=0.9910, Dice=0.6409, bg_FP=3.72%, bleed=0.00%`.
- **`PHerc1447 w058` vs Official Ref**: standalone **`HoloLock 0.4.0`** surpasses upstream `HerculeX` (`r=0.7661 vs 0.7491`, `CNR=4.669 vs 4.063`, `Dice=0.6596 vs 0.6229`, `bg_FP=3.55% vs 5.20%`, `bleed=0.00% vs 25.77%`, signed offset `+1.739 → +0.555 vx`, `d_med=1.684 vx`). Drop-in **`HerculeX + hololock refine`** reaches **`r=0.8296, CNR=5.307, AUC=0.9918, Dice=0.7555, bg_FP=4.04%, bleed=0.00%`**.
- **Forward-vs-Reversed CT-Layer-Order Control (`HoloLock 0.4.0`)**: reversing depth order collapses `FG-BG` contrast by **`100.1%`** on `PHerc1447 w058` Recto-Snap (`0.3775 → -0.0003`, `AUC 0.9768 → 0.5371`, `r 0.7541 → 0.0213`) and **`86.6%`** on `PHerc0841 w00` Recto-Snap vs the `2.4 µm` key.

![Reader-V3 ink knockout on PHerc1447 w058](docs/figures_v2/ink_knockout_pherc1447_w058.png)
![Reader-V3 ink knockout on PHerc0841 w00](docs/figures_v2/ink_knockout_pherc0841_w00.png)
![Forward vs Reversed CT-layer-order control](docs/figures_v2/depth_reversal_control.png)

*Repository modules:* `src/hololock/wsm.py` provides the packaged WSM v3 Atlas v14 adapter integrated into `hololock trace --mode wsm`; `src/hololock/refine.py` provides the standalone `hololock refine` CLI and Python API; `src/wsm_adapter/` holds the standalone `scrollprize/winding_surface_model_v3` adapter demo.

---

## License & Data Attribution

- Code: [MIT License](LICENSE).
- CT volumes, `m7` surface masks, and umbilicus centerlines: [Vesuvius Challenge Open Data](https://scrollprize.org/data).
- Ground-truth recto patches: [`Qualzz20/ATLAS-15k`](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) (MIT License; all evaluated patches strictly have `3DINK_PRIZE_ALLOWED == True`).
- Baseline B algorithm follows the architecture documented in [`adambetka2/HerculeX`](https://github.com/adambetka2/HerculeX); `tifxyz` conventions follow [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa).
