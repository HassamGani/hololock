# HoloLock

**Holonomy-Locked Topological Winding & Coupled Multi-Sheet Surface Tracing for Herculaneum Scrolls**

Open-source (**MIT License**) C++20 + PyTorch-MPS pipeline targeting the **Vesuvius Challenge — December 2026 Progress Prizes**. HoloLock attacks Y-junction sheet mergers, binary `m7` plateau dropouts, flattening stretch, and inter-wrap slab bleed-through — reducing cross-winding sheet jumps by **10.8×** (`44.59% → 4.12%`) and increasing surface Recall@2vx by **2.6×** (`19.81% → 51.74%`) versus a faithful patch-contracted reweighted-min-cut baseline (`HerculeX`-style) across **4 diverse Herculaneum scrolls** (`91` human-verified `ATLAS-15k` physical wraps, `1.21M` ground-truth nodes).

---

## Side-by-Side Visual Comparisons

### Cross-Section Sheet Tracing (4 Scrolls, XY Slice `z=96`)
![Cross-section sheet tracing comparison across 4 scrolls](docs/figures/cross_sections_4scrolls.png)

### Flattened Recto CT Strips (Largest Sheet per Method)
Note how compressed wraps (`PHerc0125`, `PHerc0800`) collapse into noisy static under both baselines, whereas HoloLock recovers crisp woven horizontal and vertical papyrus fibers with **0.00% inter-sheet slab bleed-through**.
![Flattened recto CT strips across 4 scrolls](docs/figures/flattened_strips_4scrolls.png)

### Multi-Scroll Quantitative Summary & Component Ablation
![Benchmark summary bar plots](docs/figures/benchmark_summary.png)
![Component ablation chart](docs/figures/ablation_chart.png)

---

## Summary Benchmark (Mean Across `PHerc0125`, `PHerc0800`, `PHerc1203`, `PHerc0358`)

Full per-scroll tables and ablation breakdown: [`BENCHMARKS.md`](BENCHMARKS.md).

| Method | GT Med Err (`vx` / `µm`) ↓ | R@2 vx ↑ | Sheet-Jump ↓ | Same-Wrap Viol ↓ | Holonomy Defects ↓ | Jump-Free Area ↑ | Iso ≤10% ↑ | Fiber Coh ↑ | Slab Bleed ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline A (`m7 + GrowPatch`) | 6.22 / 56.5 | 15.54% | 54.68% | 72.45% | 0.000%* | 0.30 cm² | 10.9% | 0.294 | 0.60% |
| Baseline B (`HerculeX`-style) | 6.16 / 56.3 | 19.81% | 44.59% | 62.47% | 0.074% | 0.33 cm² | 16.6% | 0.315 | 1.17% |
| **HoloLock (Ours)** | **2.08 / 18.9** | **51.74%** | **4.12%** | **12.35%** | **0.000%** | **0.90 cm²** | **84.3%** | **0.365** | **0.00%** |

*\*Baseline A contains no normal-ray (`k=+1`) edges.*

---

## Method Overview

HoloLock processes standard Vesuvius OME-Zarr CT volumes (plus published `m7` masks and umbilicus centerlines) in four modular stages and exports VC3D-native `tifxyz` quadmeshes (`x.tif`, `y.tif`, `z.tif`, `winding.tif`, `meta.json`):

1. **Stage 1 — Fiber-Aware Anisotropic Crest & Y-Junction Detection** (`src/hololock/stage1_crest.py`, PyTorch-MPS):
   Computes multi-scale 3D Hessian plate-sheetness (analytical Cardano eigenvalues on GPU) and 3D structure tensors directly from CT, fuses them with Gaussian-smoothed binary `m7` using soft CT-valley modulation (breaking fused `m7` plateaus and rescuing dim wraps), estimates local papyrus fiber orientation & coherence, and produces a calibrated Y-junction merger risk field.
2. **Stage 2 — Holonomy-Locked Topological Winding & Exact Min-Cut Y-Junction Decoupling** (`src/hololock/cpp/hololock_core.cpp`, `src/hololock/stage2_holonomy.py`, C++20):
   - Builds a fiber- and junction-weighted surfel graph carrying the discrete winding 1-form $\omega_e \in \{0, \pm 1\}$ with a 5-point minimum-valley barrier.
   - Solves continuous **Helmholtz-Hodge decomposition** $\min_\phi \sum_e w_e (\phi_v - \phi_u - \omega_e)^2$ so the curl residual concentrates on minimal Y-junction cut edges.
   - Enumerates every 3-cycle and ray-plaquette 4-cycle in C++20 and iteratively cuts minimal defect edges until **zero short-cycle holonomy violations remain**.
   - Runs an exact C++20 Dinic **`s-t` minimum-cut neck decoupler** on any remaining self-overlapping patch (capacities damped by Hodge curl residual $\exp(-3.5 r_e)$), cleanly slicing Y-junction necks.
   - Contracts curl-free single-sheet patches and solves exact global integer windings via C++20 Dinic submodular unit-step L1 min-cut — enforcing $w_v - w_u = \omega_e$ across all surviving edges (**provably zero holonomy defects on cycles of any length**).
3. **Stage 3 — Coupled Multi-Sheet Elastic `tifxyz` Optimization** (`src/hololock/stage3_mesh.py`, PyTorch-MPS):
   Parameterizes solved sheets via smooth tilt-aware cylindrical arc-length / isometric PCA tangent projection, bridges small interior holes harmonically, jointly optimizes all adjacent winding sheets with normal-crest attraction + fiber-aligned smoothness + **non-intersection barrier** ($d \ge d_{\min}$), and applies tangential isometric relaxation (`84.3%` of quad edges within 10% of target step).
4. **Stage 4 — Adaptive Inter-Sheet Voronoi-Clamped Slab Rendering** (`src/hololock/stage4_render.py`):
   Clamps normal-offset sampling intervals at every `(u, v)` to $[-\min(\Delta, \alpha d_{\text{in}}), +\min(\Delta, \alpha d_{\text{out}})]$ inside each sheet's strict Voronoi cell — achieving **0.00% cross-wrap bleed-through** across all 4 scrolls.

---

## Installation & Quick Start

Requires Python 3.11+ and a C++20 compiler (`clang++` or `g++`). Tested on Apple Silicon (M4 Max, PyTorch MPS, `<= 4` CPU threads).

```bash
# 1. Create environment and install dependencies
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e . pybind11

# 2. Build the native C++20 extension (hololock_core)
.venv/bin/python src/hololock/cpp/build_ext.py

# 3. Run unit & integration tests
PYTHONPATH=src .venv/bin/python tests/test_hololock.py

# 4. Stream compact S3 subvolumes + ATLAS-15k GT (HTTP range requests, ~123 MB total)
PYTHONPATH=src .venv/bin/python src/hololock/fetch_data.py

# 5. Run full 4-scroll benchmark + 5 component ablations + generate figures
.venv/bin/python benchmarks/run_benchmarks.py
.venv/bin/python benchmarks/make_figures.py
```

### Trace Any Public Vesuvius S3 OME-Zarr Subvolume

```bash
PYTHONPATH=src .venv/bin/python -m hololock.cli trace \
  --ct-zarr PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr/0 \
  --m7-zarr PHerc0125/representations/predictions/surfaces/20250821151825-surface-20260413222639-surface-m7-L0-th0.2.zarr/0 \
  --umbilicus PHerc0125/representations/umbilicus/20250821151825-umbilicus-20260808111524.json \
  --centre-xyz 4306 3756 7001 --size-xyz 384 384 192 \
  --scroll PHerc0125 --out-dir outputs/run_pherc0125

# Audit exported VC3D tifxyz directories
PYTHONPATH=src .venv/bin/python -m hololock.cli validate-tifxyz outputs/run_pherc0125/tifxyz
```

---

## Repository Layout

- `src/hololock/cpp/hololock_core.cpp` — C++20 cycle holonomy locker, exact Dinic L1 winding solver, reweighted min-cut, and Y-junction `s-t` min-cut decoupler
- `src/hololock/stage1_crest.py` — PyTorch-MPS 3D Hessian sheetness, structure tensor, fiber field, and Y-junction risk detector
- `src/hololock/stage2_holonomy.py` — Helmholtz-Hodge decomposition, cycle locking, min-cut neck decoupling, patch contraction, exact winding solve
- `src/hololock/stage3_mesh.py` — Coupled multi-sheet optimization, isometric relaxation, VC3D `tifxyz` export
- `src/hololock/stage4_render.py` — Adaptive inter-sheet Voronoi-clamped slab rendering
- `src/hololock/tifxyz_io.py` — VC3D-compatible `tifxyz` reader, writer, and integrity validator
- `src/hololock/fetch_data.py` — On-demand S3 OME-Zarr + HTTP range `ATLAS-15k` streamer
- `src/hololock/cli.py` — Standalone `hololock` CLI (`trace`, `validate-tifxyz`)
- `baselines/baseline_a_growpatch.py` — Baseline A (`m7` + GrowPatch connected components)
- `baselines/baseline_b_herculex.py` — Baseline B (`HerculeX`-style patch-contracted 8-draw reweighted min-cut)
- `src/eval/metrics.py` — Multi-scroll evaluator against `ATLAS-15k` GT and topological invariants
- `benchmarks/run_benchmarks.py`, `benchmarks/make_figures.py` — Benchmark runner and publication figure generator
- `tests/test_hololock.py` — Unit and integration test suite

## License & Data Attribution

- Code: [MIT License](LICENSE).
- CT volumes, `m7` surface masks, and umbilicus centerlines: [Vesuvius Challenge Open Data](https://scrollprize.org/data).
- Ground-truth recto patches: [`Qualzz20/ATLAS-15k`](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) (MIT License; all evaluated patches strictly have `3DINK_PRIZE_ALLOWED == True`).
- Baseline B algorithm follows the architecture documented in [`adambetka2/HerculeX`](https://github.com/adambetka2/HerculeX); `tifxyz` conventions follow [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa).
