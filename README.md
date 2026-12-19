# HoloLock

**Holonomy-Locked Topological Winding, Multi-Slab Stitching & Coupled Multi-Sheet Surface Tracing for Herculaneum Scrolls**

Open-source (**MIT License**) C++20 + PyTorch-MPS pipeline targeting the **Vesuvius Challenge — December 2026 Progress Prizes**. Benchmarked across **6 diverse Herculaneum scrolls** (`143` human-verified `ATLAS-15k` physical wraps, `2.38M` ground-truth nodes, strictly `3DINK_PRIZE_ALLOWED == True`) directly against the **real compiled `adambetka2/HerculeX` C11+Metal binary** (`d1d5c6cf`), **multi-slab `768`-slice stitching**, and **live `Reader-V3` (`508/508` exact weights) ancient Greek-letter ink detection**.

---

## Headline Results

Full per-scroll tables, ablations, and methodology: [`BENCHMARKS.md`](BENCHMARKS.md).

### 1. 6-Scroll Head-to-Head vs Real Upstream `adambetka2/HerculeX` (`d1d5c6cf`)

| Method | GT Med (`vx` / `µm`) ↓ | R@2 vx ↑ | R@4 vx ↑ | sJump ↓ | dupW ↓ | hol ↓ | jfArea ↑ | iso10 ↑ | Bleed ↓ | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline A (`m7 + GrowPatch`) | 5.835 / 53.0 | 14.42% | 37.63% | 56.45% | 77.319% | 0.000%* | 0.230 cm² | 11.15% | 0.42% | 2.16 s |
| Upstream `HerculeX` (C11+Metal raw `6-vx`) | 3.069 / 28.0 | 16.63% | 77.49% | 4.42% | 1.114% | 0.000% | 0.964 cm² | 97.75% | 4.42% | **0.75 s** |
| Upstream `HerculeX` (`3-vx` interp control) | 1.995 / 18.2 | 52.32% | 84.49% | 4.42% | 1.114% | 0.000% | 0.964 cm² | **98.16%** | 2.00% | 0.75 s |
| **HoloLock v2 (`b4c006c`, Standalone)** | 1.712 / 15.6 | 65.58% | 87.06% | **3.91%** | **0.048%** | **0.000%** | 1.044 cm² | 93.11% | **0.00%** | 5.92 s |
| **`HerculeX + HoloLock S3/4` (Hybrid)** | **1.699 / 15.5** | **65.81%** | **88.43%** | 4.42% | 1.114% | **0.000%** | **1.084 cm²** | 92.75% | **0.00%** | 5.09 s |

![6-scroll summary benchmark vs real upstream HerculeX](docs/figures_v2/benchmark_6scrolls_b4c006c.png)
![6-scroll cross-section overlays vs real upstream HerculeX](docs/figures_v2/cross_sections_6scrolls_b4c006c.png)

### 2. Multi-Slab Overlapping Seam Stitching (`PHerc1447 w058`, `512×512×768`)
- **3 overlapping slabs** (`[0:320], [224:544], [448:768]`, `96`-slice z-overlap, `z∈[13520,14288]`, strictly prize-allowed)
- **`100.0%` global seam winding consistency** (`222 → 0` bad seam 4-cycles), median seam residual **`1.122 vx` (`9.69 µm`)**
- **`7.845 cm²` total stitched area** (`3.134 cm²` largest continuous sheet, **16 sheets spanning full 768-slice height**)

![Multi-slab 768-slice stitching showcase](docs/figures_v2/multislab_stitch_showcase.png)

### 3. Live `Reader-V3` (`508/508` Strict Weights) Ancient Greek-Letter Ink Proof
On **`PHerc1447 w058`** (unseen scroll during `Reader-V3` training, `258,858` common valid px):
- **HoloLock (Voronoi-clamped 17-layer)**: `r=+0.4007`, **`CNR=1.330`**, **`ROC-AUC=0.7595`**, **`Dice=0.4169`**, **`false_ink_bg=0.01%`**, **`bleed=0.00%`**
- **HoloLock (Fixed 17-layer ablation)**: `r=+0.2851`, `CNR=0.658`, `ROC-AUC=0.7087`, `Dice=0.3908`, `false_ink_bg=0.84%`, `bleed=7.61%`
- **Upstream `HerculeX` (C11, Fixed 17-layer)**: `r=-0.0053`, `CNR=0.119`, `ROC-AUC=0.6995`, `Dice=0.0874`, `false_ink_bg=3.17%`, `bleed=18.03%`

![Reader-V3 ink proof on PHerc1447 w058](docs/figures_v2/ink_proof_pherc1447_w058.png)

### 4. Phase-1 Flattened Recto CT Strips & Component Ablation
![Flattened recto CT strips across 4 scrolls](docs/figures/flattened_strips_4scrolls.png)
![Component ablation chart](docs/figures/ablation_chart.png)

---

## Architecture

1. **Stage 1 — Fiber-Aware Anisotropic Crest & Y-Junction Detection** (`src/hololock/stage1_crest.py`): multi-scale 3D Hessian sheetness + structure tensor fiber coherence + CT-valley modulation breaking binary `m7` plateaus + Y-junction merger risk field.
2. **Stage 2 — Holonomy-Locked Winding & Exact Min-Cut Y-Junction Decoupling** (`src/hololock/cpp/hololock_core.cpp`, `src/hololock/stage2_holonomy.py`): continuous Helmholtz-Hodge decomposition + exact C++20 short-cycle (3- & 4-cycle) holonomy locking + Dinic `s-t` min-cut neck decoupling + patch-contracted exact L1 integer winding solve (**`0.000%` cycle holonomy defects**).
3. **Stage 3 — Coupled Multi-Sheet Elastic `tifxyz` Optimization** (`src/hololock/stage3_mesh.py`): tilt-aware arc-length / PCA projection, harmonic hole bridging, normal-crest snapping, inter-sheet non-intersection barrier, and tangential isometric relaxation.
4. **Stage 4 — Adaptive Inter-Sheet Voronoi-Clamped Slab Rendering** (`src/hololock/stage4_render.py`): clamps normal sampling intervals to each sheet's Voronoi cell (**`0.00%` cross-wrap bleed-through**).
5. **Multi-Slab Stitching (`src/stitch/multi_slab.py`)**: global cycle-consistent integer winding reconciliation across overlapping z-seams.
6. **Downstream Ink & `HerculeX` Evaluation (`src/ink_eval/`)**: exact pure-PyTorch `Reader-V3` (`Local3DStem2DUNet`, `508/508` strict) + real upstream `HerculeX` C11+Metal runner adapter.
7. **Drop-in `ScrollPrize/villa` Integration (`src/villa_compat/`)**: VC3D `tifxyz` rule verification + `spiral-fitting` surface tracks, `relative_winding_pairs.json`, and `neighbour_wrap_check`-style audit export.

---

## Quick Start

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e . pybind11
.venv/bin/python src/hololock/cpp/build_ext.py

# Unit & compatibility tests
PYTHONPATH=src .venv/bin/python tests/test_hololock.py
PYTHONPATH=src .venv/bin/python tests/test_villa_compat.py

# Stream compact S3 subvolumes + ATLAS-15k GT (HTTP byte-range requests)
PYTHONPATH=src .venv/bin/python src/hololock/fetch_data.py

# Phase-1 4-scroll benchmark + ablations
.venv/bin/python benchmarks/run_benchmarks.py
.venv/bin/python benchmarks/make_figures.py

# Phase-2 6-scroll real upstream HerculeX head-to-head + multi-slab + Reader-V3 ink proof
.venv/bin/python scripts/fetch_phase2_data.py
.venv/bin/python scripts/bench_6scrolls_real_herculex.py
.venv/bin/python scripts/bench_6scrolls_b4c006c.py
.venv/bin/python scripts/run_multislab_and_ink_proof.py
```

## License & Attribution

- Code: [MIT License](LICENSE).
- CT volumes, `m7` masks, umbilici, and `PHerc1447 w058`: [Vesuvius Challenge Open Data](https://scrollprize.org/data).
- Ground-truth recto patches: [`Qualzz20/ATLAS-15k`](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) (MIT).
- Ink checkpoint: [`domenicor046/reader-v3`](https://huggingface.co/domenicor046/reader-v3) (MIT).
- Upstream comparison binary: [`adambetka2/HerculeX`](https://github.com/adambetka2/HerculeX) (`d1d5c6cf2c4ebc9788efed03323bdba34d4bea52`).
- `tifxyz` & `spiral-fitting` formats follow [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa).
