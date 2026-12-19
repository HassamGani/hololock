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

### 2. Multi-Slab Overlapping Seam Stitching (`PHerc1447 w058` & `PHerc0841 w00`)
- **`PHerc1447 w058`** (`512×512×768`, 3 slabs × `320z`, `96z` overlap, `z∈[13520,14288]`, strictly prize-allowed): **`100.0%` global seam winding consistency**, median seam residual **`1.14 vx` (`9.9 µm`)**, `6.87 cm²` (**26 full-height sheets**), `Bad 4-Cycles: 83 → 0` in **`83.2 s`** on `54ddc82` (`9.1×` faster than Phase 2 `759.3 s` / `7.845 cm²`).
- **`PHerc0841 w00`** (`638×475×694`, 3 slabs × `320z`, `96z` overlap): **`99.7%` seam consistency**, **`1.10 vx` (`10.3 µm`)** median seam residual, `7.47 cm²` (`1.04 cm²` largest, 11 full-height sheets) in `138.3 s`.

![Multi-slab 768-slice stitching showcase](docs/figures_v2/multislab_stitch_showcase.png)

### 3. Two-Scroll Live `Reader-V3` (`508/508` Strict) Greek-Letter Ink Knockout & Forward-vs-Reversed Control
Both **`PHerc1447 w058`** (`8.64 µm`) and **`PHerc0841 w00`** (`9.37 µm`, with independent **`2.403 µm` answer key**) are **unseen** by `Reader-V3` and prize-allowed. Using fair **same-sheet MLS tangent-plane projection** (`src/ink_eval/recto_snap.py`) + **native `1.0-vx` isotropic 17-layer spacing** + **Voronoi clamping**:
- **`PHerc0841 w00` vs `2.403 µm` Answer Key**: **`HoloLock` (CT Recto-Snap + Voronoi)** hits **`r=0.739`**, **`CNR=4.51` (`+33.7%` vs `HerculeX`'s `3.38`!)**, **`AUC=0.981`**, **`false_ink_bg=2.92%` (`4.7×`↓ vs `HerculeX`'s `13.77%`, below human ref `4.06%`!)**, **`bleed=0.00%`** (vs **`28.91%`**). `HoloLock` NoSnap sits **`1.18 vx`** from the official mesh (`1.67×` closer than `HerculeX`'s `1.98 vx`).
- **`PHerc1447 w058` vs Official Ref**: **`HoloLock` CT Recto-Snap** cuts `signed_offset` **`+1.73 → +0.41 vx`** (`d_med=1.88 vx`), lifts `Dice` `0.585 → 0.643`, **`bleed=0.00%`**. Drop-in **Hybrid `HerculeX + HoloLock Recto-Snap + Voronoi`** hits **`r=0.749, AUC=0.969, CNR=3.38, Dice=0.715`** (`+0.092` over `HerculeX` fixed `0.623`, **`0.00%` bleed vs `25.77%`**).
- **Forward-vs-Reversed CT-Layer-Order Control**: Reversing depth order (`stack[::-1]`) causes **`100.2%` contrast collapse** on `PHerc1447 w058` (`FG-BG: 0.298 → -0.001, AUC: 0.951 → 0.543`) and **`81.9%` / `83.0%` collapse** on `PHerc0841 w00` vs `2.4 µm` key (`NoSnap: 0.362 → 0.066`, `RectoSnap: 0.331 → 0.056`) — proving true physical recto ink!

![Wave C Reader-V3 ink knockout on PHerc1447 w058](docs/figures_v2/ink_knockout_pherc1447_w058.png)
![Wave C Reader-V3 ink knockout on PHerc0841 w00](docs/figures_v2/ink_knockout_pherc0841_w00.png)
![Forward vs Reversed CT-layer-order control](docs/figures_v2/depth_reversal_control.png)

> Also note Wave-B engine progress in sibling worktree (`54ddc82e4608267590c3408540b89a6ddb10dbe3`, pending merge onto `main`): `5.559 s/crop`, `sJump=1.00%`, `dupW=0.024%`, `iso10=97.75%`, `28/28` tests, plus unseen held-out scrolls `PHerc0813` (`66.81% R@2, 1.11% sJump`) and `PHerc0826` (`74.22% R@2, 0.27% sJump`).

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
8. **Pure WSM v3 Adapter (`src/wsm_adapter/`, `--mode wsm`)**: Feeds `scrollprize/winding_surface_model_v3` outputs (`band_p, normal_zyx, embedding[32], phase`) purely (never mixing `windcon`/`m7` rays) into HoloLock's C++20 holonomy lock + coupled isometric `tifxyz` flattener + multi-slab seam stitcher (`12/12` wraps resolved beyond the ~6-wrap phase limit, `hol=0.000%`, `dup=0.00%`, `100.0%` seam consistency).

---

## Quick Start

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e . pybind11
.venv/bin/python src/hololock/cpp/build_ext.py

# Unit & compatibility tests
PYTHONPATH=src .venv/bin/python tests/test_hololock.py
PYTHONPATH=src .venv/bin/python tests/test_villa_compat.py
PYTHONPATH=src .venv/bin/python tests/test_wsm_adapter.py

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

# Wave-C MLS + CT recto-snap 2-scroll Reader-V3 knockout & depth-reversal control
HOLOLOCK_SRC=src .venv/bin/python scripts/run_wave_c_ink_knockout.py

# Pure WSM v3 mode CLI
PYTHONPATH=src .venv/bin/python -m wsm_adapter --mode wsm --wsm-npz path/to/wsm.npz --out-dir outputs/wsm
```

## License & Attribution

- Code: [MIT License](LICENSE).
- CT volumes, `m7` masks, umbilici, and `PHerc1447 w058`: [Vesuvius Challenge Open Data](https://scrollprize.org/data).
- Ground-truth recto patches: [`Qualzz20/ATLAS-15k`](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) (MIT).
- Ink checkpoint: [`domenicor046/reader-v3`](https://huggingface.co/domenicor046/reader-v3) (MIT).
- Upstream comparison binary: [`adambetka2/HerculeX`](https://github.com/adambetka2/HerculeX) (`d1d5c6cf2c4ebc9788efed03323bdba34d4bea52`).
- `tifxyz` & `spiral-fitting` formats follow [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa).
