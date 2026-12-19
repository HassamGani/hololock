# HoloLock 0.3.1 — December 2026 Vesuvius Challenge Progress Prize Submission Draft

**Project:** HoloLock — Holonomy-Locked Topological Winding, Coupled Multi-Sheet Surface Tracing & Recto-Snapped Rendering for Herculaneum Scrolls  
**Repository:** [https://github.com/HassamGani/hololock](https://github.com/HassamGani/hololock) (release `v0.3.1`)  
**License:** MIT  
**Target:** Vesuvius Challenge — December 2026 Progress Prizes (deadline Dec 31, 2026, 11:59 PM PT)  
**Primary compatibility:** `ScrollPrize/villa` (`tifxyz` + `spiral-fitting` relative winding pairs), VC3D, `scrollprize/winding_surface_model_v3` (precomputed prediction adapter), pure CPU C++20 `std::thread` core (no GPU required for surface tracing)

---

## Summary (Pitch)

Touching, compressed, and cracked papyrus wraps in Herculaneum CT volumes frequently induce **winding-number sheet switches**, **duplicate wrap merges**, and **cross-wrap ink bleed** in local surface extractors. **HoloLock 0.3.0** solves all three classically on CPU by enforcing exact integer-winding holonomy over triangles and mixed quadrilaterals before Dinic min-cut sheet separation, coverage-preserving chart continuation, coupled isometric `tifxyz` grid optimization, and sub-voxel Voronoi-clamped slab rendering — plus a zero-training MLS tangent-plane CT recto-snap stage (`src/ink_eval/recto_snap.py`) for clean ancient Greek-letter extraction.

Across **4 core scrolls**, **2 held-out unseen scrolls**, a **6-scroll head-to-head against the real compiled `adambetka2/HerculeX` C11+Metal binary (`d1d5c6cf`)**, **3-slab 768-slice stitching**, and **2 unseen prize-allowed scrolls evaluated with live `Reader-V3` (`508/508` weights)**, HoloLock achieves **zero holonomy violations across 1,005,920 retained edges**, **zero measured cross-wrap bleed**, **0.908% sheet jumps**, **0.023% duplicate-wrap merges**, **98.03% mesh isometry**, and **+33.7% higher CNR with 4.7× lower false-ink background** than upstream `HerculeX` on `PHerc0841 w00` against the independent `2.403 µm` answer key.

---

## Headline Verified Numbers

### 1. Four-Scroll Benchmark & Evolution (110 `ATLAS-15k` patches, 91 wraps, `3DINK_PRIZE_ALLOWED == True`)

| Method | Pieces | Median vx ↓ | R@2 ↑ | R@4 ↑ | sJump ↓ | dupW ↓ | JF cm² ↑ | Iso10 ↑ | Seconds/crop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · GrowPatch | 42.75 | 6.221 | 15.54% | 37.47% | 54.684% | 72.447% | 0.3008 | 10.94% | 2.555 |
| B · HerculeX-style | 53.50 | 6.164 | 19.81% | 42.37% | 44.591% | 62.468% | 0.3290 | 16.61% | 2.170 |
| `5249bef` (v0.1) | 81.75 | 2.076 | 51.74% | 78.99% | 4.123% | 12.350% | 0.8962 | 84.28% | 31.253 |
| `b4c006c` (v0.2 C++20) | 135.25 | 1.776 | 62.68% | 84.54% | 2.130% | 0.060% | 1.0093 | 92.96% | 6.532 |
| `54ddc82` (seam-gated) | 54.50 | 1.722 | 65.36% | 80.74% | 0.998% | 0.024% | 0.9567 | 97.75% | **5.559** |
| **HoloLock 0.3.0 (Wave C)** | 186.50 | **1.528** | **68.82%** | **85.65%** | **0.908%** | **0.023%** | **1.0508** | **98.03%** | 7.462 |

- **PHerc0800 coverage recovery**: R@4 recovered from `59.69%` → **`73.94%`** (`46/47` crossing pairs restored; `58/59` endpoints remain assigned; `57` shared, `1` split cleanly). Tradeoff noted honestly: PHerc0800 fragments from 57 to 359 pieces as smaller uncut remnants survive.
- **Zero holonomy violations** across `1,005,920` retained edges; **zero measured bleed**; **`160/160`** exported `tifxyz` directories independently validated.
- **Held-out unseen scrolls (frozen parameters)**: `PHerc0813` R@4 **`86.96%`** (`8.445 s`), `PHerc0826` R@4 **`92.08%`** (`8.452 s`, `7.394 s` in paired timing).

### 2. Six-Scroll Head-to-Head vs Real Compiled `adambetka2/HerculeX` (`d1d5c6cf`, `2.38M` GT nodes)

| Method | GT Med (`vx` / `µm`) ↓ | R@2 ↑ | R@4 ↑ | sJump ↓ | dupW ↓ | jfArea ↑ | iso10 ↑ | Bleed ↓ | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Upstream `HerculeX` (raw `6-vx`) | 3.069 / 28.0 | 16.63% | 77.49% | 4.42% | 1.114% | 0.964 cm² | 97.75% | 4.42% | **0.75 s** |
| Upstream `HerculeX` (`3-vx` interp) | 1.995 / 18.2 | 52.32% | 84.49% | 4.42% | 1.114% | 0.964 cm² | **98.16%** | 2.00% | 0.75 s |
| HoloLock v2 (`b4c006c`, step=3.0) | 1.712 / 15.6 | 65.58% | 87.06% | 3.91% | 0.048% | 1.044 cm² | 93.11% | **0.00%** | 5.92 s |
| `HerculeX + HoloLock S3/4` (Hybrid) | 1.699 / 15.5 | 65.81% | **88.43%** | 4.42% | 1.114% | **1.084 cm²** | 92.75% | **0.00%** | 5.09 s |
| **HoloLock 0.3.0 (`030fb3f`, step=2.5)** | **1.482 / 13.5** | **71.20%** | 87.93% | **3.09%** | **0.018%** | 1.074 cm² | 97.83% | **0.00%** | 5.01 s |

*`HoloLock 0.3.0` (`benchmarks/results_6scrolls_v030.json`, 2 CPU threads + MPS) improves **11/12** metrics vs `b4c006c` (`+5.62 pp R@2`, `−0.230 vx` median error, `62.6×` lower `dupW` than `HerculeX 3-vx`, `fCoh=0.395`; tradeoff: `122.0 → 156.8` pieces).*

### 3. Multi-Slab Overlapping Seam Stitching

- **`PHerc1447 w058`** (`512×512×768`, 3 slabs × `320z`, `96z` overlap, `8.64 µm`): **`100.0%` seam winding consistency** (`159` seam links, `Bad 4-Cycles: 83 → 0`), median seam residual **`1.14 vx` (`9.8 µm`)**, `6.91 cm²` (`26` full-height sheets) in **`66.1 s`** (`11.5×` faster than initial `759.3 s`).
- **`PHerc0841 w00`** (`638×475×694`, 3 slabs × `320z`, `96z` overlap, `9.37 µm`): **`99.9%` seam consistency**, median seam residual **`1.02 vx` (`9.6 µm`)**, **`8.54 cm²`** (**`3.20 cm²` largest sheet**, `3.1×` larger than `54ddc82`'s `1.04 cm²`) in **`108.8 s`**.

### 4. Two-Scroll Live `Reader-V3` (`508/508` Strict) Greek-Letter Ink Knockout & Reversed-Depth Control

Evaluated with fair same-sheet MLS tangent-plane projection (`k=12, σ=4.5 vx`), native `1.0-vx` 17-layer spacing, and Voronoi clamping (zero training overlap, strictly prize-allowed):

- **`PHerc0841 w00` vs independent `2.403 µm` answer key** (`261,577` common valid px, `99.78%`):
  - `HoloLock` CT Recto-Snap + Voronoi: **`r = 0.7385`**, **`CNR = 4.513`** (`+33.7%` vs upstream `HerculeX` `3.375`), **`AUC = 0.9809`**, **`false_ink_bg = 2.92%`** (`4.7×` lower than `HerculeX`'s `13.77%`, below human ref `4.06%`), **`bleed = 0.00%`** (vs `28.91%`).
  - `HoloLock` NoSnap sits `1.181 vx` from the official mesh (`1.67×` closer than `HerculeX`'s `1.975 vx`).
- **`PHerc1447 w058` vs official reference** (`258,858` common valid px, `98.75%`):
  - `HoloLock` CT Recto-Snap cuts signed offset `+1.734 → +0.412 vx` (`d_med = 1.88 vx`), `Dice 0.5852 → 0.6429`, **`bleed = 0.00%`**.
  - Hybrid `HerculeX + HoloLock Recto-Snap + Voronoi`: **`r = 0.7489`**, **`AUC = 0.9687`**, **`CNR = 3.382`**, **`Dice = 0.7152`** (`+0.092` vs fixed `HerculeX` `0.6231`), **`bleed = 0.00%`** (vs `25.77%`).
- **Forward-vs-Reversed CT-Layer-Order Control (`HoloLock 0.3.0`)**:
  - `PHerc1447 w058` (`HoloLock` NoSnap): `FG − BG` collapses **`102.2%`** (`0.286 → -0.006`, `AUC 0.941 → 0.505`, `r 0.636 → 0.002`). Recto-Snap: **`70.2%`** drop (`0.308 → 0.092`).
  - `PHerc0841 w00` vs `2.4 µm` key: `FG − BG` collapses **`79.9%`** (NoSnap: `0.358 → 0.072`, `AUC 0.974 → 0.707`) and **`79.6%`** (Recto-Snap: `0.326 → 0.066`, `AUC 0.978 → 0.746`).

---

## Packaging & Verification Checklist

- `55/55` unit & integration tests passing on macOS (`pytest -q tests`, 2.20 s) including `test_continuation.py`, `test_mesh_parallel.py`, `test_seams.py`, `test_wsm.py`, `test_wsm_adapter.py`, `test_villa_compat.py`, and `test_hololock.py`.
- `160/160` exported `tifxyz` directories validated (`hololock validate-tifxyz` + `benchmarks/audit_exports.py`).
- Strict C++20 `-Wall -Wextra -Werror` compilation verified on Clang (macOS) and GCC (Linux).
- `PHerc0800` `spiral-fitting` export verified (`25,972` rays, hashes verified).
- Lean CPU `Dockerfile`, `.github/workflows/ci.yml` (Ubuntu + macOS matrix), `CONTRIBUTING.md`, zero-setup Colab notebook [`examples/hololock_colab_quickstart.ipynb`](../examples/hololock_colab_quickstart.ipynb), and 3-command S3 walkthrough [`examples/quickstart.md`](../examples/quickstart.md) included.
- Key visual assets ready to attach to submission form:
  - `docs/figures/cross_sections_4scrolls.png`
  - `docs/figures/flattened_strips_4scrolls.png`
  - `docs/figures/benchmark_summary.png`
  - `docs/figures/ablation_chart.png`
  - `docs/figures_v2/benchmark_6scrolls_v030.png`
  - `docs/figures_v2/cross_sections_6scrolls_b4c006c.png`
  - `docs/figures_v2/multislab_stitch_showcase.png`
  - `docs/figures_v2/ink_knockout_pherc0841_w00.png`
  - `docs/figures_v2/ink_knockout_pherc1447_w058.png`
  - `docs/figures_v2/depth_reversal_control.png`

---

## Honest Limitations & Notes for Judges

- Docker container build/run and hosted GitHub Actions CI have been syntax-checked only (not yet executed on remote runners).
- WSM v3 adapters (`src/hololock/wsm.py` and `src/wsm_adapter/`) accept precomputed WSM prediction volumes; end-to-end WSM model inference and full downstream `spiral-fitting` optimization were not run in automated tests.
- On `PHerc0800`, preserving uncut crossing coverage increases mesh piece count (`57 → 359` pieces) and raises crop runtime (`5.56 → 7.46 s` mean across 4 crops; still `4.2×` faster than `v0.1` `31.25 s`).
- All CT/surface datasets are attributed to Vesuvius Challenge Open Data; GT recto patches strictly come from `Qualzz20/ATLAS-15k` (`3DINK_PRIZE_ALLOWED == True`). No cached volume data is committed.
