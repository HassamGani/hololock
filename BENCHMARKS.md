# HoloLock Multi-Scroll Benchmarks

Quantitative evaluation across **6 diverse Herculaneum scrolls** spanning 2 ESRF scan resolutions (`8.640 µm` and `9.362 µm`), tight inner cores to outer rims (`r ≈ 455 vx` to `2,368 vx`), and **143 human-verified physical papyrus wraps** (`201` patches, `2,383,457` GT nodes) streamed from `Qualzz20/ATLAS-15k` (**all strictly `3DINK_PRIZE_ALLOWED == True`**).

All upstream comparisons run the **actual compiled `adambetka2/HerculeX` C11+Metal `unroll-trace` binary** (commit `d1d5c6cf2c4ebc9788efed03323bdba34d4bea52`), plus a zero-confound bilinear `3-vx` upsampled control (`Upstream_HerculeX_3vx_interp`) to eliminate grid-spacing quantization bias.

---

## 1. Benchmark Regions (`384 × 384 × 192` voxels)

| Scroll | Res (µm) | Energy | Crop Centre `(x, y, z)` | Radius | Storage | Patches → Wraps | GT Nodes |
|---|---:|---:|---|---:|---|---:|---:|
| `PHerc0125` | 9.362 | 113 keV | `(4306, 3756, 7001)` | ≈ 586 vx | Local cache | 23 → 20 | 220,582 |
| `PHerc0800` | 8.640 | 116 keV | `(3843, 6310, 14028)` | ≈ 997 vx | Local cache | 26 → 26 | 321,064 |
| `PHerc1203` | 9.362 | 113 keV | `(3281, 3597, 9880)` | ≈ 455 vx | Local cache | 24 → 24 | 254,637 |
| `PHerc0358` | 9.362 | 113 keV | `(1859, 2482, 4106)` | ≈ 2,368 vx | Local cache | 37 → 21 | 418,620 |
| `PHerc1545` | 9.362 | 113 keV | `(3076, 2670, 9169)` | ≈ 758 vx | Google Drive | 22 → 22 | 265,098 |
| `PHerc1447` | 8.640 | 116 keV | `(4831, 4879, 6507)` | ≈ 1,284 vx | Google Drive | 69 → 30 | 903,456 |
| **Total** | | | | | | **201 → 143** | **2,383,457** |

> All `PHerc1545` and `PHerc1447` umbilici were estimated purely from Level-4 CT radial gradient symmetry (zero GT peeking) and verified strictly below the reserved top-1/3 Z cutoff (`PHerc1545: z < 13,974`, `PHerc1447: z < 16,198`).

---

## 2. Phase-2 Headline: 6-Scroll Head-to-Head vs Real Upstream `adambetka2/HerculeX`

Evaluated with **HoloLock v2 (`b4c006c378db18771c15d825abfc0aae26d61c12`, multithreaded C++20)** imported read-only alongside `Baseline A`, compiled upstream `HerculeX` (`d1d5c6cf`, raw `6-vx` pieces & zero-confound `3-vx` bilinear control), and the drop-in hybrid **`HerculeX + HoloLock S3/4`** (`benchmarks/results_6scrolls_b4c006c.json`).

| Method | GT Med (`vx` / `µm`) ↓ | R@2 vx ↑ | R@4 vx ↑ | sJump ↓ | dupW ↓ | hol ↓ | jfArea ↑ | Pieces | iso10 ↑ | fCoh ↑ | Slab Bleed ↓ | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline A (`m7 + GrowPatch`) | 5.835 / 53.0 | 14.42% | 37.63% | 56.45% | 77.319% | 0.000%* | 0.230 cm² | 34.2 | 11.15% | 0.302 | 0.42% | 2.16 s |
| Upstream `HerculeX` (C11+Metal raw `6-vx`) | 3.069 / 28.0 | 16.63% | 77.49% | 4.42% | 1.114% | 0.000% | 0.964 cm² | 95.8 | 97.75% | 0.320 | 4.42% | **0.75 s** |
| Upstream `HerculeX` (`3-vx` interp control) | 1.995 / 18.2 | 52.32% | 84.49% | 4.42% | 1.114% | 0.000% | 0.964 cm² | 95.8 | **98.16%** | **0.388** | 2.00% | 0.75 s |
| **HoloLock v2 (`b4c006c`, Standalone)** | 1.712 / 15.6 | 65.58% | 87.06% | **3.91%** | **0.048%** | **0.000%** | 1.044 cm² | 122.0 | 93.11% | 0.381 | **0.00%** | 5.92 s |
| **`HerculeX + HoloLock S3/4` (Hybrid)** | **1.699 / 15.5** | **65.81%** | **88.43%** | 4.42% | 1.114% | **0.000%** | **1.084 cm²** | 96.7 | 92.75% | 0.383 | **0.00%** | 5.09 s |

*\*Baseline A contains only `k=0` edges (no normal-ray `k=+1` edges).*

### Per-Scroll Breakdown (`Upstream HerculeX 3-vx` vs `HoloLock v2 b4c006c` vs `Hybrid S3/4`)

| Scroll | Wraps | Med Err (`vx`) HX3 / HL2 / Hyb | R@2 (`%`) HX3 / HL2 / Hyb | sJump (`%`) HX3 / HL2 / Hyb | dupW (`%`) HX3 / HL2 / Hyb | jfArea (`cm²`) HX3 / HL2 / Hyb | Bleed (`%`) HX3 / HL2 / Hyb | HL2 Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `PHerc0125` | 20 | 2.17 / **1.87** / 1.88 | 44.6 / **54.8** / 54.5 | **4.17** / 4.18 / **4.17** | 1.95 / **0.08** / 1.95 | 0.89 / 1.00 / **1.03** | 2.87 / **0.00** / **0.00** | 6.69 s |
| `PHerc0800` | 26 | 2.49 / 2.16 / **2.05** | 38.2 / 46.0 / **48.6** | 7.04 / **4.08** / 7.04 | 3.44 / **0.14** / 3.44 | 0.80 / 0.92 / **0.97** | 3.97 / **0.00** / **0.00** | 6.67 s |
| `PHerc1203` | 24 | 1.83 / **1.52** / 1.53 | 58.1 / **75.9** / 74.8 | 0.08 / **0.02** / 0.08 | 0.11 / **0.00** / 0.11 | 0.97 / 1.04 / **1.06** | 0.65 / **0.00** / **0.00** | 5.89 s |
| `PHerc0358` | 21 | 1.87 / **1.55** / **1.55** | 55.3 / **74.1** / **74.1** | **0.22** / 0.24 / **0.22** | 0.39 / **0.02** / 0.39 | 0.97 / **1.08** / 1.07 | 1.37 / **0.00** / **0.00** | 6.09 s |
| `PHerc1545` | 22 | 1.82 / **1.60** / 1.61 | 58.2 / 69.7 / **70.0** | **8.31** / 8.69 / **8.31** | 0.62 / **0.04** / 0.62 | 1.13 / 1.09 / **1.25** | 2.37 / **0.00** / **0.00** | 6.19 s |
| `PHerc1447` | 30 | 1.79 / **1.56** / 1.57 | 59.6 / **73.0** / 72.8 | 6.69 / **6.22** / 6.69 | 0.16 / **0.01** / 0.16 | 1.03 / **1.14** / 1.13 | 0.80 / **0.00** / **0.00** | 4.00 s |

> Phase-1 standalone Python/PyTorch `HoloLock` (`5249bef`) on the same 6 scrolls (`benchmarks/results_6scrolls_v2.json`) achieved `med=1.97 vx`, `R@2=54.90%`, `R@4=82.03%`, `sJump=5.73%`, `dupW=11.04%`, `jfArea=0.93 cm²`, `68.7` pieces, `iso10=85.1%`, `bleed=0.00%` in `42.43 s`.
>
> **Wave B preview (`54ddc82e4608267590c3408540b89a6ddb10dbe3`, sibling worktree pending merge onto `main`)**: 4-scroll mean reached **`5.559 s/crop`** (`5.62×` faster than Phase 1), `54.50` pieces, GT med `1.722 vx`, R@2 `65.36%`, **`sJump=1.00%`** (`PHerc0125`: `1.82%`, `PHerc0800`: `1.91%`, `PHerc1203`: `0.02%`, `PHerc0358`: `0.24%`), **`dupW=0.024%`** (`514×`↓ vs Phase 1), **`iso10=97.75%`**, `hol=0.000%`, `bleed=0.00%` (`28/28` tests, `956,965/956,965` retained winding links consistent). On 2 brand-new unseen held-out scrolls (`441,877` GT pts, frozen params): `PHerc0813` (`66.81% R@2`, `1.11% sJump`, `0.014% dupW`) and `PHerc0826` (`74.22% R@2`, `0.27% sJump`, `0.015% dupW`).

---

## 3. Deliverable 2: Multi-Slab Overlapping Seam Stitching (`PHerc1447 w058` & `PHerc0841 w00`)

Tested on **`PHerc1447 w058`** (`512 × 512 × 768`, `x ∈ [2208, 2720], y ∈ [2816, 3328], z ∈ [13520, 14288]`, strictly `< 16,198` reserved cutoff → **`3DINK_PRIZE_ALLOWED == True`**), split into **3 overlapping slabs** (`[0:320]`, `[224:544]`, `[448:768]`, **`96`-slice z-overlap**, `6.64 mm` height), reconciled globally via C++20 `holonomy_lock` + `solve_l1_winding`:

| Metric | Phase-2 (`5249bef`, `multislab_report.json`) | Wave-C (`54ddc82`, `multislab_report_v2.json`) |
|---|---:|---:|
| Seam `s0 ↔ s1` (`z=[224:320]`) | 46,727 matched, 59 links, med `1.23 vx` / p90 `3.00 vx` | 44,774 matched, 68 links, med `1.24 vx` / p90 `3.00 vx` |
| Seam `s1 ↔ s2` (`z=[448:544]`) | 45,743 matched, 60 links, med `1.00 vx` / p90 `3.00 vx` | 43,717 matched, 91 links, med `1.00 vx` / p90 `3.01 vx` |
| **Overall Median Seam Residual** | **`1.122 vx` (`9.69 µm`)** | **`1.14 vx` (`9.9 µm`)** |
| **Bad Seam 4-Cycles** | **`222 → 0`** | **`83 → 0`** |
| **Global Seam Winding Consistency** | **`100.0%`** | **`100.0%`** |
| **Total Stitched Area** | **`7.845 cm²`** (31 sheets, 16 full-height) | **`6.87 cm²`** (35 sheets, **26 full-height**) |
| **Largest Continuous Stitched Sheet** | **`3.134 cm²`** | `0.73 cm²` |
| **Runtime (M4 Max, 3 slabs)** | 759.3 s | **`83.2 s` (9.1× faster)** |

Also stitched **`PHerc0841 w00`** (`638 × 475 × 694`, 3 slabs × `320z`, `96z` overlap, `54ddc82`): `7.47 cm²` (35 sheets, 11 full-height, `1.04 cm²` largest), `104,762` matched surfels (`346` sheet links), **`99.7%` seam consistency**, **`1.10 vx` (`10.3 µm`)** median seam residual in `138.3 s`.

Stitched VC3D `tifxyz` exports saved to Google Drive (`outputs/multislab_w058_v2/tifxyz/`, `outputs/multislab_0841_w00/tifxyz/`). Visual: [`docs/figures_v2/multislab_stitch_showcase.png`](docs/figures_v2/multislab_stitch_showcase.png).

---

## 4. Deliverable 3: Two-Scroll Live `Reader-V3` Knockout & Forward-vs-Reversed Control

Official MIT checkpoint `domenicor046/reader-v3` (`reader-v3.pth`, `34,546,498` params, **`508/508` tensors loaded `strict=True`** on Apple M4 Max MPS). Both **`PHerc1447 w058`** (`8.64 µm`, `z ∈ [13520, 14288]`) and **`PHerc0841 w00`** (`9.37 µm`, with independent **`2.403 µm` answer key**!) are **strictly unseen** during `Reader-V3` training (`{0139, 1667, Paris4, 0814, 0009B, 0343P, 0500P2, 0172}`) and prize-allowed.

All Wave-C methods use **identical fair same-sheet MLS tangent-plane projection** (`src/ink_eval/recto_snap.py`, `k=12, σ=4.5 vx`) and **native `1.0-vx` isotropic 17-layer depth spacing (`[-8..+8]`)**, optionally combined with **zero-training CT recto-face snapping** (air-to-papyrus rising edge inside each vertex's strict Voronoi half-cell) and **Voronoi boundary clamping** (`bleed = 0.00%`). Evaluated on `54ddc82` (`benchmarks/ink_knockout_wave_c.json`).

### 4a. `PHerc1447 w058` (`8.64 µm`, `258,858` common valid px = `98.75%`, vs Official Mesh `Reader-V3`)

| Surface + 17-Layer Method | `r` ↑ | **CNR** ↑ | **ROC-AUC** ↑ | Top-15% **Dice** ↑ | False-Ink BG ↓ | Bleed ↓ | `d_med` / `signed` (`vx`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phase-2 Upstream `HerculeX` (discrete NN, Fixed) | −0.005 | 0.12 | 0.700 | 0.087 | 3.17% | 18.03% | 3.39 / +1.72 |
| Wave-C Upstream `HerculeX` (MLS, Fixed) | **0.749** | **4.06** | **0.981** | 0.623 | **5.22%** | 25.77% | 2.30 / +1.74 |
| Wave-C `HoloLock` (MLS, No Snap, Voronoi) | 0.661 | 2.84 | 0.942 | 0.585 | 6.52% | **0.00%** | 2.45 / +1.73 |
| Wave-C `HoloLock` (MLS, CT Recto-Snap + Voronoi) | 0.669 | 2.40 | 0.920 | 0.643 | 14.64% | **0.00%** | 1.88 / **+0.41** |
| **Hybrid `HerculeX + HoloLock Recto-Snap + Voronoi`** | **0.749** | 3.38 | 0.969 | **0.715** | 7.51% | **0.00%** | **1.85** / +0.59 |

### 4b. `PHerc0841 w00` (`9.37 µm`, `261,577` common valid px = `99.78%`)

**vs Official Mesh `Reader-V3`:**

| Surface + 17-Layer Method | `r` ↑ | **CNR** ↑ | **ROC-AUC** ↑ | Top-15% **Dice** ↑ | False-Ink BG ↓ | Bleed ↓ | `d_med` / `signed` (`vx`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Upstream `HerculeX` (MLS, Fixed) | **0.783** | **4.26** | **0.989** | **0.695** | 7.09% | 28.91% | 1.98 / +1.04 |
| `HoloLock` (MLS, No Snap, Voronoi) | 0.737 | 3.78 | 0.975 | 0.618 | 5.92% | **0.00%** | **1.18** / +0.58 |
| `HoloLock` (MLS, CT Recto-Snap + Voronoi) | 0.719 | 3.76 | 0.973 | 0.656 | **4.91%** | **0.00%** | 1.74 / −0.67 |
| Hybrid `HerculeX + HoloLock Recto-Snap + Voronoi` | 0.689 | 2.79 | 0.979 | 0.659 | 20.80% | **0.00%** | 2.14 / −0.11 |

**vs Independent `2.403 µm` Scan Answer Key (`PHerc0841 w00`):**

| Surface + 17-Layer Method | `r` ↑ | **CNR** ↑ | **ROC-AUC** ↑ | Top-15% **Dice** ↑ | False-Ink BG ↓ | Bleed ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Official Human Mesh → `Reader-V3` (ceiling) | 0.816 | 5.82 | 0.996 | 0.752 | 4.06% | — |
| Upstream `HerculeX` (MLS, Fixed) | 0.715 | 3.38 | **0.988** | 0.699 | 13.77% | 28.91% |
| `HoloLock` (MLS, No Snap, Voronoi) | 0.699 | 3.65 | 0.974 | 0.616 | 6.97% | **0.00%** |
| **`HoloLock` (MLS, CT Recto-Snap + Voronoi)** | **0.739** | **4.51** | 0.981 | 0.635 | **2.92%** | **0.00%** |
| Hybrid `HerculeX + HoloLock Recto-Snap + Voronoi` | 0.692 | 2.72 | 0.983 | **0.714** | 27.14% | **0.00%** |

> **Key findings**: (1) Switching from discrete stride-6 nearest-neighbor surfels to smooth **same-sheet MLS projection** eliminates staircase artifacts and dramatically lifts *every* tracer's ink readability (`PHerc1447 w058`: `HerculeX r: -0.005 → +0.749`, `HoloLock r: +0.385 → +0.669`, `PHerc0841 w00`: `HoloLock d_med = 1.18 vx`, `1.67×` closer than `HerculeX`). (2) **Voronoi clamping eliminates `100%` of cross-wrap bleed** (`25.8%–28.9% → 0.00%`). (3) Against the **independent `2.403 µm` ground-truth ink scan**, zero-training **`HoloLock` CT Recto-Snap + Voronoi** beats `HerculeX` MLS Fixed by **`+0.024 r`, `+33.7% CNR` (`4.51` vs `3.38`), and `4.7×` lower false-ink background (`2.92%` vs `13.77%`)** — even lower than the human reference mesh (`4.06%`). (4) Drop-in **Hybrid `HerculeX + HoloLock Recto-Snap + Voronoi`** hits the highest Dice on both scrolls (`0.715` on `w058`, `0.714` vs `2.4 µm` on `w00`) with `0.00%` bleed. Note the honest tradeoff: `HerculeX`'s un-clamped fixed window scores higher raw `r`/`AUC` against `Reader-V3`'s own reference (`w058: 0.749 vs 0.669`, `w00: 0.783 vs 0.737`) while incurring `25.8%–28.9%` cross-wrap bleed.

### 4c. Forward-vs-Reversed CT-Layer-Order Control (`benchmarks/depth_reversal_control.json`)

Single-direction `Reader-V3` (`both_directions=False`) on the physical `outward → inward` order vs exact reversed `inward → outward` order (`stack[::-1]`): real recto ink collapses sharply on reversal, ruling out 2D surface-texture artifacts.

| Scroll / Stack | True Order (`FG-BG` / `AUC` / `r`) | Reversed (`FG-BG` / `AUC` / `r`) | **Contrast Collapse ↓** |
|---|---:|---:|---:|
| `PHerc1447 w058` — Official Ref | `0.561` / `1.000` / `0.981` | `0.020` / `0.787` / `0.218` | **96.5%** |
| **`PHerc1447 w058` — HoloLock (MLS, NoSnap)** | `0.298` / `0.951` / `0.660` | **`-0.001` / `0.543` / `0.049`** | **100.2%** |
| `PHerc1447 w058` — HoloLock (MLS, RectoSnap) | `0.312` / `0.929` / `0.635` | `0.097` / `0.796` / `0.497` | **68.9%** |
| `PHerc0841 w00` — Official Ref (vs `2.4 µm`) | `0.456` / `0.996` / `0.816` | `0.083` / `0.706` / `0.399` | **81.7%** |
| **`PHerc0841 w00` — HoloLock (MLS, NoSnap, vs `2.4 µm`)** | `0.362` / `0.977` / `0.708` | `0.066` / `0.714` / `0.336` | **81.9%** |
| **`PHerc0841 w00` — HoloLock (MLS, RectoSnap, vs `2.4 µm`)** | `0.331` / `0.981` / `0.735` | `0.056` / `0.753` / `0.400` | **83.0%** |

Visuals: [`ink_knockout_pherc1447_w058.png`](docs/figures_v2/ink_knockout_pherc1447_w058.png), [`ink_knockout_pherc0841_w00.png`](docs/figures_v2/ink_knockout_pherc0841_w00.png), [`depth_reversal_control.png`](docs/figures_v2/depth_reversal_control.png).

---

## 5. Pure WSM v3 Adapter (`src/wsm_adapter/`, `--mode wsm`)

Directly addresses the two documented open gaps of `scrollprize/winding_surface_model_v3` — (a) greedy phase-histogram clustering drifting past `~6` windings, and (b) uncoupled local `49×49` planar decoders lacking cross-slab stitching — while keeping WSM v3 crossings **100% pure** (never mixing `windcon`/`m7` rays). Verified via `tests/test_wsm_adapter.py`:

- **12-wrap synthetic scroll** (phase saturated past wrap 5 + `32-D` embeddings repeating every 4 wraps + touching Y-junction bridge): **`12/12` wraps resolved**, `hol = 0.000%`, `dup = 0.00%`, **`iso10 = 86.9%`**, `bleed = 0.00%`, **`12/12` valid VC3D `tifxyz` exports**.
- **2-slab WSM seam stitching** (12 wraps, geometry + normal + `32-D` embedding cosine matching): **`12/12` stitched**, **`100.0%` seam winding consistency** in `1.62 s`.

---

## 5. Phase-1 Component Ablation Study (4-Scroll Mean, `benchmarks/results.json`)

| Variant | Med (`vx`) ↓ | R@2 ↑ | R@4 ↑ | sJump ↓ | dupW ↓ | jfArea ↑ | iso10 ↑ | fCoh ↑ | bleed ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full HoloLock (`5249bef`) | **2.08** | **51.74%** | 78.99% | 4.12% | **12.35%** | 0.90 cm² | 84.3% | 0.365 | **0.00%** |
| w/o CT Hessian Enhance | 2.18 | 47.98% | 79.18% | 4.04% | 13.69% | 0.92 cm² | 85.1% | 0.366 | 0.00% |
| w/o Junction-Risk Gate | 2.11 | 51.32% | 78.55% | 4.10% | 13.19% | 0.92 cm² | 83.8% | 0.365 | 0.00% |
| w/o Hodge + Cycle Holonomy + Min-Cut | 6.29 | 26.82% | 44.28% | **45.58%** | **62.32%** | **0.35 cm²** | 64.2% | 0.323 | 0.00% |
| w/o Coupled Opt + Iso Relax | 2.49 | 40.12% | 75.16% | 4.12% | 12.35% | 0.86 cm² | **18.0%** | 0.344 | 0.00% |
| w/o Adaptive Voronoi Slab | 2.08 | 51.74% | 78.99% | 4.12% | 12.35% | 0.90 cm² | 84.3% | 0.365 | **0.69%** |

## 6. VC3D & `ScrollPrize/villa` Compatibility Audit

- `tifxyz` exports verified with `verify_with_villa_rules` (`format == "tifxyz"`, reciprocal `scale`, finite float32, `Z > 0`): **`PHerc0125` 40/40, `PHerc0800` 40/40, `PHerc1203` 40/40, `PHerc0358` 40/40 (`160/160` valid)**.
- `spiral-fitting` bundles exported to Google Drive (`outputs/villa_compat/<scroll>/`): `surface_tracks.json`, `relative_winding_pairs.json` (`3,033–5,000` verified `Δw=+1` pairs/scroll), and `wrap_check_report.json`.
