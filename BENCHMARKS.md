# HoloLock Multi-Scroll Benchmarks

Quantitative evaluation on **4 diverse Herculaneum scrolls** spanning 2 ESRF scan resolutions (`8.640 µm` and `9.362 µm`), inner-core to outer-rim radial curvatures (`r ≈ 455 vx` to `2,368 vx`), and **91 human-verified physical papyrus wraps** (`110` patches, `1,214,903` nodes) streamed directly from `Qualzz20/ATLAS-15k` (all patches strictly satisfy `3DINK_PRIZE_ALLOWED == True`, zero overlap with reserved 3D Ink Detection Prize evaluation regions).

## 1. Benchmark Regions (`384 × 384 × 192` voxels, streamed on-demand from S3)

| Scroll | Scan Resolution | Energy | Crop Centre `(x, y, z)` | Radius from Umbilicus | Regime | ATLAS-15k Patches → Wraps | GT Nodes | Median / Min Wrap Gap |
|---|---:|---:|---|---:|---|---:|---:|---:|
| `PHerc0125` | 9.362 µm | 113 keV | `(4306, 3756, 7001)` | ≈ 586 vx | Tight inner curvature, severe fused `m7` Y-junction blobs | 23 → 20 | 220,582 | 18.5 / 3.7 vx |
| `PHerc0800` | 8.640 µm | 116 keV | `(3843, 6310, 14028)` | ≈ 997 vx | Ultra-tight mid wraps, finer scan, severe central merger cluster | 26 → 26 | 321,064 | 7.6 / 0.3 vx |
| `PHerc1203` | 9.362 µm | 113 keV | `(3281, 3597, 9880)` | ≈ 455 vx | Ultra-tight inner core with sharp hairpin fold | 24 → 24 | 254,637 | 9.1 / 1.3 vx |
| `PHerc0358` | 9.362 µm | 113 keV | `(1859, 2482, 4106)` | ≈ 2,368 vx | Outer S-curved wraps with delamination gap & pinch-points | 37 → 21 | 418,620 | 13.6 / 0.1 vx |

> **Note on published `m7` volumes**: All four public `surface-m7-L0-th0.2.zarr` volumes are strictly binary `{0, 255}`. Against `ATLAS-15k` recto ground truth, `35.4%–48.7%` of GT nodes fall outside the binary `m7` mask, while CT intensity on GT nodes is elevated by `+8` (`PHerc0125`) to `+40` (`PHerc0358`) intensity units above the volume median.

## 2. Macro-Average Comparison (Mean Across All 4 Scrolls)

All three methods share the exact same `cell_stride=6`, `link_radius=9.8`, `mesh_step_vx=3.0`, and official S3 umbilicus centerlines.

| Method | GT Med Err (`vx` / `µm`) ↓ | R@2 vx ↑ | R@4 vx ↑ | Sheet-Jump (`sJump`) ↓ | Same-Wrap Viol (`dupW`) ↓ | Cycle Holonomy (`hol`) ↓ | Jump-Free Area ↑ | Max JF Sheet ↑ | Iso Stretch ≤10% ↑ | Fiber Coh ↑ | Slab Bleed ↓ | Runtime (M4 Max) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline A** (`m7 + GrowPatch CC`) | 6.22 / 56.5 | 15.54% | 37.47% | 54.68% | 72.45% | 0.000%* | 0.30 cm² | 0.044 cm² | 10.9% | 0.294 | 0.60% | 8.10 s |
| **Baseline B** (`HerculeX`-style 8-draw reweighted min-cut) | 6.16 / 56.3 | 19.81% | 42.37% | 44.59% | 62.47% | 0.074% | 0.33 cm² | 0.045 cm² | 16.6% | 0.315 | 1.17% | 15.48 s |
| **HoloLock (Ours)** | **2.08 / 18.9** | **51.74%** | **78.99%** | **4.12%** | **12.35%** | **0.000%** | **0.90 cm²** | **0.076 cm²** | **84.3%** | **0.365** | **0.00%** | 31.25 s |
| **Gain vs Baseline B** | **3.0× tighter** | **+31.9 pp** | **+36.6 pp** | **−90.8% (10.8×↓)** | **−80.2% (5.1×↓)** | **Eliminated** | **2.7× larger** | **1.7× larger** | **5.1× higher** | **+15.9%** | **Exact 0%** | 2.0× compute |

*\*Baseline A contains only `k=0` in-sheet edges (no outward normal-ray `k=+1` edges), so its cycle holonomy is trivially 0.*

> **Note on FFT sharpness**: Raw radial FFT high-frequency energy (`fft_sharpness`) averages `0.4436` (Baseline A), `0.4403` (Baseline B), and `0.4389` (HoloLock). Uncorrelated static produced by multi-wrap averaging inflates isotropic high-frequency FFT power on collapsed sheets (`PHerc0125`, `PHerc0800`), whereas 2D structure-tensor **fiber coherence** (`fCoh`) specifically measures directional woven papyrus fiber sharpness (`0.294` → `0.315` → **`0.365`**), confirmed visually in [`docs/figures/flattened_strips_4scrolls.png`](docs/figures/flattened_strips_4scrolls.png).

## 3. Per-Scroll Detailed Results

### `PHerc0125` (9.362 µm, 20 GT wraps)
| Method | Med (`vx`) ↓ | R@2 ↑ | R@4 ↑ | sJump ↓ | dupW ↓ | hol ↓ | jfArea ↑ | iso10 ↑ | fCoh ↑ | bleed ↓ | t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline A (`GrowPatch`) | 7.74 | 2.8% | 17.1% | 80.01% | 98.91% | 0.00% | 0.00 cm² | 4.0% | 0.236 | 0.19% | 9.07 s |
| Baseline B (`HerculeX`-style) | 8.54 | 5.6% | 21.3% | 66.31% | 88.14% | 0.09% | 0.03 cm² | 15.6% | 0.289 | 0.27% | 16.24 s |
| **HoloLock** | **2.16** | **45.6%** | **75.9%** | **4.61%** | **23.36%** | **0.00%** | **0.96 cm²** | **82.3%** | **0.325** | **0.00%** | 36.97 s |

### `PHerc0800` (8.640 µm, 26 GT wraps, median gap 7.6 vx)
| Method | Med (`vx`) ↓ | R@2 ↑ | R@4 ↑ | sJump ↓ | dupW ↓ | hol ↓ | jfArea ↑ | iso10 ↑ | fCoh ↑ | bleed ↓ | t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline A (`GrowPatch`) | 9.38 | 1.9% | 10.7% | 89.08% | 93.56% | 0.00% | 0.03 cm² | 8.9% | 0.240 | 1.98% | 7.18 s |
| Baseline B (`HerculeX`-style) | 8.03 | 4.8% | 19.3% | 68.20% | 80.04% | 0.09% | 0.04 cm² | 11.6% | 0.243 | 4.19% | 12.39 s |
| **HoloLock** | **2.68** | **37.5%** | **63.9%** | **8.74%** | **17.53%** | **0.00%** | **0.70 cm²** | **80.8%** | **0.350** | **0.00%** | 31.49 s |

### `PHerc1203` (9.362 µm, 24 GT wraps, ultra-tight core r≈455 vx)
| Method | Med (`vx`) ↓ | R@2 ↑ | R@4 ↑ | sJump ↓ | dupW ↓ | hol ↓ | jfArea ↑ | iso10 ↑ | fCoh ↑ | bleed ↓ | t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline A (`GrowPatch`) | 2.36 | 38.4% | 80.8% | 8.51% | 26.96% | 0.00% | 0.82 cm² | 16.6% | 0.375 | 0.08% | 8.25 s |
| Baseline B (`HerculeX`-style) | 2.03 | 48.6% | 89.0% | 3.32% | 11.77% | 0.02% | 0.89 cm² | 21.3% | 0.394 | 0.07% | 14.74 s |
| **HoloLock** | **1.71** | **63.6%** | **91.2%** | **2.78%** | **0.65%** | **0.00%** | **0.91 cm²** | **88.3%** | **0.412** | **0.00%** | 28.93 s |

### `PHerc0358` (9.362 µm, 21 GT wraps, S-curve + delamination)
| Method | Med (`vx`) ↓ | R@2 ↑ | R@4 ↑ | sJump ↓ | dupW ↓ | hol ↓ | jfArea ↑ | iso10 ↑ | fCoh ↑ | bleed ↓ | t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline A (`GrowPatch`) | 5.41 | 19.1% | 41.2% | 41.14% | 70.36% | 0.00% | 0.36 cm² | 14.2% | 0.325 | 0.14% | 7.92 s |
| Baseline B (`HerculeX`-style) | 6.05 | 20.2% | 40.0% | 40.54% | 69.91% | 0.10% | 0.35 cm² | 18.0% | 0.333 | 0.16% | 18.56 s |
| **HoloLock** | **1.75** | **60.3%** | **85.0%** | **0.37%** | **7.86%** | **0.00%** | **1.01 cm²** | **85.6%** | **0.373** | **0.00%** | 27.62 s |

## 4. Component Ablation Study (4-Scroll Mean)

| Variant | Med (`vx`) ↓ | R@2 ↑ | R@4 ↑ | sJump ↓ | dupW ↓ | jfArea ↑ | iso10 ↑ | fCoh ↑ | bleed ↓ | Key Finding |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Full HoloLock** | **2.08** | **51.74%** | 78.99% | 4.12% | **12.35%** | 0.90 cm² | 84.3% | 0.365 | **0.00%** | Best balanced accuracy, topology & readability |
| w/o CT Hessian Enhance | 2.18 | 47.98% | 79.18% | 4.04% | 13.69% | 0.92 cm² | 85.1% | 0.366 | 0.00% | CT fusion boosts R@2 on **all 4 scrolls** (+3.8 pp) and cuts `dupW` (−1.3 pp); minor `jfArea` tradeoff (+0.02 cm²) |
| w/o Junction-Risk Gate | 2.11 | 51.32% | 78.55% | 4.10% | 13.19% | 0.92 cm² | 83.8% | 0.365 | 0.00% | Modest improvement in `dupW` (−0.8 pp), R@2 (+0.4 pp), and largest jump-free sheet (`0.076` vs `0.073 cm²`) |
| w/o Hodge + Cycle Holonomy + Min-Cut | 6.29 | 26.82% | 44.28% | **45.58%** | **62.32%** | **0.35 cm²** | 64.2% | 0.323 | 0.00% | **Core innovation**: removing Stage 2 increases `sJump` **11.1×** and cuts `jfArea` by **−61%** |
| w/o Coupled Opt + Iso Relax | 2.49 | 40.12% | 75.16% | 4.12% | 12.35% | 0.86 cm² | **18.0%** | 0.344 | 0.00% | Stage 3 lifts `iso10` **4.7×** (`18.0% → 84.3%`), R@2 **+11.6 pp**, and `fCoh` `+0.021` |
| w/o Adaptive Voronoi Slab | 2.08 | 51.74% | 78.99% | 4.12% | 12.35% | 0.90 cm² | 84.3% | 0.365 | **0.69%** | Stage 4 eliminates cross-wrap bleed completely (`0.69% → 0.00%`, up to `1.32% → 0.00%` on `PHerc0800`) |

## 5. VC3D `tifxyz` Output Integrity Audit

Every exported HoloLock sheet directory (`outputs/tifxyz/<scroll>/`) was audited via `hololock validate-tifxyz` checking `format == "tifxyz"`, reciprocal `scale == [1/step_vx, 1/step_vx]`, finite float32 coordinates, and VC3D's `Z > 0` validity rule:

- `PHerc0125`: **40 / 40 valid** (`min_Z = 6906.0 > 0`)
- `PHerc0800`: **40 / 40 valid** (`min_Z = 13933.0 > 0`)
- `PHerc1203`: **40 / 40 valid** (`min_Z = 9785.0 > 0`)
- `PHerc0358`: **40 / 40 valid** (`min_Z = 4011.0 > 0`)

Total: **160 / 160 valid VC3D-compatible `tifxyz` quadmeshes**.

Raw per-run JSON metrics are stored in [`benchmarks/results.json`](benchmarks/results.json).
