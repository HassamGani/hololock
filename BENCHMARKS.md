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

---

## 3. Deliverable 2: Multi-Slab Overlapping Seam Stitching (`PHerc1447 w058`)

Tested on a **`512 × 512 × 768`** volume (`x ∈ [2208, 2720], y ∈ [2816, 3328], z ∈ [13520, 14288]`, strictly `< 16,198` reserved cutoff → **`3DINK_PRIZE_ALLOWED == True`**), split into **3 overlapping slabs** (`[0:320]`, `[224:544]`, `[448:768]`, **`96`-slice z-overlap**, `6.64 mm` height), reconciled globally via C++20 `holonomy_lock` + `solve_l1_winding` (`benchmarks/multislab_report.json`).

| Metric | Value |
|---|---:|
| Seam `s0 ↔ s1` (`z=[224:320]`) | 46,727 matched surfels, 59 sheet links, med `1.23 vx` / p90 `3.00 vx` |
| Seam `s1 ↔ s2` (`z=[448:544]`) | 45,743 matched surfels, 60 sheet links, med `1.00 vx` / p90 `3.00 vx` |
| **Overall Median Seam Residual** | **`1.122 vx` (`9.69 µm`)** |
| **Bad Seam 4-Cycles** | **`222 → 0`** |
| **Global Seam Winding Consistency** | **`100.0%`** |
| **Total Stitched Area** | **`7.845 cm²`** (31 sheets, **16 spanning full 768-slice height**) |
| **Largest Continuous Stitched Sheet** | **`3.134 cm²`** |

Stitched VC3D `tifxyz` exports saved to Google Drive (`outputs/multislab_w058/tifxyz/`). Visual: [`docs/figures_v2/multislab_stitch_showcase.png`](docs/figures_v2/multislab_stitch_showcase.png).

---

## 4. Deliverable 3: Live Downstream `Reader-V3` Ink Detection Proof (`PHerc1447 w058`)

Official MIT checkpoint `domenicor046/reader-v3` (`reader-v3.pth`, `34,546,498` params, **`508/508` tensors loaded `strict=True`** on Apple M4 Max MPS, `0.28 s` per `384×384` dual-direction tile). Evaluated on **`PHerc1447 w058`** — a scroll **never seen** during `Reader-V3` training, strictly `3DINK_PRIZE_ALLOWED == True` (`z ∈ [13520, 14288]`), containing bold verified ancient Greek letters (`258,858` common valid pixels = `98.75%`). Reference ink map is generated by running the exact same `Reader-V3` model on the official S3 published `w058` 17-layer surface volume (`benchmarks/ink_proof_report.json`).

| Surface + 17-Layer Slab Method | Pearson `r` vs Ref ↑ | Stroke **CNR** ↑ | **ROC-AUC** ↑ | Top-15% **Dice** ↑ | False-Ink BG ↓ | Bleed Fraction ↓ | Surf Dist Med (`vx`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Upstream `HerculeX` (C11, Fixed 17-layer) | −0.0053 | 0.119 | 0.6995 | 0.0874 | 3.17% | 18.03% | 3.390 |
| HoloLock Stitched (Fixed 17-layer Ablation) | 0.2851 | 0.658 | 0.7087 | 0.3908 | 0.84% | 7.61% | 3.968 |
| **HoloLock Stitched (Voronoi-Clamped)** | **+0.4007** | **1.330** | **0.7595** | **0.4169** | **0.01%** | **0.00%** | 3.968 |

> **Causal note**: Visual inspection ([`docs/figures_v2/ink_proof_pherc1447_w058.png`](docs/figures_v2/ink_proof_pherc1447_w058.png)) shows that both `m7`-derived traces carry a `~3.4–4.0 vx` medial-to-recto offset relative to `w058`'s human-tuned recto face, softening fine stroke edges compared to the published reference. Even with that offset, adaptive Voronoi clamping eliminates `100%` of cross-wrap bleed (`18.03%` → `0.00%`), reduces false-ink background firing by `317×` (`3.17%` → `0.01%`), raises stroke CNR by `11.2×` (`0.119` → `1.330`), and improves `ROC-AUC` by `+0.060` (`0.6995` → `0.7595`).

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
