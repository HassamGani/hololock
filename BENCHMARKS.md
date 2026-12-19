# HoloLock Multi-Scroll Benchmarks

The four cached S3 crops contain **110 ATLAS-15k patches** with **1,214,903 nodes**. The evaluator groups them into 91 wraps. All methods use the same 384 × 384 × 192 volumes, umbilici, 6-voxel cells, 9.8-voxel link radius and 3-voxel mesh step. The same geometry and weights apply across scrolls. These are development crops used to compare changes. Generalization to unseen scrolls remains unmeasured.

## 1. Benchmark Regions (`384 × 384 × 192` voxels, streamed on-demand from S3)

| Scroll | Scan Resolution | Energy | Crop Centre `(x, y, z)` | Radius from Umbilicus | Regime | ATLAS-15k Patches → Wraps | GT Nodes | Median / Min Wrap Gap |
|---|---:|---:|---|---:|---|---:|---:|---:|
| `PHerc0125` | 9.362 µm | 113 keV | `(4306, 3756, 7001)` | ≈ 586 vx | Tight inner curvature, severe fused `m7` Y-junction blobs | 23 → 20 | 220,582 | 18.5 / 3.7 vx |
| `PHerc0800` | 8.640 µm | 116 keV | `(3843, 6310, 14028)` | ≈ 997 vx | Ultra-tight mid wraps, finer scan, severe central merger cluster | 26 → 26 | 321,064 | 7.6 / 0.3 vx |
| `PHerc1203` | 9.362 µm | 113 keV | `(3281, 3597, 9880)` | ≈ 455 vx | Ultra-tight inner core with sharp hairpin fold | 24 → 24 | 254,637 | 9.1 / 1.3 vx |
| `PHerc0358` | 9.362 µm | 113 keV | `(1859, 2482, 4106)` | ≈ 2,368 vx | Outer S-curved wraps with delamination gap & pinch-points | 37 → 21 | 418,620 | 13.6 / 0.1 vx |

> All four public `surface-m7-L0-th0.2.zarr` volumes are strictly binary `{0, 255}`. Against `ATLAS-15k` recto ground truth, `35.4%–48.7%` of GT nodes fall outside the binary `m7` mask, while CT intensity on GT nodes is elevated by `+8` (`PHerc0125`) to `+40` (`PHerc0358`) intensity units above the volume median.

## 2. Four-scroll means

Phase 1 comes from `5249bef:benchmarks/results.json`. The [new measurements](benchmarks/results.json) contain 40 complete runs. Both [baseline implementations](baselines/) and the [evaluator](src/eval/metrics.py) are unchanged. The baselines also use the faster shared kernels. Their accuracy metrics match the original values at the precision shown.

Each row averages four per-crop scores. Median distance and recall use ground-truth points sampled with the evaluator's deterministic stride and the nearest predicted grid vertex. Sheet jump counts minority GT wrap matches within 4 voxels on assigned surfels. Duplicate wrap counts sampled surfels that meet another part of the same sheet along the normal. Jump-free area credits sheets with at least 90% matched purity. The bleed metric counts slab offsets beyond half the estimated neighboring distance. It measures sampled geometry.

| Method | Median vx | µm | R@2 | R@4 | sJump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · GrowPatch | 6.221 | 56.54 | 15.54% | 37.47% | 54.68% | 72.45% | 0.000% | 0.301 | 0.044 | 10.94% | 0.2939 | 0.60% | 2.033 |
| B · HerculeX-style | 6.164 | 56.25 | 19.81% | 42.37% | 44.59% | 62.47% | 0.074% | 0.329 | 0.045 | 16.61% | 0.3151 | 1.17% | 2.273 |
| Phase 1 | 2.076 | 18.95 | 51.74% | 78.99% | 4.12% | 12.35% | 0.000% | 0.896 | 0.076 | 84.28% | 0.3650 | 0.00% | 31.253 |
| **HoloLock 0.2** | 1.776 | 16.24 | 62.68% | 84.54% | 2.13% | 0.06% | 0.000% | 1.009 | 0.068 | 92.96% | 0.3671 | 0.00% | 6.532 |

Baseline A contains no ray edges. Its zero holonomy rate is trivial. HoloLock also checks every retained edge against its solved integer winding before evaluation. All 1,043,133 edge differences matched across the four full runs.

## 3. Stage timings on M4 Max

Times cover a single processing pass per configuration. Full HoloLock includes writing the 40 largest meshes per crop. Baselines and ablations run in memory. Evaluation and loading input files sit outside the timer. CPU kernels use up to four workers and the runner limits BLAS to one thread. The native run used macOS arm64, Apple Clang 21, Python 3.13.15, NumPy 2.5.5 and SciPy 1.18.1.

| Stage | Phase 1 mean (s) | Native mean (s) | Speedup |
|---|---:|---:|---:|
| Crests and tensors | 8.792 | 3.329 | 2.64× |
| Graph and winding | 18.393 | 1.011 | 18.19× |
| Coupled mesh | 2.938 | 1.594 | 1.84× |
| Rendering | 0.988 | 0.410 | 2.41× |
| Export and overhead | 0.142 | 0.188 | — |
| End to end | 31.253 | 6.532 | 4.78× |

A separate instrumented replay of Phase 1 located the largest costs in neck decoupling (8.39 s mean), graph construction (5.76 s), Hodge solve (2.00 s) and repeated short-cycle enumeration (1.36 s). The new code indexes outward collisions once and reuses them after cuts, enumerates cycles once, and lets conjugate gradients converge before resorting to sparse factorization. The replay timings are independent of the archived wall times.

## 4. Individual crops

### PHerc0125

| Method | Median vx | µm | R@2 | R@4 | sJump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · GrowPatch | 7.743 | 72.49 | 2.81% | 17.14% | 80.01% | 98.91% | 0.000% | 0.000 | 0.000 | 4.03% | 0.2358 | 0.19% | 1.962 |
| B · HerculeX-style | 8.538 | 79.94 | 5.62% | 21.26% | 66.31% | 88.14% | 0.094% | 0.029 | 0.029 | 15.60% | 0.2894 | 0.27% | 2.676 |
| Phase 1 | 2.162 | 20.24 | 45.59% | 75.90% | 4.61% | 23.36% | 0.000% | 0.964 | 0.086 | 82.35% | 0.3249 | 0.00% | 36.973 |
| **HoloLock 0.2** | 1.873 | 17.53 | 54.77% | 83.39% | 4.18% | 0.08% | 0.000% | 0.997 | 0.069 | 92.91% | 0.3216 | 0.00% | 6.678 |

### PHerc0800

| Method | Median vx | µm | R@2 | R@4 | sJump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · GrowPatch | 9.375 | 81.00 | 1.90% | 10.73% | 89.08% | 93.56% | 0.000% | 0.025 | 0.013 | 8.90% | 0.2396 | 1.98% | 2.032 |
| B · HerculeX-style | 8.028 | 69.36 | 4.78% | 19.29% | 68.20% | 80.04% | 0.088% | 0.045 | 0.012 | 11.56% | 0.2434 | 4.19% | 2.510 |
| Phase 1 | 2.683 | 23.18 | 37.49% | 63.87% | 8.74% | 17.53% | 0.000% | 0.699 | 0.070 | 80.83% | 0.3499 | 0.00% | 31.489 |
| **HoloLock 0.2** | 2.162 | 18.68 | 45.95% | 71.61% | 4.08% | 0.14% | 0.000% | 0.921 | 0.058 | 93.61% | 0.3513 | 0.00% | 7.974 |

### PHerc1203

| Method | Median vx | µm | R@2 | R@4 | sJump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · GrowPatch | 2.355 | 22.05 | 38.35% | 80.81% | 8.51% | 26.96% | 0.000% | 0.817 | 0.090 | 16.64% | 0.3751 | 0.08% | 2.093 |
| B · HerculeX-style | 2.034 | 19.04 | 48.64% | 88.96% | 3.32% | 11.77% | 0.019% | 0.892 | 0.071 | 21.33% | 0.3942 | 0.07% | 2.069 |
| Phase 1 | 1.710 | 16.01 | 63.60% | 91.23% | 2.78% | 0.65% | 0.000% | 0.908 | 0.068 | 88.31% | 0.4122 | 0.00% | 28.929 |
| **HoloLock 0.2** | 1.523 | 14.26 | 75.87% | 93.06% | 0.02% | 0.00% | 0.000% | 1.041 | 0.071 | 94.72% | 0.4209 | 0.00% | 5.945 |

### PHerc0358

| Method | Median vx | µm | R@2 | R@4 | sJump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · GrowPatch | 5.409 | 50.64 | 19.09% | 41.22% | 41.14% | 70.36% | 0.000% | 0.361 | 0.071 | 14.20% | 0.3249 | 0.14% | 2.045 |
| B · HerculeX-style | 6.054 | 56.68 | 20.21% | 39.97% | 40.54% | 69.91% | 0.095% | 0.350 | 0.069 | 17.95% | 0.3335 | 0.16% | 1.836 |
| Phase 1 | 1.748 | 16.36 | 60.29% | 84.97% | 0.37% | 7.86% | 0.000% | 1.013 | 0.081 | 85.61% | 0.3729 | 0.00% | 27.623 |
| **HoloLock 0.2** | 1.547 | 14.48 | 74.14% | 90.12% | 0.24% | 0.02% | 0.000% | 1.078 | 0.076 | 90.59% | 0.3748 | 0.00% | 5.533 |

### Residual errors and continuity

In Phase 1 the winding pass could reconnect a cut neck when both endpoints received the same winding. The replay found this on 1,381 of 1,709 cut edges on PHerc0125 and 784 of 971 on PHerc0800. The new chart partition grows along uncut links in descending confidence, rejects conflicting layers, and bounds the dispersion of the outward normals. PHerc0125 still has some long, locally planar regions that match multiple GT wraps. PHerc0800 has tighter spacing and more ambiguous junctions. Both remain above 4% sheet jump individually.

The partition trades some continuity for separation. Mean chart count rose from 81.75 to 135.25, active surfels fell from 54,187 to 53,232 and the largest jump-free sheet averaged 0.068 cm², down from 0.076 cm². Total jump-free area rose from 0.896 to 1.009 cm². The reverse median distance from predictions to annotated GT in the inner box increased from 5.10 to 5.35 voxels. GT covers only part of the volume.

## 5. Ablations

| Configuration | Median vx | µm | R@2 | R@4 | sJump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | 1.776 | 16.24 | 62.68% | 84.54% | 2.13% | 0.06% | 0.000% | 1.009 | 0.068 | 92.96% | 0.3671 | 0.00% | 6.532 |
| No chart partition | 1.856 | 16.96 | 59.69% | 82.26% | 4.12% | 12.37% | 0.000% | 0.966 | 0.079 | 87.81% | 0.3690 | 0.00% | 6.382 |
| No CT peak refinement | 1.905 | 17.42 | 55.87% | 83.86% | 2.13% | 0.06% | 0.000% | 1.002 | 0.068 | 93.04% | 0.3684 | 0.00% | 6.898 |
| No CT enhancement or refinement | 2.010 | 18.39 | 51.97% | 83.92% | 1.99% | 0.07% | 0.000% | 1.013 | 0.067 | 92.71% | 0.3706 | 0.00% | 4.648 |
| No Hodge, cycle or neck cuts and no chart partition | 6.070 | 55.26 | 31.06% | 45.56% | 45.59% | 62.32% | 0.000% | 0.377 | 0.046 | 68.18% | 0.3291 | 0.00% | 4.036 |
| No junction gate | 1.771 | 16.19 | 62.80% | 84.58% | 2.07% | 0.08% | 0.000% | 1.039 | 0.068 | 93.06% | 0.3665 | 0.00% | 6.173 |
| No coupled mesh refinement | 2.412 | 22.01 | 41.70% | 76.38% | 2.13% | 0.06% | 0.000% | 0.842 | 0.063 | 17.71% | 0.3430 | 0.00% | 5.128 |
| Fixed slab | 1.776 | 16.24 | 62.68% | 84.54% | 2.13% | 0.06% | 0.000% | 1.009 | 0.068 | 92.96% | 0.3678 | 2.89% | 6.653 |

- Chart partitioning reduced same-wrap violations from 12.37% to 0.06%. The result is sensitive to fragmentation because the metric operates within each sheet ID.
- Adding CT intensity to the normal profile increased R@2 from 55.87% to 62.68%. Removing the junction gate gave slightly higher recall and total jump-free area with a higher duplicate-wrap rate.
- The coupled mesh ablation disables tangent correction, wider interpolation support, gap filling, crest attraction, inter-sheet barriers and edge relaxation together. The fixed slab uses identical meshes and the same bleed evaluator.

## 6. Export audit

The installed CLI read back all 160 directories. Independent checks confirmed finite float32 coordinates, valid Z > 0, all invalid XYZ values equal to −1, reciprocal scale [1/3, 1/3], integer winding values and matching metadata. All contained valid quads. The metrics above use **all** generated grids. The export cap is 40 per scroll.

| Scroll | Valid meshes | Valid vertices | Minimum global Z |
|---|---:|---:|---:|
| PHerc0125 | 40/40 | 193,462 | 6906.0 |
| PHerc0800 | 40/40 | 162,425 | 13933.0 |
| PHerc1203 | 40/40 | 196,669 | 9785.0 |
| PHerc0358 | 40/40 | 209,288 | 4011.0 |
