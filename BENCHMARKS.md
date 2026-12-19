# HoloLock benchmarks

The four development crops contain 110 ATLAS-15k patches, 1,214,903 nodes and 91 evaluator-defined wraps. All use 384 × 384 × 192 voxels, 6-voxel cells and a 9.8-voxel graph radius. One parameter set applies to all scrolls. The held-out evaluation below uses two additional scans.

## 1. Benchmark Regions (`384 × 384 × 192` voxels, streamed on-demand from S3)

| Scroll | Scan Resolution | Energy | Crop Centre `(x, y, z)` | Radius from Umbilicus | Regime | ATLAS-15k Patches → Wraps | GT Nodes | Median / Min Wrap Gap |
|---|---:|---:|---|---:|---|---:|---:|---:|
| `PHerc0125` | 9.362 µm | 113 keV | `(4306, 3756, 7001)` | ≈ 586 vx | Tight inner curvature, severe fused `m7` Y-junction blobs | 23 → 20 | 220,582 | 18.5 / 3.7 vx |
| `PHerc0800` | 8.640 µm | 116 keV | `(3843, 6310, 14028)` | ≈ 997 vx | Ultra-tight mid wraps, finer scan, severe central merger cluster | 26 → 26 | 321,064 | 7.6 / 0.3 vx |
| `PHerc1203` | 9.362 µm | 113 keV | `(3281, 3597, 9880)` | ≈ 455 vx | Ultra-tight inner core with sharp hairpin fold | 24 → 24 | 254,637 | 9.1 / 1.3 vx |
| `PHerc0358` | 9.362 µm | 113 keV | `(1859, 2482, 4106)` | ≈ 2,368 vx | Outer S-curved wraps with delamination gap & pinch-points | 37 → 21 | 418,620 | 13.6 / 0.1 vx |

> All four public `surface-m7-L0-th0.2.zarr` volumes are strictly binary `{0, 255}`. Against `ATLAS-15k` recto ground truth, `35.4%–48.7%` of GT nodes fall outside the binary `m7` mask, while CT intensity on GT nodes is elevated by `+8` (`PHerc0125`) to `+40` (`PHerc0358`) intensity units above the volume median.

## 2. Four-scroll means

The [56 new measurements](benchmarks/results.json) cover the full pipeline, both baselines and eleven ablations. The [evaluator](src/eval/metrics.py) and [baseline implementations](baselines/) are unchanged since 5249bef. All eight new baseline rows reproduce the previous non-timing scores exactly. The three historical HoloLock rows use the JSON archived in the named commits. Means weight each crop equally. The first two HoloLock versions and the baselines used 3-voxel grids. Wave B (54ddc82) and Wave C use 2.5 voxels.

| Method | Pieces | Active | Median vx | R@2 | R@4 | sJump | Grid jump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · GrowPatch | 42.75 | 97,198 | 6.221 | 15.54% | 37.47% | 54.684% | 29.25% | 72.447% | 0.000% | 0.3008 | 0.0436 | 10.94% | 0.2939 | 0.60% | 2.555 |
| B · HerculeX-style | 53.50 | 61,589 | 6.164 | 19.81% | 42.37% | 44.591% | 20.27% | 62.468% | 0.074% | 0.3290 | 0.0452 | 16.61% | 0.3151 | 1.17% | 2.170 |
| 5249bef | 81.75 | 54,187 | 2.076 | 51.74% | 78.99% | 4.123% | 3.76% | 12.350% | 0.000% | 0.8962 | 0.0763 | 84.28% | 0.3650 | 0.00% | 31.253 |
| b4c006c | 135.25 | 53,232 | 1.776 | 62.68% | 84.54% | 2.130% | 2.41% | 0.060% | 0.000% | 1.0093 | 0.0684 | 92.96% | 0.3671 | 0.00% | 6.532 |
| 54ddc82 | 54.50 | 48,442 | 1.722 | 65.36% | 80.74% | 0.998% | 1.30% | 0.024% | 0.000% | 0.9567 | 0.0680 | 97.75% | 0.3863 | 0.00% | 5.559 |
| Wave C | 186.50 | 52,649 | 1.528 | 68.82% | 85.65% | 0.908% | 1.62% | 0.023% | 0.000% | 1.0508 | 0.0683 | 98.03% | 0.3838 | 0.00% | 7.462 |

**Coverage and fragmentation.** PHerc0800 R@4 went from 71.61% at b4c006c to 59.69% at 54ddc82 and 73.94% in Wave C. Assigned surfels on that crop rose from 35,483 to 44,990. Across the four crops the median distance from GT to the nearest assigned surfel averaged 3.440 voxels, compared with 3.680 in Wave B. The mean number of pieces grew from 54.50 to 186.50. Average largest jump-free area changed from 0.0680 to 0.0683 cm². The smaller fragments matter when choosing a mesh to continue manually.

**Reading the scores.** Pieces count grids with valid quads. Active counts assigned surfels. Distance and recall use nearest grid vertices. sJump counts minority wrap matches within four voxels on each chart. Charts below eight matches contribute only to the denominator. Grid jump uses grid vertices. dupW measures radial contacts within a chart. JF sums the quad areas of charts with at least eight matches and at least 90% matched purity. This sum can include overlapping chart margins. Max JF is the largest qualifying chart. Iso10 measures edges within 10% of target length. Bleed measures geometric slab overrun.

The runner checked all 1,005,920 retained winding differences on the four full runs and tested every full mesh mask for four-neighbor connectivity. Baseline A has no ray links and therefore reports zero holonomy automatically.

## 3. Chart continuation

The solver splits weak links and tests candidate seams against the CT ridge, fiber directions, winding, prior cuts and layer collisions. A chart with mean junction risk above 0.04 and normal coherence below 0.99 now seeds local 32-surfel cores. The development crops informed these thresholds. No scroll identity or GT labels enter tracing.

1. Keep connected remnants of the original uncut graph as independent charts if they contain at least 16 surfels. Apply the planarity floor to every chart. Its default is now 8, half of the minimum chart size, capped at floor(N/256). Wave B used 144.
2. Group the remaining orphans using original uncut sheet links with equal integer winding, strength ≥ 0.08, normal cosine ≥ 0.97 and midpoint plane offset ≤ min(1.2 voxels, 16% of link length). Accept a group only when every eligible boundary link leads to the same chart. Test the proposed assignments together against previously cut pairs and layer collisions within 28 voxels. Reject conflicting groups together. Accepted groups cannot seed another round of assignments.
3. Extend the UV search by up to eight grid cells, bounded by 20 voxels. New margins require a connected path from the original footprint. Each candidate needs surface evidence above 0.18 and a CT peak within one voxel that exceeds the mean of the two shoulders at ±3 voxels. The existing hole fill, crop clipping and elastic optimization follow. These local tests do not certify global mesh non-intersection.

| Scroll | Original charts | Seam pairs | Independent remnant surfels | Below floor | Reattached surfels | Final pieces |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0125 | 149 | 3 | 1,918 | 0 | 238 | 230 |
| PHerc0800 | 237 | 16 | 5,400 | 0 | 523 | 359 |
| PHerc1203 | 61 | 1 | 205 | 0 | 47 | 62 |
| PHerc0358 | 94 | 4 | 372 | 0 | 79 | 95 |

### What happened to the original label crossings?

Run `python benchmarks/audit_jumps.py --output-dir /tmp/hololock-jumps` to replay the b4c006c partition and classify each original crossing by its final endpoints. Two endpoints form a crossing if they belong to one original chart and their nearest matched GT labels differ. The table counts endpoint assignments, so a same-chart pair can still have a cut direct edge. Wave B exclusions come from the previous audit at 54ddc82 recorded in Git.

| Scroll | Original crossings | Wave B excluded | Wave C same | Wave C split | Wave C excluded | Wave C minority / matched |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0125 | 214 | 0 | 201 | 12 | 1 | 345 / 19,829 |
| PHerc0800 | 59 | 47 | 57 | 1 | 1 | 353 / 21,652 |
| PHerc1203 | 1 | 0 | 1 | 0 | 0 | 5 / 27,357 |
| PHerc0358 | 42 | 0 | 42 | 0 | 0 | 68 / 28,134 |

Replaying both versions on PHerc0800 showed that 46 of the 47 previously excluded pairs recovered both endpoints in a common chart. Of the 12 pairs already assigned in Wave B, 11 stayed together and one split. The one excluded pair has normal cosine 0.904 and midpoint offset 1.213 voxels. Its direct link fails the attachment gate.

PHerc0800 has 56 retained crossing links. Wave B counted 350 minority matches among 18,357. Wave C adds 3,295 matches and three minority matches. The rate falls as the denominator grows. Grid jump on this crop rose from 2.87% to 4.05%. The benchmark cannot establish that the 57 same-chart crossings follow the correct physical sheet. On PHerc0125, 207 of 214 original crossings connected labels 2 and 12, with median crossing normal cosine 0.999 across the crop.

## 4. Individual development crops

### PHerc0125

| Method | Pieces | Active | Median vx | R@2 | R@4 | sJump | Grid jump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · GrowPatch | 14 | 101,209 | 7.743 | 2.81% | 17.14% | 80.008% | 58.11% | 98.909% | 0.000% | 0.0003 | 0.0002 | 4.03% | 0.2358 | 0.19% | 2.746 |
| B · HerculeX-style | 17 | 64,765 | 8.538 | 5.62% | 21.26% | 66.307% | 35.56% | 88.142% | 0.094% | 0.0291 | 0.0291 | 15.60% | 0.2894 | 0.27% | 2.374 |
| 5249bef | 48 | 56,356 | 2.162 | 45.59% | 75.90% | 4.605% | 4.35% | 23.359% | 0.000% | 0.9644 | 0.0864 | 82.35% | 0.3249 | 0.00% | 36.973 |
| b4c006c | 149 | 55,236 | 1.873 | 54.77% | 83.39% | 4.179% | 4.30% | 0.080% | 0.000% | 0.9970 | 0.0689 | 92.91% | 0.3216 | 0.00% | 6.678 |
| 54ddc82 | 65 | 50,068 | 1.670 | 59.34% | 81.36% | 1.823% | 2.09% | 0.056% | 0.000% | 0.9399 | 0.0668 | 97.76% | 0.3336 | 0.00% | 7.218 |
| Wave C | 230 | 54,605 | 1.600 | 62.21% | 84.68% | 1.740% | 2.21% | 0.044% | 0.000% | 1.0289 | 0.0673 | 98.39% | 0.3322 | 0.00% | 8.451 |

### PHerc0800

| Method | Pieces | Active | Median vx | R@2 | R@4 | sJump | Grid jump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · GrowPatch | 85 | 97,952 | 9.375 | 1.90% | 10.73% | 89.078% | 47.90% | 93.556% | 0.000% | 0.0255 | 0.0134 | 8.90% | 0.2396 | 1.98% | 2.338 |
| B · HerculeX-style | 126 | 55,623 | 8.028 | 4.78% | 19.29% | 68.198% | 37.12% | 80.045% | 0.088% | 0.0446 | 0.0121 | 11.56% | 0.2434 | 4.19% | 2.038 |
| 5249bef | 177 | 48,663 | 2.683 | 37.49% | 63.87% | 8.735% | 7.93% | 17.532% | 0.000% | 0.6992 | 0.0700 | 80.83% | 0.3499 | 0.00% | 31.489 |
| b4c006c | 237 | 46,468 | 2.162 | 45.95% | 71.61% | 4.080% | 5.14% | 0.142% | 0.000% | 0.9212 | 0.0583 | 93.61% | 0.3513 | 0.00% | 7.974 |
| 54ddc82 | 57 | 35,483 | 2.588 | 42.50% | 59.69% | 1.907% | 2.87% | 0.028% | 0.000% | 0.8188 | 0.0590 | 97.89% | 0.3918 | 0.00% | 4.790 |
| Wave C | 359 | 44,990 | 1.897 | 52.08% | 73.94% | 1.630% | 4.05% | 0.033% | 0.000% | 1.0512 | 0.0592 | 98.29% | 0.3856 | 0.00% | 9.562 |

### PHerc1203

| Method | Pieces | Active | Median vx | R@2 | R@4 | sJump | Grid jump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · GrowPatch | 42 | 89,248 | 2.355 | 38.35% | 80.81% | 8.510% | 4.36% | 26.957% | 0.000% | 0.8165 | 0.0900 | 16.64% | 0.3751 | 0.08% | 3.173 |
| B · HerculeX-style | 44 | 59,494 | 2.034 | 48.64% | 88.96% | 3.322% | 2.45% | 11.772% | 0.019% | 0.8923 | 0.0707 | 21.33% | 0.3942 | 0.07% | 2.283 |
| 5249bef | 51 | 51,456 | 1.710 | 63.60% | 91.23% | 2.785% | 2.41% | 0.645% | 0.000% | 0.9082 | 0.0678 | 88.31% | 0.4122 | 0.00% | 28.929 |
| b4c006c | 61 | 51,338 | 1.523 | 75.87% | 93.06% | 0.018% | 0.03% | 0.000% | 0.000% | 1.0411 | 0.0705 | 94.72% | 0.4209 | 0.00% | 5.945 |
| 54ddc82 | 40 | 50,164 | 1.311 | 80.53% | 92.02% | 0.018% | 0.04% | 0.000% | 0.000% | 1.0199 | 0.0701 | 99.05% | 0.4323 | 0.00% | 4.606 |
| Wave C | 62 | 51,207 | 1.308 | 81.21% | 93.11% | 0.018% | 0.04% | 0.000% | 0.000% | 1.0315 | 0.0701 | 99.02% | 0.4314 | 0.00% | 6.089 |

### PHerc0358

| Method | Pieces | Active | Median vx | R@2 | R@4 | sJump | Grid jump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · GrowPatch | 30 | 100,385 | 5.409 | 19.09% | 41.22% | 41.142% | 6.64% | 70.364% | 0.000% | 0.3608 | 0.0706 | 14.20% | 0.3249 | 0.14% | 1.962 |
| B · HerculeX-style | 27 | 66,474 | 6.054 | 20.21% | 39.97% | 40.537% | 5.95% | 69.914% | 0.095% | 0.3502 | 0.0688 | 17.95% | 0.3335 | 0.16% | 1.984 |
| 5249bef | 51 | 60,272 | 1.748 | 60.29% | 84.97% | 0.368% | 0.35% | 7.864% | 0.000% | 1.0133 | 0.0810 | 85.61% | 0.3729 | 0.00% | 27.623 |
| b4c006c | 94 | 59,885 | 1.547 | 74.14% | 90.12% | 0.242% | 0.17% | 0.020% | 0.000% | 1.0779 | 0.0759 | 90.59% | 0.3748 | 0.00% | 5.533 |
| 54ddc82 | 56 | 58,051 | 1.318 | 79.08% | 89.91% | 0.245% | 0.19% | 0.014% | 0.000% | 1.0484 | 0.0763 | 96.30% | 0.3875 | 0.00% | 5.624 |
| Wave C | 95 | 59,793 | 1.308 | 79.76% | 90.89% | 0.242% | 0.17% | 0.013% | 0.000% | 1.0916 | 0.0765 | 96.43% | 0.3859 | 0.00% | 5.747 |

## 5. Ablation means

| Method | Pieces | Active | Median vx | R@2 | R@4 | sJump | Grid jump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | 186.50 | 52,649 | 1.528 | 68.82% | 85.65% | 0.908% | 1.62% | 0.023% | 0.000% | 1.0508 | 0.0683 | 98.03% | 0.3838 | 0.00% | 7.462 |
| No stitching | 189 | 52,647 | 1.529 | 68.84% | 85.64% | 0.906% | 1.61% | 0.026% | 0.000% | 1.0509 | 0.0682 | 98.11% | 0.3836 | 0.00% | 7.197 |
| No precision cuts or continuation | 133.25 | 53,232 | 1.538 | 68.67% | 85.79% | 2.130% | 2.70% | 0.060% | 0.000% | 1.0346 | 0.0683 | 97.45% | 0.3840 | 0.00% | 7.146 |
| No planarity floor | 186.50 | 52,649 | 1.528 | 68.82% | 85.65% | 0.908% | 1.62% | 0.023% | 0.000% | 1.0508 | 0.0683 | 98.03% | 0.3838 | 0.00% | 7.241 |
| 3-voxel grid | 186.50 | 52,649 | 1.714 | 64.98% | 85.30% | 0.908% | 1.61% | 0.023% | 0.000% | 1.0403 | 0.0680 | 98.26% | 0.3730 | 0.00% | 6.128 |
| No chart partition | 82 | 54,186 | 1.622 | 65.54% | 83.32% | 4.124% | 4.26% | 12.371% | 0.000% | 0.9623 | 0.0779 | 91.76% | 0.3823 | 0.00% | 6.014 |
| No mesh CT refinement | 186.50 | 52,649 | 1.759 | 59.75% | 83.59% | 0.908% | 1.14% | 0.023% | 0.000% | 0.9998 | 0.0681 | 94.73% | 0.3813 | 0.00% | 6.864 |
| No CT enhancement or refinement | 226 | 59,271 | 1.868 | 56.49% | 83.84% | 1.101% | 1.35% | 0.020% | 0.000% | 1.0077 | 0.0587 | 95.06% | 0.3799 | 0.00% | 5.988 |
| No Hodge, cycle, neck or chart cuts | 54.50 | 54,422 | 5.670 | 34.44% | 47.52% | 45.586% | 19.50% | 62.319% | 0.000% | 0.3783 | 0.0456 | 71.40% | 0.3579 | 0.00% | 4.467 |
| No junction gate | 140.50 | 53,056 | 1.532 | 68.78% | 85.86% | 1.544% | 2.09% | 0.052% | 0.000% | 1.0732 | 0.0669 | 97.68% | 0.3841 | 0.00% | 6.483 |
| No coupled mesh optimization | 186.50 | 52,649 | 2.310 | 45.80% | 76.66% | 0.908% | 0.98% | 0.023% | 0.000% | 0.8151 | 0.0608 | 16.41% | 0.3585 | 0.00% | 5.647 |
| Fixed slab | 186.50 | 52,649 | 1.528 | 68.82% | 85.65% | 0.908% | 1.62% | 0.023% | 0.000% | 1.0508 | 0.0683 | 98.03% | 0.3851 | 3.65% | 7.607 |

The precision ablation disables weak-link splitting, local core growth, angular cuts, independent remnant recovery and unique attachment together. Disabling the support floor leaves the 16-surfel minimum in place. CT refinement includes grid extension, clipping and normal-profile fitting. The CT enhancement ablation disables both stage-one CT boosting and mesh CT refinement. The seam test still uses CT. The coupled optimization ablation also removes tangent correction, gap filling, barrier forces and edge relaxation.

## 6. Timing and export checks

Full development timings include one complete trace and the 40 largest exports per crop. Baselines, ablations and held-out runs are in memory. Loading and evaluation are outside the timer. These are single wall-clock measurements under variable machine load. Wave C used macOS arm64, Python 3.13.15, NumPy 2.5.5, SciPy 1.18.1, pybind11 3.1.0 and tifffile 2026.12.12. The CPU kernels use up to four workers, with single-threaded BLAS.

| Mean seconds | 5249bef | b4c006c | 54ddc82 | Wave C |
|---|---:|---:|---:|---:|
| Crests | 8.792 | 3.329 | 2.469 | 3.030 |
| Graph and winding | 18.393 | 1.011 | 0.976 | 1.289 |
| Mesh | 2.938 | 1.594 | 1.538 | 2.223 |
| Rendering | 0.988 | 0.410 | 0.375 | 0.702 |
| End to end | 31.253 | 6.532 | 5.559 | 7.462 |

All 160 exported meshes passed the CLI audit. [Independent TIFF checks](benchmarks/audit_exports.py) verified finite float32 XYZ values, positive global Z, invalid triples of −1, valid quads, connected masks, winding channels, metadata bounds and scale [0.4, 0.4]. Metrics above include every generated grid.

In a separate PHerc0800 run, the installed 0.3.0 wheel produced 25,972 relative rays with 51,944 crossings using `--export-spiral`. All six array hashes matched the manifest. The [quickstart](examples/quickstart.md) describes the upstream reader check and its limits.

| Scroll | Valid meshes | Vertices | Quads | Minimum Z |
|---|---:|---:|---:|---:|
| PHerc0125 | 40/40 | 219,738 | 210,026 | 6905.0 |
| PHerc0800 | 40/40 | 170,038 | 161,371 | 13932.0 |
| PHerc1203 | 40/40 | 263,333 | 255,648 | 9784.0 |
| PHerc0358 | 40/40 | 280,916 | 271,419 | 4010.0 |

### Paired timing check

A [second pass](benchmarks/paired_timings.json) alternated which version ran first on successive crops. Each trace ran in a fresh Python process on the same machine. The four development crops included 40 exports each. The final two ran in memory. Every active count and grid count matched the corresponding scored run. Stage times are ordered by pipeline stage, from crest detection through rendering.

| Crop | Wave B (s) | Wave C (s) |
|---|---:|---:|
| PHerc0125 | 10.062 | 9.500 |
| PHerc0800 | 7.831 | 9.693 |
| PHerc1203 | 7.818 | 6.743 |
| PHerc0358 | 8.875 | 7.833 |
| PHerc0813 | 9.413 | 8.477 |
| PHerc0826 | 9.205 | 7.394 |

The paired development mean was 8.647 s for Wave B and 8.442 s for Wave C. The release missed the 6 s development target in both passes. PHerc0800 had the largest increase in mesh count, from 57 to 359, and slowed down in this comparison. The other five crops ran faster. These timings vary with system load and one pair per crop gives a limited estimate.

## 7. Held-out scrolls

The two additional scans use the same parameters as the development runs. The [selector](benchmarks/holdout.py) centers a crop on the allowed patch center enclosing the most allowed patch centers. Lexicographically greatest XYZ breaks ties. This favors well-annotated regions. These two crops were previously evaluated in Wave B. Their [measurements](benchmarks/holdout.json) remain separate from the four development means.

### PHerc0813 · (2922, 3001, 4890) · 17 wraps · 204,555 GT nodes

| Method | Pieces | Active | Median vx | R@2 | R@4 | sJump | Grid jump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| b4c006c | 107 | 62,032 | 1.680 | 63.77% | 86.32% | 1.084% | 1.23% | 0.032% | 0.000% | 1.2096 | 0.0845 | 93.41% | 0.3902 | 0.00% | 16.409 |
| Wave B | 55 | 59,246 | 1.502 | 66.81% | 85.15% | 1.113% | 1.45% | 0.014% | 0.000% | 1.1816 | 0.0830 | 99.05% | 0.4007 | 0.00% | 13.375 |
| Wave C | 109 | 61,878 | 1.490 | 67.89% | 86.96% | 1.085% | 1.56% | 0.016% | 0.000% | 1.2345 | 0.0830 | 98.99% | 0.3959 | 0.00% | 8.445 |

### PHerc0826 · (3680, 4074, 8210) · 11 wraps · 237,322 GT nodes

| Method | Pieces | Active | Median vx | R@2 | R@4 | sJump | Grid jump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| b4c006c | 112 | 55,835 | 1.599 | 69.89% | 91.72% | 0.269% | 0.51% | 0.029% | 0.000% | 0.6132 | 0.0672 | 94.44% | 0.3525 | 0.00% | 9.417 |
| Wave B | 45 | 51,777 | 1.396 | 74.22% | 91.13% | 0.273% | 0.61% | 0.015% | 0.000% | 0.5934 | 0.0668 | 98.79% | 0.3628 | 0.00% | 12.291 |
| Wave C | 117 | 55,628 | 1.385 | 75.01% | 92.08% | 0.269% | 0.65% | 0.029% | 0.000% | 0.6156 | 0.0668 | 98.77% | 0.3635 | 0.00% | 8.452 |

---

# Appendix: Real Upstream `adambetka2/HerculeX` 6-Scroll Head-to-Head, Multi-Slab Stitching & `Reader-V3` Ink Evaluation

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
