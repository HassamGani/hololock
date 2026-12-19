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

The [56 current measurements](benchmarks/results.json) use the original [evaluator](src/eval/metrics.py) and [baselines](baselines/). The two historical rows come from the corresponding commits’ `benchmarks/results.json`. Each metric is an unweighted mean over crops. The baselines and both historical runs use a 3-voxel mesh. Wave B defaults to 2.5 voxels. The 3-voxel control isolates the effect of sampling density.

| Method | Pieces | Active | Median vx | R@2 | R@4 | sJump | Grid jump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · GrowPatch | 42.75 | 97,198 | 6.221 | 15.54% | 37.47% | 54.68% | 29.25% | 72.447% | 0.000% | 0.3008 | 0.0436 | 10.94% | 0.2939 | 0.60% | 2.007 |
| B · HerculeX-style | 53.50 | 61,589 | 6.164 | 19.81% | 42.37% | 44.59% | 20.27% | 62.468% | 0.074% | 0.3290 | 0.0452 | 16.61% | 0.3151 | 1.17% | 1.880 |
| 5249bef | 81.75 | 54,187 | 2.076 | 51.74% | 78.99% | 4.12% | 3.76% | 12.350% | 0.000% | 0.8962 | 0.0763 | 84.28% | 0.3650 | 0.00% | 31.253 |
| b4c006c | 135.25 | 53,232 | 1.776 | 62.68% | 84.54% | 2.13% | 2.41% | 0.060% | 0.000% | 1.0093 | 0.0684 | 92.96% | 0.3671 | 0.00% | 6.532 |
| **Wave B** | 54.50 | 48,442 | 1.722 | 65.36% | 80.74% | 1.00% | 1.30% | 0.024% | 0.000% | 0.9567 | 0.0680 | 97.75% | 0.3863 | 0.00% | 5.559 |
| Wave B at 3 vx | 54.50 | 48,442 | 1.895 | 61.75% | 80.45% | 1.00% | 1.31% | 0.024% | 0.000% | 0.9491 | 0.0676 | 98.03% | 0.3762 | 0.00% | 5.397 |

Pieces count grids with valid quads. Active counts assigned surfels. Distance and recall use the nearest grid vertex to each sampled GT point. sJump counts minority GT wrap matches among assigned surfels within 4 voxels, with sheets below eight matches contributing only to the denominator. Grid jump uses mesh vertices. dupW tests same-sheet contacts along the normal. JF sums the areas of sheets with at least 90% matched purity. Max JF is the largest such sheet in each crop. Iso10 measures grid edges within 10% of nominal spacing. Bleed measures geometric slab overrun.

Every one of the 956,965 retained links in the full runs satisfied the integer winding difference. The runner also checked each full mesh mask for four-neighbor connectivity. Baseline A has no ray links, so its zero holonomy is automatic.

## 3. What changed

**Jump reduction and coverage.** Disabling the precision cuts raises sJump from 1.00% to 2.15%. Against `b4c006c`, the full pipeline lost 0.0526 cm² of mean jump-free area and 3.80 percentage points of R@4. PHerc0800 accounts for most of the R@4 loss, dropping from 71.61% to 59.69%. Its R@2 also fell from 45.95% to 42.50%. At matched 3-voxel spacing, average R@2 dropped from 62.68% to 61.75%. Denser sampling accounts for the improvement to 65.36%. The mean crop median distance from GT to the nearest assigned surfel, which is independent of mesh spacing, rose from 3.419 to 3.680 voxels.

**Fragmentation.** The solver accepted 24 seam pairs across four crops. Turning stitching off changed the final mean from 54.50 to 54.75 pieces and left Max JF unchanged to four decimal places. Most of the reduction came from discarding fragments. Removing the planarity floor retained 104.50 pieces, with 0.94% sJump, 66.76% R@2 and 0.9886 cm² of jump-free area. Use `--min-chart-support 0` for this higher-coverage setting.

### Where the residual jumps occurred

Run `python benchmarks/audit_jumps.py --output-dir /tmp/hololock-jumps` to replay the original partition and compare it with Wave B on the same graph. The CSVs identify individual links by surfel index, global XYZ, chart and evaluator wrap. A crossing link has two matched endpoints in the same chart with different nearest GT wraps. The sJump numerator instead counts minority matches across each chart. A region can contribute many minority matches even if no link directly crosses a label boundary.

Replaying `b4c006c` yielded 834 minority matches out of 19,956 on PHerc0125. Chart 0 contributed 387, chart 7 contributed 241 and chart 9 contributed 98. Among same-chart links with both endpoints matched, 214 of 77,142 crossed a GT label boundary. Of those, 207 joined evaluator labels 2 and 12. The median normal cosine across transitions was 0.999 and the median midpoint-plane offset was 0.24 voxels. The largest mixed region included spatially separated annotations with no direct label-crossing edge. This is weak evidence for a physical hairpin. The chart-level score also penalizes smooth continuations between distinct annotation IDs.

PHerc0800 had 905 minority matches out of 22,183. Charts 17, 13, 12 and 16 contributed 237, 170, 113 and 102. Only 59 of 75,690 matched links crossed a label boundary. Those links had a median normal cosine of 0.984, midpoint-plane offset of 0.80 voxels and junction risk of 0.088. The corresponding values on other matched links were 0.997, 0.32 and 0.016. The pattern supports extra caution at bent, fused contacts. GT labels enter evaluation only.

The original crossing links break down as follows. “Excluded” means at least one endpoint lost its assignment. “Split” means both remain assigned to different charts. “Same” refers to the final chart labels even if the graph link was removed.

| Scroll | Original crossings | Same | Split | Excluded | Wave B minority / matched |
|---|---:|---:|---:|---:|---:|
| PHerc0125 | 214 | 202 | 12 | 0 | 346 / 18,984 |
| PHerc0800 | 59 | 12 | 0 | 47 | 350 / 18,357 |
| PHerc1203 | 1 | 1 | 0 | 0 | 5 / 27,097 |
| PHerc0358 | 42 | 42 | 0 | 0 | 68 / 27,785 |

On PHerc0125 the median absolute fiber cosine was 0.975 on crossing links and 0.927 elsewhere. Splitting large mixed charts reduced the minority count while most direct crossings remained. On PHerc0800 the corresponding cosines were 0.874 and 0.944. The drop in direct crossings there came from excluding endpoints. This limits what the sJump improvement establishes about preserving both sides of a contact.

### Chart accounting

| Scroll | Original partition | Strong-link components | Accepted seam pairs | Before support filter | Excluded surfels | Fringe recovered | Final pieces |
|---|---:|---:|---:|---:|---:|---:|---:|
| PHerc0125 | 149 | 158 | 3 | 136 | 3951 | 452 | 65 |
| PHerc0800 | 237 | 314 | 16 | 135 | 4242 | 1049 | 57 |
| PHerc1203 | 61 | 66 | 1 | 60 | 1031 | 70 | 40 |
| PHerc0358 | 94 | 97 | 4 | 87 | 1597 | 80 | 56 |

The algorithm first splits weak links using normal curvature, displacement from the local tangent plane, junction risk and fiber disagreement. Each accepted seam requires two spatially separated links across the same winding, a gap of at most 18 voxels, consistent tangent frames, aligned fiber axes and a supported CT ridge. Layer collisions within 28 voxels and prior cut pairs propagate through every union. These are local checks on sampled surfels. They cannot certify the absence of all dense mesh intersections.

High-risk, variable-normal regions grow from coherent cores with bounded graph distance. A broad spread of azimuth triggers a separate chart split to limit distortion around the scroll axis. A chart needs at least 16 surfels and summed planarity of at least min(144, floor(N/256)), where N is the original surfel count. A final pass grows the fringe inside the original unstitched charts. The support filter and loss of uncertain regions account for much of the piece reduction. The seam count measures accepted pairs before the final cuts and filter.

For scale, a flat vertical page spanning the crop diagonal covers about 0.078 cm² at 8.640 µm or 0.091 cm² at 9.362 µm. Larger areas require additional tilt or folding. Max JF remained below 0.15 cm².

## 4. Individual development crops

### PHerc0125

| Method | Pieces | Active | Median vx | R@2 | R@4 | sJump | Grid jump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · GrowPatch | 14 | 101,209 | 7.743 | 2.81% | 17.14% | 80.01% | 58.11% | 98.909% | 0.000% | 0.0003 | 0.0002 | 4.03% | 0.2358 | 0.19% | 1.995 |
| B · HerculeX-style | 17 | 64,765 | 8.538 | 5.62% | 21.26% | 66.31% | 35.56% | 88.142% | 0.094% | 0.0291 | 0.0291 | 15.60% | 0.2894 | 0.27% | 1.971 |
| 5249bef | 48 | 56,356 | 2.162 | 45.59% | 75.90% | 4.61% | 4.35% | 23.359% | 0.000% | 0.9644 | 0.0864 | 82.35% | 0.3249 | 0.00% | 36.973 |
| b4c006c | 149 | 55,236 | 1.873 | 54.77% | 83.39% | 4.18% | 4.30% | 0.080% | 0.000% | 0.9970 | 0.0689 | 92.91% | 0.3216 | 0.00% | 6.678 |
| **Wave B** | 65 | 50,068 | 1.670 | 59.34% | 81.36% | 1.82% | 2.09% | 0.056% | 0.000% | 0.9399 | 0.0668 | 97.76% | 0.3336 | 0.00% | 7.218 |

### PHerc0800

| Method | Pieces | Active | Median vx | R@2 | R@4 | sJump | Grid jump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · GrowPatch | 85 | 97,952 | 9.375 | 1.90% | 10.73% | 89.08% | 47.90% | 93.556% | 0.000% | 0.0255 | 0.0134 | 8.90% | 0.2396 | 1.98% | 1.801 |
| B · HerculeX-style | 126 | 55,623 | 8.028 | 4.78% | 19.29% | 68.20% | 37.12% | 80.045% | 0.088% | 0.0446 | 0.0121 | 11.56% | 0.2434 | 4.19% | 1.913 |
| 5249bef | 177 | 48,663 | 2.683 | 37.49% | 63.87% | 8.74% | 7.93% | 17.532% | 0.000% | 0.6992 | 0.0700 | 80.83% | 0.3499 | 0.00% | 31.489 |
| b4c006c | 237 | 46,468 | 2.162 | 45.95% | 71.61% | 4.08% | 5.14% | 0.142% | 0.000% | 0.9212 | 0.0583 | 93.61% | 0.3513 | 0.00% | 7.974 |
| **Wave B** | 57 | 35,483 | 2.588 | 42.50% | 59.69% | 1.91% | 2.87% | 0.028% | 0.000% | 0.8188 | 0.0590 | 97.89% | 0.3918 | 0.00% | 4.790 |

### PHerc1203

| Method | Pieces | Active | Median vx | R@2 | R@4 | sJump | Grid jump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · GrowPatch | 42 | 89,248 | 2.355 | 38.35% | 80.81% | 8.51% | 4.36% | 26.957% | 0.000% | 0.8165 | 0.0900 | 16.64% | 0.3751 | 0.08% | 2.111 |
| B · HerculeX-style | 44 | 59,494 | 2.034 | 48.64% | 88.96% | 3.32% | 2.45% | 11.772% | 0.019% | 0.8923 | 0.0707 | 21.33% | 0.3942 | 0.07% | 1.671 |
| 5249bef | 51 | 51,456 | 1.710 | 63.60% | 91.23% | 2.78% | 2.41% | 0.645% | 0.000% | 0.9082 | 0.0678 | 88.31% | 0.4122 | 0.00% | 28.929 |
| b4c006c | 61 | 51,338 | 1.523 | 75.87% | 93.06% | 0.02% | 0.03% | 0.000% | 0.000% | 1.0411 | 0.0705 | 94.72% | 0.4209 | 0.00% | 5.945 |
| **Wave B** | 40 | 50,164 | 1.311 | 80.53% | 92.02% | 0.02% | 0.04% | 0.000% | 0.000% | 1.0199 | 0.0701 | 99.05% | 0.4323 | 0.00% | 4.606 |

### PHerc0358

| Method | Pieces | Active | Median vx | R@2 | R@4 | sJump | Grid jump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · GrowPatch | 30 | 100,385 | 5.409 | 19.09% | 41.22% | 41.14% | 6.64% | 70.364% | 0.000% | 0.3608 | 0.0706 | 14.20% | 0.3249 | 0.14% | 2.122 |
| B · HerculeX-style | 27 | 66,474 | 6.054 | 20.21% | 39.97% | 40.54% | 5.95% | 69.914% | 0.095% | 0.3502 | 0.0688 | 17.95% | 0.3335 | 0.16% | 1.966 |
| 5249bef | 51 | 60,272 | 1.748 | 60.29% | 84.97% | 0.37% | 0.35% | 7.864% | 0.000% | 1.0133 | 0.0810 | 85.61% | 0.3729 | 0.00% | 27.623 |
| b4c006c | 94 | 59,885 | 1.547 | 74.14% | 90.12% | 0.24% | 0.17% | 0.020% | 0.000% | 1.0779 | 0.0759 | 90.59% | 0.3748 | 0.00% | 5.533 |
| **Wave B** | 56 | 58,051 | 1.318 | 79.08% | 89.91% | 0.24% | 0.19% | 0.014% | 0.000% | 1.0484 | 0.0763 | 96.30% | 0.3875 | 0.00% | 5.624 |

## 5. Ablation means

| Method | Pieces | Active | Median vx | R@2 | R@4 | sJump | Grid jump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | 54.50 | 48,442 | 1.722 | 65.36% | 80.74% | 1.00% | 1.30% | 0.024% | 0.000% | 0.9567 | 0.0680 | 97.75% | 0.3863 | 0.00% | 5.559 |
| No stitching | 54.75 | 48,577 | 1.708 | 65.48% | 80.93% | 1.00% | 1.32% | 0.020% | 0.000% | 0.9608 | 0.0680 | 97.79% | 0.3862 | 0.00% | 5.268 |
| No precision cuts | 49.75 | 49,401 | 1.657 | 66.04% | 81.90% | 2.15% | 2.47% | 0.063% | 0.000% | 0.9643 | 0.0682 | 97.38% | 0.3858 | 0.00% | 5.851 |
| No planarity floor | 104.50 | 51,134 | 1.642 | 66.76% | 82.77% | 0.94% | 1.18% | 0.033% | 0.000% | 0.9886 | 0.0680 | 97.83% | 0.3811 | 0.00% | 6.055 |
| 3-voxel mesh | 54.50 | 48,442 | 1.895 | 61.75% | 80.45% | 1.00% | 1.31% | 0.024% | 0.000% | 0.9491 | 0.0676 | 98.03% | 0.3762 | 0.00% | 5.397 |
| No chart partition | 82.00 | 54,186 | 1.639 | 65.21% | 82.86% | 4.12% | 3.98% | 12.371% | 0.000% | 0.9532 | 0.0779 | 91.63% | 0.3761 | 0.00% | 6.194 |
| No mesh CT refinement | 54.50 | 48,442 | 1.923 | 57.47% | 79.81% | 1.00% | 1.18% | 0.024% | 0.000% | 0.9602 | 0.0681 | 94.36% | 0.3934 | 0.00% | 6.804 |
| No CT enhancement or mesh refinement | 62.50 | 54,914 | 1.999 | 54.33% | 80.36% | 1.41% | 1.66% | 0.034% | 0.000% | 0.9602 | 0.0670 | 94.14% | 0.3932 | 0.00% | 5.045 |
| No Hodge, cycle, neck or chart cuts | 54.50 | 54,422 | 5.835 | 33.96% | 46.74% | 45.59% | 19.68% | 62.319% | 0.000% | 0.3729 | 0.0454 | 70.23% | 0.3375 | 0.00% | 4.017 |
| No junction gate | 52.50 | 49,229 | 1.651 | 66.16% | 82.06% | 1.50% | 1.74% | 0.067% | 0.000% | 1.0046 | 0.0666 | 97.64% | 0.3860 | 0.00% | 5.570 |
| No coupled mesh optimization | 54.50 | 48,442 | 2.562 | 44.32% | 73.41% | 1.00% | 1.08% | 0.024% | 0.000% | 0.8112 | 0.0608 | 16.86% | 0.3682 | 0.00% | 4.623 |
| Fixed slab | 54.50 | 48,442 | 1.722 | 65.36% | 80.74% | 1.00% | 1.30% | 0.024% | 0.000% | 0.9567 | 0.0680 | 97.75% | 0.3871 | 1.20% | 5.922 |

The precision ablation disables weak-link splitting, local core growth, angular cuts and fringe recovery. The support ablation retains the original 16-surfel minimum. CT refinement includes supported gap extension, boundary clipping and normal-profile fitting. The CT enhancement ablation disables both the stage-one CT boost and mesh CT refinement. The seam test still uses CT. The coupled optimization ablation also removes tangent correction, hole filling, barrier forces and edge relaxation.

## 6. Timing and export checks

Wall times include one pipeline pass. Full development runs include the 40 largest exports per crop. Baselines, ablations and held-out runs are in memory. Data loading and scoring are outside the timer. Native kernels use at most four workers and BLAS uses one thread.

| Mean seconds | 5249bef | b4c006c | Wave B |
|---|---:|---:|---:|
| Crests | 8.792 | 3.329 | 2.469 |
| Graph and winding | 18.393 | 1.011 | 0.976 |
| Mesh | 2.938 | 1.594 | 1.538 |
| Rendering | 0.988 | 0.410 | 0.375 |
| End to end | 31.253 | 6.532 | 5.559 |

All 160 VC3D directories passed the CLI audit and independent checks for finite float32 XYZ, positive global Z, invalid triples of −1, valid quads, connected masks, matching winding channels, metadata bounds and scale [0.4, 0.4]. Metrics include every generated grid.

| Scroll | Valid meshes | Vertices | Minimum Z |
|---|---:|---:|---:|
| PHerc0125 | 40/40 | 248,010 | 6905.0 |
| PHerc0800 | 40/40 | 191,446 | 13932.0 |
| PHerc1203 | 40/40 | 262,005 | 9784.0 |
| PHerc0358 | 40/40 | 279,669 | 4010.0 |

## 7. Held-out scrolls

The geometry was fixed before fetching these two additional scans. Among the unused scrolls in the index, both had matching public masks and umbilicus files. For each scan, [the selector](benchmarks/holdout.py) centers a crop on the allowed patch center enclosing the most allowed patch centers. Lexicographically greatest XYZ breaks ties. Selection uses annotation density and therefore favors well-annotated regions. Two crops provide a limited check of transfer. [Held-out measurements](benchmarks/holdout.json) remain separate from the four development means.

R@2 improved on both crops at the new spacing. R@4 and jump-free area declined on both. The development-set reduction in sJump did not repeat here. Both timings exceeded eight seconds, including the previous version on the same crops. These are single runs under variable machine load.

### PHerc0813 · (2922, 3001, 4890) · 17 wraps · 204,555 GT nodes

| Method | Pieces | Active | Median vx | R@2 | R@4 | sJump | Grid jump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| b4c006c | 107 | 62,032 | 1.680 | 63.77% | 86.32% | 1.08% | 1.23% | 0.032% | 0.000% | 1.2096 | 0.0845 | 93.41% | 0.3902 | 0.00% | 16.409 |
| Wave B | 55 | 59,246 | 1.502 | 66.81% | 85.15% | 1.11% | 1.45% | 0.014% | 0.000% | 1.1816 | 0.0830 | 99.05% | 0.4007 | 0.00% | 13.375 |

### PHerc0826 · (3680, 4074, 8210) · 11 wraps · 237,322 GT nodes

| Method | Pieces | Active | Median vx | R@2 | R@4 | sJump | Grid jump | dupW | Holonomy | JF cm² | Max JF cm² | Iso10 | Fiber | Bleed | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| b4c006c | 112 | 55,835 | 1.599 | 69.89% | 91.72% | 0.27% | 0.51% | 0.029% | 0.000% | 0.6132 | 0.0672 | 94.44% | 0.3525 | 0.00% | 9.417 |
| Wave B | 45 | 51,777 | 1.396 | 74.22% | 91.13% | 0.27% | 0.61% | 0.015% | 0.000% | 0.5934 | 0.0668 | 98.79% | 0.3628 | 0.00% | 12.291 |
