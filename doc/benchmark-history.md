# NPA benchmarks and per-change tests

These measurements compare specific revisions. They are not cumulative speedups over upstream. For the historical upstream comparison, see [Performance](performance.md#full-solves-4-threads).

### Four-column QD backward substitution

For a transposed lower-triangular solve (`Rtrsv`) with unit vector stride
and size at least 64, the AVX2 kernel updates four independent column sums
at a time. Each sum visits the same terms in descending order as the scalar
loop. Dependencies within the four-column group and the diagonal divisions
remain scalar. The optimization does not change the QD precision or solver
tolerances. Smaller sizes, other strides and scalar builds keep the old path;
`SDPA_SIMD=0` also disables the new kernel.

We compared against `53bfab7` on the same prebuilt 763-variable NPA instance,
with four threads pinned to separate physical cores. Both machines used the
same two solver binaries, input and parameter file. After one warm-up pair,
we alternated run order for six measured pairs. The table shows median
solver-process wall time, excluding matrix construction.

| Machine | Baseline | Updated | Time saved | Paired wins |
|---|---:|---:|---:|---:|
| [Intel Core i9-13900K](../bench/repro/results/qd-backward-i9-13900k.tsv) | 14.998 s | 14.813 s | 1.23% | 6/6 |
| [WSL, i7-1065G7](../bench/repro/results/qd-backward-wsl.tsv) | 41.780 s | 38.240 s | 8.47% | 5/6 |

Every run reached `pdOPT` in 35 iterations with identical reported objectives,
feasibility errors and final-state digest (`21c5970a85b21214`). A separate
scalar-reference check matched bit for bit on 192 kernel cases. The WSL times
were more variable: the median *within-pair* saving was 6.90%. On a shorter
five-iteration WSL test the update won only 6 of 12 pairs. These measurements
support a gain on the full instance, not a speedup on every workload.

### Incremental QD gains on the i9-13900K

Compared with `fd67d41`, the solver groups independent F3 entries by sparse
length, packs Cholesky coefficients in the order used by each register tile,
and uses the QD SIMD subtraction kernel in unit-stride forward substitution.
Each output element retains its original quad-double operation order.

On the i9-13900K workstation (GCC 9.4, FMA build, one pinned thread per performance
core), we ran both binaries on the same prebuilt 763-variable NPA instance.
Wall times are medians of four alternating pairs after a warm-up pair.

| NPA run | Threads | Baseline | Updated | Time saved |
|---|---:|---:|---:|---:|
| 4 iterations | 1 | 5.490 s | 5.218 s | 5.0% |
| 4 iterations | 4 | 1.570 s | 1.491 s | 5.0% |
| Full solve, 35 iterations | 8 | 9.018 s | 8.611 s | 4.5% |

Both full solves reached `pdOPT` with `epsilonStar=1e-4` and
`epsilonDash=1e-12`, matching objectives, feasibility errors and final-state
digest `21c5970a85b21214`. The updated binary won all four pairs in each row.
The quick reproducibility battery also matched the published QD digests on
all five cases with the repository's standard parameter file.

### Partial row tiles in the Cholesky update

The tiled QD matrix update can now process its last few rows in the same
OpenMP loop as full tiles. It repeats a valid row in unused SIMD lanes and
writes back only real rows. Each result gets the original QD operations in
the original order. This does not depend on NPA coefficients. The new path
is selected for a non-nested, fixed-size OpenMP configuration requesting at
least four threads; smaller teams retain the original scalar remainder.

On the i9-13900K (GCC 9.4, FMA, pinned P-cores), the 763-variable NPA
instance gave the following median solver-process times vs. `3d399cd`.
Four alternating pairs followed a warm-up pair for the short runs; the
full solve used three measured pairs. Model generation was not timed.

| Run | Threads | Previous | Row-tail update | Change in time |
|---|---:|---:|---:|---:|
| 5 iterations | 1 | 6.732 s | 6.733 s | +0.01% |
| 5 iterations | 2 | 3.497 s | 3.499 s | +0.08% |
| 5 iterations | 4 | 1.892 s | 1.874 s | −0.97% |
| 5 iterations | 8 | 1.078 s | 1.058 s | −1.84% |
| Full solve | 8 | 8.611 s | 8.453 s | −1.84% |

Both binaries reached `pdOPT` in 35 iterations with the same objectives,
feasibility errors and final-state digest `21c5970a85b21214`. The update
won all three full-solve pairs. On theta3 at eight threads the five-iteration
run took 2.02% less time. These are hardware- and problem-specific gains;
the one- and two-thread timing differences do not establish a speedup.
See the [full timing table](../bench/repro/results/i9-13900k-row-tail.tsv) for controls
and paired wins.

On arch0 at eight threads, two small series initially had slower medians
(+0.78% over three pairs and +0.39% over ten). A separate
[80-pair retest](../bench/repro/results/i9-13900k-arch0-row-tail-pairs.tsv) used the
same binaries and five-iteration input, with run order randomized and
balanced within each of 20 blocks. The geometric mean change in paired wall
time was **−0.009%** (95% interval across blocks: **−0.085% to +0.067%**).
This is consistent with a negligible effect on that workload, not a guarantee
that every problem will run faster. The state matched in all 160 measured runs.

All ten reproducibility fixtures matched their reference digests. The kernel
regression compares all four QD components and column padding with the scalar
reference, including every row tail for both AVX2 and AVX-512. AVX-512
correctness was checked separately from the i9-13900K timing runs.
