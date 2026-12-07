# Performance

All timings below come from one machine: an Intel Core i7-1065G7 laptop (4 cores / 8 threads,
AVX-512), Ubuntu under WSL2, GCC 9.4, QD 2.3.22 from Ubuntu's `libqd-dev`, measured on
2026-12-03. Every solver was built from source with its own default recipe. The problems are
SDPLIB instances, bundled in [`SDPLIB/data/`](../SDPLIB/data/), solved with the bundled
[`param.sdpa`](../param.sdpa). Raw rows, with every run, are in
[`bench/repro/results/`](../bench/repro/results/), described in its
[README](../bench/repro/results/README.md).

The clock of a laptop varies with temperature, so every comparison interleaves the builds round by
round and reports medians. To measure on your own machine, use
[`bench/repro/speed_bench.sh`](../bench/repro/speed_bench.sh), which does the same.

The tables up to [Effect of each commit](#effect-of-each-commit) link Ubuntu's QD 2.3.22; the
default build now links the bundled QD 2.3.23, built with the same flags as the comparison build
`f23-nofma` [below](#fma-build), which is as fast within the noise (10 iterations, 5 rounds:
theta2 5.63 s against 5.37 s at 4 threads, arch0 7.52 s against 7.12 s) and gives the same
digests.

## Full solves, 4 threads

Commit 8 (the final solver code, with Ubuntu's QD 2.3.22), three interleaved rounds per solver and problem; median wall time, with
the speed-up relative to sdpa-qd-omp. The AVX2 row is the same binary run with `SDPA_SIMD=2`,
which is what a CPU without AVX-512 runs:

| Solver | theta2 (m = 498) | truss8 (m = 496) | arch0 (m = 174) |
|---|---:|---:|---:|
| nakatamaho/sdpa-qd `766eef3` (serial) | 129.81 s (0.54×) | 185.61 s (0.54×) | 254.32 s (0.49×) |
| sdpa-qd-omp `450f2e5` | 70.40 s (1.00×) | 99.91 s (1.00×) | 125.84 s (1.00×) |
| **sdpa-qd-omp-simd**, AVX2 | **33.40 s (2.11×)** | **48.47 s (2.06×)** | **57.79 s (2.18×)** |
| **sdpa-qd-omp-simd**, AVX-512 | **25.82 s (2.73×)** | **38.38 s (2.60×)** | **44.87 s (2.80×)** |

| Solver | Iterations (3 runs) | Final state |
|---|---|---|
| nakatamaho/sdpa-qd `766eef3` | theta2: 58 · truss8: 66 · arch0: 78 | the same on every run (it is serial; it has no digest) |
| sdpa-qd-omp `450f2e5` | theta2: 58 · truss8: 66 · arch0: 89 | one digest per problem: `f8048558…`, `14fefb4e…`, `b41c4a9e…` |
| **sdpa-qd-omp-simd**, both paths | the same | **the same digests** |

theta2 and truss8 stop at `pdOPT`, arch0 at `pFEAS`. nakatamaho/sdpa-qd has no OpenMP, so its
times are those of one core. On arch0 it also takes a different path (78 iterations instead of
89, with the same primal objective to 17 digits), so that cell is not a like-for-like comparison.
Raw rows, with the primal objective of every run:
[`full_solves.tsv`](../bench/repro/results/full_solves.tsv).

## AVX-512 against AVX2

The same binary run at its default level (AVX-512) and with `SDPA_SIMD=2` (AVX2). A ratio above 1
means AVX-512 is faster:

| Problem | Full solve, 4 threads | 10 iterations, 1 thread | 10 iterations, 4 threads |
|---|---:|---:|---:|
| theta2 | 1.29× | 1.48× | 1.29× |
| truss8 | 1.26× | — | — |
| arch0 | 1.29× | 1.45× | 1.25× |

AVX-512 was faster in every one of the 3 rounds of every cell. The 10-iteration columns come
from the per-commit runs below.

## FMA build

`--enable-qd-fma=gnu` with `-mfma` (see the [README](../README.md#the-same-build-by-hand)). The
effect of FMA alone was measured on two builds of the same solver code with QD 2.3.23 built from
source, both configured with `--enable-fp-contract=off`: `f23-nofma`, with QD compiled
`-O2 -ffp-contract=off` (what the default build does with the bundled QD), and `f23-fma`, with QD
configured `--enable-fma=gnu` and both QD and the solver compiled with `-mfma`. 10 iterations,
5 rounds in rotating order, median wall time; the ratio is `f23-nofma` over `f23-fma`:

| Problem | 1 thread | 4 threads |
|---|---:|---:|
| theta2 | 7.81 s → 7.50 s (1.04×; FMA faster in 3 of 5 rounds) | 5.63 s → 4.50 s (1.25×; 5 of 5) |
| arch0 | 13.16 s → 10.65 s (1.24×; 5 of 5) | 7.52 s → 5.89 s (1.28×; 5 of 5) |

Full solves at 4 threads, 3 interleaved rounds, `f23-fma` against the default build of commit 8
(QD 2.3.22 from Ubuntu, as fast as `f23-nofma` within the noise):

| Path | theta2 | truss8 | arch0 |
|---|---:|---:|---:|
| AVX-512 | 31.67 s → 26.46 s (1.20×) | 45.04 s → 37.78 s (1.19×) | 53.57 s → 44.40 s (1.21×) |
| AVX2 (`SDPA_SIMD=2`) | 39.62 s → 35.58 s (1.11×) | 61.12 s → 56.03 s (1.09×) | 66.97 s → 58.17 s (1.15×) |

Every run gave the digests of the default build. The gain depends on the problem: on theta3
(m = 1106), 10 iterations at 4 threads, the two builds took the same time (33.6 s, medians of 3
rounds with ±8% spread), presumably because there the dense Cholesky is limited by memory
rather than by arithmetic. Raw rows: [`fma/`](../bench/repro/results/fma/).

## Effect of each commit

Every commit was built on its own and run on two SDPLIB problems, 10 iterations, in 3 interleaved
rounds (median wall time per cell; speed-up relative to commit 1, which runs the code of
`450f2e5`). Commits 7 and 8 run their AVX-512 kernels on this CPU; the last row is commit 8 with
`SDPA_SIMD=2`:

| After commit | theta2, 1 thread | theta2, 4 threads | arch0, 1 thread | arch0, 4 threads |
|---|---:|---:|---:|---:|
| 1 digest (= sdpa-qd-omp `450f2e5`) | 20.99 s (1.00×) | 11.63 s (1.00×) | 33.85 s (1.00×) | 14.68 s (1.00×) |
| 2 fp-contract fix | 20.89 s (1.00×) | 11.35 s (1.02×) | 33.74 s (1.00×) | 14.46 s (1.02×) |
| 3 ±1 shortcut | 20.69 s (1.01×) | 11.35 s (1.02×) | 33.57 s (1.01×) | 14.49 s (1.01×) |
| 4 AVX2 `Rgemm`/`Rsyrk` | 11.68 s (1.80×) | 7.14 s (1.63×) | 26.13 s (1.30×) | 11.59 s (1.27×) |
| 5 AVX2 `Rtrsm` | 9.83 s (2.14×) | 5.40 s (2.15×) | 25.27 s (1.34×) | 11.14 s (1.32×) |
| 6 four-lane F3 | 9.14 s (2.30×) | 5.38 s (2.16×) | 15.39 s (2.20×) | 7.53 s (1.95×) |
| 7 AVX-512 Cholesky kernels | 6.49 s (3.23×) | 4.26 s (2.73×) | 13.02 s (2.60×) | 6.93 s (2.12×) |
| 8 eight-lane F3 | 6.26 s (3.35×) | 4.28 s (2.72×) | 10.55 s (3.21×) | 6.07 s (2.42×) |
| 8, `SDPA_SIMD=2` (AVX2) | 9.29 s (2.26×) | 5.52 s (2.11×) | 15.32 s (2.21×) | 7.60 s (1.93×) |

Commit 2 leaves the machine code of the default build unchanged (the `.text` section is the same
as commit 1's), so its row shows the measurement noise of these runs, about ±2%. Commit 3 saves
work only for ±1 coefficients, which these problems hardly have; such coefficients dominate
dense moment relaxations, the case it was written for. theta2 is dominated by the dense Cholesky
factorisation (commits 4, 5 and 7), arch0 by the F3 assembly (commits 6 and 8). Raw rows:
[`per_commit.tsv`](../bench/repro/results/per_commit.tsv).

## Threaded Cholesky steps and step-length eigenvalues

Measured on 2026-12-05, same machine, GCC 9.4, the generic build at its default level (AVX-512),
with the bundled QD 2.3.23. *Before* is the code documented above, *after* the code with the
threading. Four threads, one per physical core (`taskset -c 0,2,4,6`,
`OMP_PLACES={0},{2},{4},{6}`), 5 interleaved rounds, minimum wall time; the phase times are SDPA's
own timers from the output file, minimum over the rounds:

| Problem | SDP blocks | Full solve, before | after | Speed-up | Eigenvalues, before → after | Cholesky, before → after |
|---|---|---:|---:|---:|---:|---:|
| truss8 | 34 blocks | 44.81 s | 33.42 s | **1.34×** | 10.18 → 3.49 s | 20.25 → 14.31 s |
| truss5 | 34 blocks | 7.98 s | 5.09 s | **1.57×** | 2.63 → 0.76 s | 2.82 → 1.81 s |
| theta2 | 1 block | 31.92 s | 23.07 s | **1.38×** | 2.86 → 1.77 s | 19.15 → 12.12 s |
| arch0 | 1 block and an LP block | 56.23 s | 47.35 s | **1.19×** | 11.66 → 7.30 s | 3.56 → 2.37 s |
| mcp124-1 | 1 block | 10.23 s | 8.96 s | **1.14×** | 3.22 → 2.12 s | 0.80 → 0.61 s |
| control2 | 2 blocks | 2.47 s | 2.43 s | **1.02×** | 0.45 → 0.25 s | 0.50 → 0.53 s |

The eigenvalue phase gains on every problem, most where there are many blocks to share out
(`truss5`, `truss8`); with one block only the primal and the dual side run side by side. The
Cholesky phase gains where `Rsyrk` and `Rtrsm` had left three of the four cores waiting; on
`control2`, whose Schur complement is small (m = 66), it stays within the noise. Raw rows:
[`threading/phases.tsv`](../bench/repro/results/threading/phases.tsv).

## Register tiles in the Cholesky update

The trailing update of the blocked Cholesky (`Rgemm_NT_omp`) used to run one column at a time:
for every column and every `l`, one quad-double axpy over the whole column, which reads and
writes the column again for each `l`. It now keeps a tile of C in registers for the whole `l`
loop, with the rows of `A` packed once per tile: 4 rows × 3 columns with AVX2, 8 rows × 2 columns
with AVX-512. Each element still receives the same operations in the same order, so the results
do not change; `SDPA_GEMM_TILES=0` turns the tiles off.

The gain is smaller than in the double-double sibling: a quad-double multiply-add costs several
times as many binary64 operations as a double-double one, while the tile saves only the loads and
stores of C, so the update is limited by arithmetic rather than by memory.

Measured on 2026-12-06/07, same machine, GCC 9.4, the generic build with the bundled QD 2.3.23.
The same binary with `SDPA_GEMM_TILES=0` (*before*) and without it (*after*), at its default level
(AVX-512) and with `SDPA_SIMD=2` (AVX2); runs interleaved in the order before, after, after,
before; minimum wall time and SDPA's own phase timers. One thread (`taskset -c 0`; theta2 4
rounds, theta3 3 rounds):

| Problem | Path | Before | After | Speed-up | Cholesky, before → after |
|---|---|---:|---:|---:|---:|
| theta2 (m = 498), full solve | AVX-512 | 38.56 s | 38.00 s | 1.01× | 23.41 → 22.86 s |
| theta2 (m = 498), full solve | AVX2 | 57.25 s | 56.18 s | 1.02× | 38.85 → 37.73 s |
| theta3 (m = 1106), 10 iterations | AVX-512 | 50.23 s | 47.12 s | **1.07×** | 40.66 → 37.19 s |
| theta3 (m = 1106), 10 iterations | AVX2 | 82.23 s | 76.22 s | **1.08×** | 69.98 → 64.30 s |

Four threads, one per physical core (`taskset -c 0,2,4,6`, `OMP_PLACES={0},{2},{4},{6}`), full
solves (theta2 7 rounds with AVX-512 and 5 with AVX2, theta3 2 rounds):

| Problem | Path | Before | After | Speed-up | Cholesky, before → after |
|---|---|---:|---:|---:|---:|
| theta2 | AVX-512 | 21.89 s | 21.94 s | 1.00× | 11.53 → 11.40 s |
| theta2 | AVX2 | 26.59 s | 26.20 s | 1.01× | 15.67 → 15.55 s |
| theta3 | AVX-512 | 143.37 s | 140.80 s | 1.02× | 108.20 → 105.94 s |
| theta3 | AVX2 | 198.54 s | 196.57 s | 1.01× | 160.73 → 157.40 s |

At one thread every cell gains, in the minima as in the medians, most on the larger Schur matrix
of theta3. The assembly phase (`Make bMat`), which the change does not touch, serves as a
control: on theta2 its minimum stayed within 0.5%, on theta3 it was 4% faster in the *after* runs,
so part of the theta3 gain may be noise; the Cholesky phase itself gained 1.09× there. At
four threads the Cholesky is limited by memory and synchronisation and the gain is within the
noise: single runs of the same build varied by up to 1.6× on this laptop. Every run gave the
same final-state digest before and after. Raw rows:
[`tiles/phases.tsv`](../bench/repro/results/tiles/phases.tsv).

## Where the gain comes from, and where it stops

- The changes target the two regions that dominate dense problems: the Schur-complement
  assembly (formula F3) and the dense Cholesky factorisation. Sparse-route problems keep their
  results but were not benchmarked.
- At 4 threads on this laptop the dense Cholesky is limited by memory and synchronisation, so
  the kernels gain most at low thread counts.
- Builds with `-march=native` were not measured; the FMA build is measured [above](#fma-build).
