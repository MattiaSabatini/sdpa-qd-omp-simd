# Raw results

Measured on 2026-12-02/03 on an Intel Core i7-1065G7 (4 cores / 8 threads, AVX-512), Ubuntu
under WSL2, GCC 9.4, QD 2.3.22 from Ubuntu's `libqd-dev`. Every solver was built from source with
its own default recipe (`./configure --enable-openmp` with the QD paths, then `make`):

- `c1` … `c8` = commits 1 to 8 of this repository, each built on its own; `c1` is sdpa-qd-omp
  `450f2e5` plus the read-only digest (the reference);
- `c8b` = commit 8 (the final solver code) at its default level, AVX-512 on this CPU;
  `c8avx2` = the same binary with `SDPA_SIMD=2`;
- `naka` = nakatamaho/sdpa-qd `766eef3` (serial; it has no OpenMP).

All problems are SDPLIB instances from `SDPLIB/data/`, solved with the bundled `param.sdpa`
(the 10-iteration runs cap it at 10 iterations).

| File | What it holds | Produced by |
|---|---|---|
| `ref.tsv` | Reproducibility battery of `c1`: problem, threads, repeat, iterations, phase, seconds, final-state digest | `bench/repro/repro_check.sh` |
| `simd-avx512.tsv`, `simd-avx2.tsv`, `simd-scalar.tsv` | The same battery for commit 8 at its default level, with `SDPA_SIMD=2` and with `SDPA_SIMD=0`; all 10/10 give the same digests as `ref.tsv` | `bench/repro/repro_check.sh` |
| `intermediate/c2.tsv` … `intermediate/c7*.tsv` | Quick battery (`QUICK=1`: `control1`, `theta1`, `hinf1`, `qap5`, `control2`) of commits 2 to 7; `-scalar` with `SDPA_SIMD=0`, `-avx2` with `SDPA_SIMD=2` | `bench/repro/repro_check.sh` |
| `f3_check.tsv` | Number of SIMD F3 entries that `SDPA_F3_CHECK=1` verified against the scalar `calF3`, per problem (commit 8, 2 threads), on the eight-lane and the four-lane path, with the exit status and the final-state digest | `SDPA_F3_CHECK=1 ./sdpa_qd ...` |
| `per_commit.tsv` | 10-iteration runs of every commit on theta2 and arch0 at 1 and 4 threads, 3 interleaved rounds: round, build, problem, threads, seconds | shell loop (see the note below) |
| `full_solves.tsv` | Full solves at 4 threads, 3 interleaved rounds: round, solver, problem, seconds, iterations, phase, digest (`none` for nakatamaho, which has no digest), primal objective | shell loop (see the note below) |

`bundled/` and `fma/` (2026-12-03, same machine) belong to the bundled QD 2.3.23:

| File | What it holds |
|---|---|
| `bundled/default.tsv`, `bundled/avx2.tsv`, `bundled/scalar.tsv` | Battery of commit 9 (bundled QD, default build) at its default level, with `SDPA_SIMD=2` and with `SDPA_SIMD=0`; all 10/10 give the digests of `ref.tsv` |
| `bundled/fma.tsv`, `bundled/fma-scalar.tsv` | The same for commit 10 with `--enable-qd-fma=gnu` and `-mfma`, default level and `SDPA_SIMD=0`; 10/10 |
| `bundled/fma_f3_check.txt` | `SDPA_F3_CHECK=1` on the FMA build: qap5, mcp124-1, truss5 at both vector widths |
| `fma/timing10.tsv` | 10-iteration runs of `c8b`, `f23-nofma` and `f23-fma` (QD 2.3.23 built from source without and with FMA, see [performance](../../../doc/performance.md#fma-build)), theta2 and arch0, 1 and 4 threads, 5 rounds in rotating order: round, build, problem, threads, seconds, iterations, phase, digest |
| `fma/full_solves.tsv` | Full solves at 4 threads of `c8b` and `f23-fma`, AVX-512 and AVX2 (`:avx2` = `SDPA_SIMD=2`), 3 rounds in rotating order |
| `fma/theta3.tsv` | theta3, 10 iterations: `c8b`, `f23-nofma`, `f23-fma` at 4 threads, `c8b` and `f23-fma` at 1 thread |

`qap5` stops with exit status 3 (`PARTIAL`, a late Schur factorisation failure) in sdpa-qd-omp
as well; the digest covers the last valid iterate, which is the same in every build.

The timing loops were plain shell loops: each round runs every build once, in a fixed order, and
records the wall time. To reproduce comparable numbers on your machine, use
`bench/repro/speed_bench.sh`, which does the same with rotating order and prints minima and
medians.

`threading/` (2026-12-05, same machine, GCC 9.4, with the bundled QD 2.3.23) belongs to the
threaded Cholesky steps and step-length eigenvalues:

| File | What it holds |
|---|---|
| `threading/phases.tsv` | Full solves at 4 threads, one per physical core, 5 interleaved rounds of the code before (`before`) and after (`after`) the threading: build, problem, round, total seconds, eigenvalue seconds, Cholesky seconds (SDPA's timers) |
| `threading/battery-generic-scalar.tsv`, `-avx2`, `-avx512`, `threading/battery-fma-avx2.tsv`, `-avx512` | Battery of the threaded code: generic build with `SDPA_SIMD=0`, `SDPA_SIMD=2` and at its default level, FMA build with `SDPA_SIMD=2` and at its default level; all 10/10 give the digests of `ref.tsv` |

`tiles/` (2026-12-06/07, same machine, GCC 9.4, with the bundled QD 2.3.23) belongs to the
register tiles in the Cholesky update:

| File | What it holds |
|---|---|
| `tiles/phases.tsv` | One binary run with `SDPA_GEMM_TILES=0` (`before`) and without it (`after`), in the order before, after, after, before per round: threads, SIMD path (`avx512` = default level, `avx2` = `SDPA_SIMD=2`), problem, iterations (`all` = full solve, `10` = capped at 10), round, build, total seconds, Cholesky seconds, `Make bMat` seconds (SDPA's timers), final-state digest |
| `tiles/battery-avx512.tsv`, `tiles/battery-avx2.tsv` | Battery of the code with the tiles at its default level and with `SDPA_SIMD=2`; both 10/10 give the digests of `ref.tsv` |
