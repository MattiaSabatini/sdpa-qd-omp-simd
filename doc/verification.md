# Verification

The claim of this repository is that it returns the same results as
[sdpa-qd-omp](https://github.com/Canonical111/sdpa-qd-omp) `450f2e5`: every
final iterate (`xMat`, `yVec`, `zMat`, all four doubles of every `qd_real`) is the same, at any
thread count, on every SIMD path. This page explains why each change cannot alter a result, how
that was checked, and how to check it on your own machine.

## Why each change leaves the results unchanged

No change alters the order in which anything is accumulated. Each SIMD lane repeats QD's scalar
sequence of operations on one independent element, and each thread added beyond sdpa-qd-omp
computes whole elements or whole blocks; nothing is summed across lanes or threads.

| # | Change | Why the result cannot change |
|---|---|---|
| 1 | `SDPA_STATE_DIGEST=1` prints a hash of every bit of the final iterate; `bench/repro/` holds the battery, the comparator and a timing harness | Read-only; the default output is unchanged |
| 2 | Keep the `--enable-fp-contract` flag when `CXXFLAGS` is overridden at make time (bug fix, see [below](#custom-compiler-flags)) | Restores the arithmetic the configured build asked for; the default build's machine code is unchanged |
| 3 | `calF3`: skip the `qd_real` product when a constraint coefficient is ±1 | For u = ±1, QD's sloppy product `u*z` equals the renormalisation of `±z` exactly, when every component of `z` is nonzero and finite (derivation in the source); otherwise the product runs as before |
| 4 | AVX2 kernel for the `qd_real` axpy `C[i] = C[i] + temp*A[i]` in `Rgemm` and `Rsyrk` | Each lane repeats QD's sloppy multiplication and addition, including every branch of `qd::renorm` (as lane masks); the only substitution is the exact product error by one `fmsub` instead of Dekker's split, which is exact too. The kernel is `noinline`, so its instructions stay under its own name and the CI guard can check them |
| 5 | AVX2 kernels for the triangular solves (`Rtrsm`): `B[i] = B[i] - temp*X[i]` and `B[i] = temp*B[i]` | As in 4; QD evaluates `a - b` as `a + (-b)`, and the negation is exact |
| 6 | Dense F3 Schur-complement entries four at a time (`f3simd::avx2::calF3xN`) | Lanes are independent entries; each lane repeats `calF3` exactly, ±1 shortcut included |
| 7 | Eight-lane AVX-512 versions of the kernels of 4 and 5; the run-time dispatch becomes a level (scalar, AVX2, AVX-512) | The same arithmetic file (`mpack/qd_simd_ops.inc`) compiled for wider vectors; only the vector width and the shuffles differ |
| 8 | Dense F3 entries eight at a time on AVX-512 CPUs (`f3simd::avx512::calF3xN`) | As in 6 |

Commits 9 and 10 bundle QD 2.3.23 and add `--enable-qd-fma`: they change how QD is built, not
the solver code, and leave the results unchanged too (see
[bundled QD and hardware FMA](#bundled-qd-and-hardware-fma)). Commit 11 adds a CI step that
compares with the reference final states (see [below](#continuous-integration)), and commit 12
this documentation and the measured results; neither changes code.

Two later commits thread parts that sdpa-qd-omp runs on one thread:

| Change | Why the result cannot change |
|---|---|
| Dense Cholesky: `Rsyrk` (lower, no transpose) shares the columns of C among the threads, `Rtrsm` (right, lower, transpose) contiguous ranges of rows of B, in whole groups of 8 rows | Column j of C is written by iteration j alone and row i of B only from row i and from A; each element keeps its serial sequence of operations, on every SIMD path |
| Step-length eigenvalues: each (side, block) pair on its own thread (`StepLength::computeStepLength`) | Each block runs the serial operations of `Jal::getMinEigen` in workspaces of its own; the minimum over the blocks is taken afterwards in the original block order |

The [battery](#the-reproducibility-battery) was rerun on the threaded code: the same digests on
the generic build at every SIMD level and on the FMA build at AVX2 and AVX-512 (raw rows in
[`bench/repro/results/threading/`](../bench/repro/results/threading/)).

A later change computes the Cholesky trailing update (`Rgemm_NT_omp`) by register tiles:

| Change | Why the result cannot change |
|---|---|
| Register tiles of 4 rows × 3 columns (AVX2) or 8 rows × 2 columns (AVX-512) kept in registers for the whole `l` loop; `alpha*B` formed once per entry, with the same zero test on `B` | Every element of C receives `C = C + (alpha*B[j,l])*A[i,l]` for l = 0, 1, …, k−1, in that order, each by the lane operations of the axpy kernel; only the loads and stores of C between two values of `l` are gone. Rows left over after the last whole tile use the scalar statement |

`SDPA_GEMM_TILES=0` keeps the column-by-column loop, so one binary can compare the two. The
battery gives the digests of `ref.tsv` with the tiles, at the default level and with
`SDPA_SIMD=2` (raw rows in [`bench/repro/results/tiles/`](../bench/repro/results/tiles/)).

The kernels replicate QD's *sloppy* addition and multiplication, the configuration of QD's default
build, which is how the bundled QD is built, and of Debian/Ubuntu's `libqd-dev`. If the QD you link was configured with `QD_IEEE_ADD`, or
without `QD_SLOPPY_MUL`, the kernels are compiled out and the scalar loops run.

The argument assumes that no binary64 product overflows, or underflows into the subnormal range.
That is far from the magnitudes an SDP produces, but it is an assumption.

## Kernel tests

[`tests/qd_simd_check.cpp`](../tests/qd_simd_check.cpp) runs every kernel on vectors of every
length from 0 to 49, from operands drawn to reach every branch of `qd::renorm` (zero components,
sums that cancel exactly, small integers, mixed magnitudes, signed zeros, infinities, NaN), and
requires the bits of the scalar statement: 60,000 cases per path, no difference, on the AVX-512,
AVX2 and scalar paths. The register tile of `Rgemm_NT_omp` adds 3,000 cases on each SIMD path
(every k from 1 to 30, every tile width, zero entries of B skipped), also without difference. The one bit it does not compare is the sign and payload of a NaN, which
IEEE 754 leaves open even between two builds of the scalar code.

## The reproducibility battery

[`bench/repro/repro_check.sh`](../bench/repro/repro_check.sh) runs 10 problems: 9 from SDPLIB
(`control1`, `control2`, `theta1`, `truss5`, `hinf1`, `qap5`, `arch0`, `gpp100`, `mcp124-1`) and the
bundled `example1`. Each runs at several thread counts (1, 2 and 4, with 4 repeated; `arch0` at 2
and 4, `example1` at 1 and 4) and prints the final-state digest.
[`compare_digests.py`](../bench/repro/compare_digests.py) then checks that each problem gave one
digest across threads and repeats, and that every digest equals the reference.

| Build | One digest per problem, across threads and repeats | Same digests as sdpa-qd-omp `450f2e5` |
|---|:---:|:---:|
| sdpa-qd-omp `450f2e5` + read-only digest (commit 1; reference) | 10/10 | — |
| commit 8, AVX-512 path (default on this CPU) | 10/10 | **10/10** |
| commit 8, `SDPA_SIMD=2` (AVX2 path) | 10/10 | **10/10** |
| commit 8, `SDPA_SIMD=0` (scalar loops) | 10/10 | **10/10** |
| commit 9, bundled QD 2.3.23: AVX-512, AVX2 and scalar paths | 10/10 each | **10/10 each** |
| commit 10, bundled QD with `--enable-qd-fma=gnu` and `-mfma`: AVX-512 and scalar paths | 10/10 each | **10/10 each** |

Every intermediate commit (2–7) was also built on its own and checked on the quick subset of the
battery (`control1`, `theta1`, `hinf1`, `qap5`, `control2`), commits 4–7 also with the scalar
loops forced and commit 7 also on the AVX2 path; each matched the reference. Every commit
compiles without new warnings and carries the licence notices that `check_notices.sh` requires.
Raw rows: `ref.tsv`, `simd-*.tsv` and `intermediate/` in
[`bench/repro/results/`](../bench/repro/results/).

The full solves of [doc/performance.md](performance.md) add `theta2` and `truss8`: there too,
sdpa-qd-omp and both SIMD paths give one and the same digest per problem.

## Entry-by-entry check of the F3 assembly

`SDPA_F3_CHECK=1` recomputes every SIMD-computed F3 entry with the scalar `calF3` and aborts on
the first differing bit. Over 11 SDPLIB problems it verified **87.2 million** entries, from 4,134
(`hinf1`) to 69.4 million (`truss8`), with no difference, twice: on the eight-lane path and on the
four-lane path (`SDPA_SIMD=2`) ([`f3_check.tsv`](../bench/repro/results/f3_check.tsv)).

## Continuous integration

The relevant sdpa-qd-omp CI checks pass unchanged: the NT kernel identity, 1 thread against 8
threads, the sanitizer and auto-var-init jobs and the licence-notice checker; the matrix builds
link Ubuntu's `libqd-dev` (QD 2.3.23), so they also cover a system QD. Four steps are added. The
runner's compiler targets FMA by default (GCC 15 on Ubuntu 26.04, x86-64-v3), so the SIMD steps
use code compiled with contraction pinned off, where the kernels are compiled in, and with the
bundled QD:

- **Kernel test.** `tests/qd_simd_check.cpp` on the runner's widest path, on AVX2 and on the
  scalar loops.
- **Make-time flag override.** A build configured with `--enable-fp-contract=off` and then made
  with overridden `CXXFLAGS` (including `-mfma`) must contain no fused multiply-add instructions
  outside the intended `fmsub` of the SIMD kernels, and must give the same `truss5` digest as the
  build without the override.
- **SIMD F3 check.** `qap5` and `mcp124-1` run with `SDPA_F3_CHECK=1`, at the runner's widest
  path and with `SDPA_SIMD=2`.
- **Reference final states.** `control1`, `theta1` and `truss5`, on the runner's widest path and
  on the scalar loops, must give the digests of `ref.tsv`, which were computed with sdpa-qd-omp on
  the Intel laptop. The same runs are made with a build configured with `--enable-qd-fma=gnu`
  and `-mfma`. The step also requires that the bundled `libqd.a` of the pinned build contains no
  fused multiply-add instruction.

## Platform support

The solver builds wherever sdpa-qd-omp builds and returns the same results everywhere. The
speed-ups that apply depend on the CPU:

| | x86-64 with AVX2 + FMA (Intel Haswell 2013+, AMD Excavator 2015+ / Zen) | x86-64 without AVX2 or FMA | aarch64 (Apple Silicon, Graviton) |
|---|:---:|:---:|:---:|
| ±1 shortcut in F3 | ✅ | ✅ | ✅ |
| AVX2 kernels (Cholesky, triangular solves, F3), chosen at run time | ✅ | — scalar loops run | — not compiled; scalar loops run |
| AVX-512 kernels, chosen at run time | ✅ on CPUs with AVX-512F (e.g. Intel Ice Lake, Xeon since Skylake-SP; AMD Zen 4+); AVX2 otherwise | — | — |
| Same results as sdpa-qd-omp | ✅ | ✅ | ✅ |

**What has been run.** The batteries and timings come from one Intel laptop with AVX-512, which
ran all three paths (scalar, AVX2 via `SDPA_SIMD=2`, AVX-512). GitHub's runners (GCC 15 on Ubuntu 26.04)
run the kernel test, the F3 check and the reference final states of `control1`, `theta1` and
`truss5` on every push, and match the laptop. The runner's CPU varies: those final states were
reproduced on an AMD EPYC 7763 (Zen 3: AVX2, no AVX-512) and on a runner with AVX-512. A CPU without AVX2, macOS and aarch64 have **not** run these changes. The argument above
does not depend on the vendor, but if you publish results computed on another platform, run
[the verification](#verify-a-build-yourself) there first.

**Compilers.** The SIMD code is compiled with GCC only (it relies on `#pragma GCC target` and
`optimize("fp-contract=off")`); under any other compiler the scalar loops run. GCC 9.4 (laptop)
and GCC 15.2 (CI) have been tested.

## Custom compiler flags

Quad-double arithmetic only gives the results it was written for if the compiler never fuses a
multiply and an add on its own. A compiler that targets generic x86-64 has no FMA, so nothing can
be fused. A compiler that targets FMA, because of `-mfma` or `-march=native` or by default, fuses
by default: GCC 15 on Ubuntu 26.04 targets x86-64-v3, and there sdpa-qd-omp's default build
contains 3,141 fused instructions and ends `control1`, `theta1` and `truss5` in other final
states. Configure with `--enable-fp-contract=off`, which adds `-ffp-contract=off`; the build
instructions in the [README](../README.md#installation) do. On those runners such a build reproduces
the reference final states. A build without the flag on such a compiler compiles the SIMD kernels
out and gives the results of sdpa-qd-omp built the same way.

The flag also reaches the bundled QD, whose out-of-line routines (`operator/`, `sqrt` and the
rest of `libqd.a`) would otherwise be fused as well: built with `-march=haswell`, its `libqd.a`
contains 2,224 fused instructions without the flag and none with it. A QD installed on the
system keeps the flags it was built with, which configure cannot change.

In sdpa-qd-omp `450f2e5` that flag was lost when `CXXFLAGS` was overridden at make time
(`make CXXFLAGS=...`): with `-mfma` in the override the solver objects contained 4,787 fused
instructions and `control1` and `theta1` were computed differently. Commit 2 keeps the flag in
that case, and CI checks it on every push.

The SIMD kernels follow the same rule: when the translation unit targets FMA and the build was
not configured with `--enable-fp-contract=off`, they are compiled out, because the scalar code
they must match may then be fused by the compiler.

## Bundled QD and hardware FMA

The results depend on the QD library as well as on this code. QD 2.3.24 computes the `qd_real`
square root with Heron's iteration; linked against it, every final state of the battery differs
from the reference, and `hinf1`, `control2` and `arch0` take a different number of iterations.
QD 2.3.22 (Ubuntu 20.04, on which the reference was computed) and 2.3.23 give the reference
results: their inline headers are the same and the square root did not change. QD 2.3.23 is
therefore bundled in [`qdlib/`](../qdlib), unmodified (sha256
`b3eaf41ce413ec08f348ee73e606bd3ff9203e411c377c3c0467f89acf69ee26`), and configure builds it
with the solver's compiler and its contraction pin, with QD's own default `-g -O2`.

`--enable-qd-fma=gnu` builds that QD with `--enable-fma=gnu`. QD then computes the rounding error
of a product, in `two_prod` and `two_sqr`, with one fused multiply-subtract, `fma(a, b, -a*b)`,
instead of Dekker's splitting; these two functions are the only users of FMA in QD. Both give
the exact error of the product, under the no-overflow assumption stated above, so every `qd_real`
operation returns the same bits. The rows of the battery above confirm it, as does
`SDPA_F3_CHECK` on `qap5`, `mcp124-1` and `truss5`. On x86-64, `-mfma` makes `fma` one
instruction (without it, a call to libm), and with `--enable-fp-contract=off` the compiler still
fuses nothing else. On aarch64, where every CPU has FMA, the default `--enable-qd-fma=auto`
turns it on.

## Verify a build yourself

```bash
bench/repro/repro_check.sh ./sdpa_qd mine.tsv
python3 bench/repro/compare_digests.py bench/repro/results/ref.tsv mine.tsv
```

`ALL CHECKS PASSED` means that each problem gave one digest across threads and repeats, and that
every digest equals the reference. To add your own problems, use
`EXTRA="file.dat-s:param.sdpa:4,4,1"`. Digests depend on the input and the parameter file, so
compare only runs that used the same ones.

To compare the SIMD paths on your machine, run the battery again with `SDPA_SIMD=0` (scalar) and
`SDPA_SIMD=2` (AVX2 at most), and compare the files with each other. To check the F3 assembly
entry by entry, run with `SDPA_F3_CHECK=1`.
