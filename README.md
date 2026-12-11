# sdpa-qd-omp-simd

A faster build of the quad-double SDP solver **sdpa-qd**. It returns the same results as
[sdpa-qd-omp](https://github.com/Canonical111/sdpa-qd-omp), the reproducible OpenMP fork it is
built on: every final iterate is identical, at any thread count. sdpa-qd-omp, in turn, gives
the same optimal values as the original [nakatamaho/sdpa-qd](https://github.com/nakatamaho/sdpa-qd),
but not always along the same path (`arch0` takes 89 iterations instead of 78).

On full solves of SDPLIB problems it is **2.1–2.2×** faster than sdpa-qd-omp on CPUs with AVX2
and **2.6–2.8×** on CPUs with AVX-512.

The speed comes from SIMD (AVX2 and AVX-512) kernels for the two regions that dominate dense
problems: the Schur-complement assembly (formula F3) and the dense Cholesky factorisation. Each
vector lane repeats QD's scalar quad-double operations on its own element, so no rounding
changes.

The sibling repositories [sdpa-dd-omp-simd](https://github.com/MattiaSabatini/sdpa-dd-omp-simd)
and [sdpa-gmp-omp-inline](https://github.com/MattiaSabatini/sdpa-gmp-omp-inline) do the same for
the double-double and the arbitrary-precision (GMP) solvers. The double-double one uses SIMD
kernels, as this one does; the GMP one cannot, because GMP numbers have no fixed size, so it
inlines GMP's arithmetic instead.

## Lineage

| | Repository | What it adds |
|---|---|---|
| 1 | [nakatamaho/sdpa-qd](https://github.com/nakatamaho/sdpa-qd) `766eef3` | SDPA in quad-double arithmetic (QD library, ~64 significant digits); its README is kept in [README-UPSTREAM.md](README-UPSTREAM.md) |
| 2 | [Canonical111/sdpa-qd-omp](https://github.com/Canonical111/sdpa-qd-omp) `450f2e5` | OpenMP threading with results independent of the thread count, a wall-clock timer, exit statuses and robustness fixes. Its documentation is kept unchanged in [README.sdpa-qd-omp.md](README.sdpa-qd-omp.md) and [BENCHMARKS.md](BENCHMARKS.md). |
| 3 | **this repository** | The SIMD kernels and the other changes below |

## Installation

### Requirements

| Component | Debian/Ubuntu package | Tested versions | Notes |
|---|---|---|---|
| GCC (C and C++, with OpenMP) and GNU make | `build-essential` | GCC 9.4 and make 4.2.1 (Ubuntu 20.04); GCC 15.2 (Ubuntu 26.04, CI) | The SIMD kernels need GCC; under another compiler the scalar loops run |
| QD 2.3.23 | bundled | — | Built automatically, with the solver's compiler and flags; see [QD version](#qd-version) |
| SPOOLES 2.2 | bundled | — | Built automatically |
| xz, Python 3 (optional) | `xz-utils`, `python3` | xz 5.2.4, Python 3.8 | Only for the [reproducibility check](#reproducibility) |

### Quick install (Debian/Ubuntu)

```bash
sudo apt-get update
sudo apt-get install -y build-essential
git clone https://github.com/MattiaSabatini/sdpa-qd-omp-simd.git
cd sdpa-qd-omp-simd
bash .claude/skills/install-sdpa-omp/scripts/install.sh
```

The script checks that every tool is there, configures with OpenMP and with
`--enable-fp-contract=off`, builds QD and the solver, solves `example1` and checks that the
OpenMP runtime is linked. It ends with `DONE`, or with `FATAL` and the log of the step that
failed. It makes the generic build described below; the binary is `./sdpa_qd`. Options:
`--prefix DIR` also copies it to `DIR/bin`; `--serial` builds without OpenMP.

### The same build by hand

Generic binary, for any machine sdpa-qd-omp supports. On x86-64 it picks the AVX-512 or AVX2
kernels at run time when the CPU has them:

```bash
./configure --enable-openmp --enable-fp-contract=off
make -j"$(nproc)"
```

- `--enable-openmp` builds the threaded solver; configure stops if the compiler has no OpenMP.
- `--enable-fp-contract=off` stops the compiler from fusing multiplications and additions in the
  quad-double code, in the solver and in QD. It matters on compilers that target FMA by default
  (GCC 15 on Ubuntu 26.04 targets x86-64-v3): without it they fuse that code and leave the SIMD
  kernels out. Elsewhere it changes nothing. Details:
  [custom compiler flags](doc/verification.md#custom-compiler-flags).
- `make -j"$(nproc)"` builds QD (about a minute), SPOOLES and the solver on all cores. It has
  nothing to do with the number of threads the solver uses (see [Usage](#usage)).

Fastest build: **x86-64 with FMA only** (Intel Haswell 2013+, AMD Piledriver 2012+). On a CPU
without FMA it stops with an illegal-instruction error; it never gives a different answer. On
aarch64 use the generic build, which already uses FMA in QD there.

```bash
./configure --enable-openmp --enable-fp-contract=off --enable-qd-fma=gnu \
            CXXFLAGS="-g -O2 -mfma" CFLAGS="-g -O2 -mfma"
make -j"$(nproc)"
```

`--enable-qd-fma=gnu` and `-mfma` let QD compute the error of each product with one FMA
instruction instead of Dekker's splitting. That error is exact either way, so the results are
the same; full solves are about 1.2× faster with the AVX-512 kernels and 1.1× with the AVX2
ones ([measurements](doc/performance.md#fma-build)). If you override `CXXFLAGS` or `CFLAGS` in
other ways, see [custom compiler flags](doc/verification.md#custom-compiler-flags).

### Check the installation

```bash
./sdpa_qd -ds example1.dat-s -o example1.out -p param.sdpa
grep -E 'phase.value|objValPrimal' example1.out   # pdOPT and -4.1899999999999999e+01
nm sdpa_qd | grep -c GOMP                         # more than 0: OpenMP is linked
nm -C sdpa_qd | grep -c 'qd_simd::avx2'           # more than 0: the SIMD kernels are compiled in
```

The binary links QD and OpenMP statically, so use `nm`, not `ldd`. If the last line prints 0,
the build runs the scalar loops: the same results, without the speed-up. The usual cause is a
compiler that targets FMA, configured without `--enable-fp-contract=off`. Whether the CPU can
use the kernels is decided at run time. To check that the results are identical, see
[Reproducibility](#reproducibility).

### QD version

The results depend on the version of QD, not only on this code, so QD 2.3.23 is bundled in
[`qdlib/`](qdlib) (unmodified, with its BSD-LBNL licence) and linked statically. QD 2.3.24
computes the `qd_real` square root with a new algorithm (Heron's iteration), which gives
slightly different results from 2.3.22 and 2.3.23. With 2.3.24 every final state of the
reproducibility battery differs from the reference, and three problems take a different number
of iterations (`arch0`: 85 instead of 89). Both are quad-double results, but they are not the
same ones. QD 2.3.22 and 2.3.23 give identical results: their inline headers are the same and
the square root did not change.

A QD installed on the system can be used instead, with `--with-system-qd` or with its
directories:

```bash
./configure --enable-openmp --enable-fp-contract=off \
            --with-qd-includedir=/usr/include --with-qd-libdir=/usr/lib/x86_64-linux-gnu
```

The values above are those of Debian and Ubuntu's `libqd-dev` on x86-64 (QD 2.3.22 on Ubuntu
20.04, 2.3.23 on Ubuntu 26.04). With the installer, set `QD_DIR` to QD's installation prefix.
A system QD keeps the flags it was built with, which `--enable-fp-contract` cannot change, and
only 2.3.22 or 2.3.23 reproduce the published results. Whatever you use, record the QD version
together with the commit of this repository.

### macOS and other systems

- **macOS:** `brew install gcc automake`, then the same script. It uses Homebrew's GCC (Apple
  clang has no OpenMP), and configure builds the bundled QD with it. The script was verified on
  Apple Silicon for sdpa-qd-omp; the changes of this repository have not been run on macOS. The
  SIMD kernels are x86-64 only, so Apple Silicon runs the scalar loops. Manual steps:
  [README.sdpa-qd-omp.md](README.sdpa-qd-omp.md); add `--enable-fp-contract=off` to its
  `./configure` line and leave out the QD directories.
- **Other Linux distributions:** install GCC and make, then run the script or build by hand as
  above.

## Usage

```bash
OMP_NUM_THREADS=4 ./sdpa_qd -ds problem.dat-s -o problem.out -p param.sdpa
```

Input, output and parameter files and exit statuses are as for sdpa-qd-omp. Set
`OMP_NUM_THREADS` to the number of physical cores. Optional environment variables:

| Variable | Effect |
|---|---|
| `SDPA_SIMD=0` | Use the original scalar loops (same results, slower) |
| `SDPA_SIMD=2` | Use AVX2 at most, even on an AVX-512 CPU |
| `SDPA_GEMM_TILES=0` | Compute the Cholesky trailing update one column at a time, without register tiles (same results) |
| `SDPA_STATE_DIGEST=1` | Print a 64-bit hash of every bit of the final iterate, to compare runs and builds |
| `SDPA_F3_CHECK=1` | Recompute every SIMD-computed F3 entry with the scalar code and abort on any difference (slow; for testing) |

## Changes

On top of sdpa-qd-omp `450f2e5`; the source explains, next to each change, why it cannot alter a
result:

- `SDPA_STATE_DIGEST` and a reproducibility battery in [`bench/repro/`](bench/repro/).
- Bug fix: keep the `--enable-fp-contract` flag when `CXXFLAGS` is overridden at make time.
- Exact shortcut in `calF3` for ±1 constraint coefficients.
- AVX2 kernel for the quad-double axpy in the Cholesky updates (`Rgemm`, `Rsyrk`).
- AVX2 kernels for the triangular solves (`Rtrsm`).
- Dense F3 Schur-complement entries computed four at a time with AVX2.
- AVX-512 versions of the Cholesky kernels.
- Dense F3 entries computed eight at a time with AVX-512.
- QD 2.3.23 bundled in [`qdlib/`](qdlib) and built with the solver's compiler and contraction
  pin; `--with-system-qd` uses an installed QD as before.
- `--enable-qd-fma` builds the bundled QD with hardware FMA.
- `Rsyrk` and `Rtrsm` of the dense Cholesky on several threads.
- Step-length eigenvalues computed on several threads, one (side, block) pair per thread.
- Cholesky trailing update (`Rgemm`) computed by register tiles: 4 rows × 3 columns with AVX2,
  8 rows × 2 columns with AVX-512.

The last three items are new in `v7.1.2-simd.2` (2026-12-07); the others were in
`v7.1.2-simd.1` (2026-12-03).

All SIMD code is chosen at run time. The accumulation order is exactly that of sdpa-qd-omp; the
parts threaded beyond it never split a sum.

## Results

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
| [Intel Core i9-13900K](bench/repro/results/qd-backward-i9-13900k.tsv) | 14.998 s | 14.813 s | 1.23% | 6/6 |
| [WSL, i7-1065G7](bench/repro/results/qd-backward-wsl.tsv) | 41.780 s | 38.240 s | 8.47% | 5/6 |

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
See the [full timing table](bench/repro/results/i9-13900k-row-tail.tsv) for controls
and paired wins.

On arch0 at eight threads, two small series initially had slower medians
(+0.78% over three pairs and +0.39% over ten). A separate
[80-pair retest](bench/repro/results/i9-13900k-arch0-row-tail-pairs.tsv) used the
same binaries and five-iteration input, with run order randomized and
balanced within each of 20 blocks. The geometric mean change in paired wall
time was **−0.009%** (95% interval across blocks: **−0.085% to +0.067%**).
This is consistent with a negligible effect on that workload, not a guarantee
that every problem will run faster. The state matched in all 160 measured runs.

All ten reproducibility fixtures matched their reference digests. The kernel
regression compares all four QD components and column padding with the scalar
reference, including every row tail for both AVX2 and AVX-512. AVX-512
correctness was checked separately from the i9-13900K timing runs.

### Earlier SDPLIB benchmarks

Full solves at 4 threads, median of 3 interleaved runs, Intel Core i7-1065G7 (AVX-512). The AVX2
row is the same binary with `SDPA_SIMD=2`, which is what a CPU without AVX-512 runs:

| Solver | theta2 (m = 498) | truss8 (m = 496) | arch0 (m = 174) |
|---|---:|---:|---:|
| nakatamaho/sdpa-qd `766eef3` (serial) | 129.81 s | 185.61 s | 254.32 s |
| sdpa-qd-omp `450f2e5` | 70.40 s | 99.91 s | 125.84 s |
| **sdpa-qd-omp-simd**, AVX2 | **33.40 s (2.11×)** | **48.47 s (2.06×)** | **57.79 s (2.18×)** |
| **sdpa-qd-omp-simd**, AVX-512 | **25.82 s (2.73×)** | **38.38 s (2.60×)** | **44.87 s (2.80×)** |

Speed-ups are relative to sdpa-qd-omp. Every solver was built with Ubuntu's QD 2.3.22; the
bundled QD 2.3.23 is as fast within the noise. nakatamaho/sdpa-qd has no OpenMP, so it runs on
one core.
Details, the AVX-512 measurements and the effect of each commit:
[doc/performance.md](doc/performance.md).

The table was measured before `Rsyrk`, `Rtrsm` and the step-length eigenvalues were threaded;
together they gain a further 1.02–1.57× on full solves at 4 threads
([measurements](doc/performance.md#threaded-cholesky-steps-and-step-length-eigenvalues)). The
register tiles in the Cholesky update gain 1.07–1.08× on theta3 (10 iterations) and 1.01–1.02×
on theta2 at 1 thread; at 4 threads their gain is within the noise of the test laptop
([measurements](doc/performance.md#register-tiles-in-the-cholesky-update)).

## Reproducibility

On 10 problems (9 from SDPLIB plus `example1`), at 1, 2 and 4 threads with repeated runs, every
SIMD path (scalar, AVX2, AVX-512) gives the same final-state digest as sdpa-qd-omp `450f2e5`,
with Ubuntu's QD 2.3.22 and with the bundled QD 2.3.23; so do the FMA build (AVX-512 and scalar
paths) and the full solves above. `SDPA_F3_CHECK` compared the 87.2 million SIMD-computed F3
entries of 11 SDPLIB problems with the scalar code, at both vector widths: no difference. To
check a build on your own machine:

```bash
bench/repro/repro_check.sh ./sdpa_qd mine.tsv
python3 bench/repro/compare_digests.py bench/repro/results/ref.tsv mine.tsv
```

When you report results, record the commit of this repository. Because the results are the same,
a run can be reproduced with any SIMD path, and with sdpa-qd-omp itself.

Why each change leaves the results unchanged, the full tables, platform support and limits:
[doc/verification.md](doc/verification.md).

## Licence

This is free software, distributed under the GNU General Public License, version 3 or (at your
option) any later version ([LICENSE](LICENSE)). It comes with **no warranty**; see the licence
texts.

| Component | Licence | Where |
|---|---|---|
| Files added by this repository: `sdpa_f3simd.inc`, `mpack/qd_simd.h`, `mpack/qd_simd_ops.inc`, `tests/qd_simd_check.cpp`, `qdlib/Makefile.in`, `bench/repro/` | GNU GPL, version 3 or (at your option) any later version | [LICENSE](LICENSE) and each file's header |
| SDPA sources (`sdpa_*.cpp/.h`) | GNU GPL, version 2 or (at your option) any later version, which allows distribution under version 3 | [COPYING](COPYING) (text of version 2) and each file's header |
| mpack (`mpack/`) and the kernel test `bench/qd_nt_kernel_check.cpp` | GNU LGPL version 3 | each file's header |
| QD 2.3.23 (bundled source archive, unmodified) | BSD-LBNL | [qdlib/COPYING](qdlib/COPYING) |
| SPOOLES 2.2 (bundled source archive) | public domain | inside `spooles/archive/` |
| SDPLIB test problems (`SDPLIB/`): test data only, not linked into the solver | GNU GPL version 3 | [SDPLIB/LICENSE](SDPLIB/LICENSE) |

As GPLv2 §2(a) and LGPL-3 §4(a) require, every source file changed here carries a dated notice
naming its own licence; sdpa-qd-omp's checker (`bash .github/check_notices.sh .`) enforces this
in CI. Copyright in the original code stays with the SDPA Project, Maho Nakata and the
sdpa-qd-omp authors. Changes to existing files are contributed under the licence of the file
they are in.
