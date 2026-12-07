/* qd_simd_check.cpp -- the qd_simd kernels against QD's scalar statements, bit for bit.

   Copyright (C) 2026 Mattia Sabatini

   Offered under the GNU General Public License version 3 or later; see LICENSE. */
/* NEW FILE (GPLv3 or later), 2026-12-02, sdpa-qd-omp-simd.

   Build:  g++ -O2 -I./mpack tests/qd_simd_check.cpp -lqd -o qd_simd_check
   Run it once per SIMD path: as is (the widest the CPU has), SDPA_SIMD=2 (AVX2), SDPA_SIMD=0.
   Every kernel runs on vectors of every length 0..41, from operands drawn to reach every
   branch of qd::renorm (components that are zero, sums that cancel exactly, small
   integers, mixed magnitudes, signed zeros, infinities and NaN), and its output must equal
   the scalar loop's in every bit.  The one exception is the sign and payload of a NaN:
   IEEE 754 does not fix which NaN an operation on two NaNs returns, and the compiler may
   swap the operands of an addition, so those bits are not fixed even between two builds
   of the scalar code.  Any NaN therefore matches any NaN; every other bit must agree.
   The register tile of Rgemm_NT_omp (added 2026-12-06) is compared the same way with the
   scalar statement it replaces, on every k in 1..30 and every tile width, with zero entries
   of B skipped.  A self-test first proves that a one-bit difference in the lowest component
   is detected.  Exit status 0 only if every case agrees. */
#include "qd_simd.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::mt19937_64 rng(20261202);
static double U() { return std::uniform_real_distribution<double>(-1.0, 1.0)(rng); }
static int I(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }

static qd_real draw() {
    switch (I(0, 11)) {
    case 0: return qd_real(0.0);
    case 1: return qd_real(-0.0, -0.0, -0.0, -0.0);
    case 2: return qd_real((double)I(-9, 9));                              // x1 = x2 = x3 = 0
    case 3: return qd_real(U()) / qd_real((double)I(1, 9));                 // full quad-double
    case 4: return sqrt(qd_real(std::fabs(U()) + 0.1)) * std::ldexp(1.0, I(-40, 40));
    case 5: return qd_real(U(), U() * 1e-17, 0.0, 0.0);                     // dd-like
    case 6: return qd_real(U(), 0.0, U() * 1e-34, 0.0);
    case 7: return qd_real(std::ldexp(1.0, I(-5, 5)), std::ldexp(1.0, I(-60, -54)), 0.0, std::ldexp(-1.0, I(-170, -160)));
    case 8: return qd_real(U()) + qd_real(U()) * 1e-20 + qd_real(U()) * 1e-40 + qd_real(U()) * 1e-60;
    case 9: return qd_real(U(), -0.0, 0.0, -0.0);
    case 10: return I(0, 40) == 0 ? qd_real(I(0, 1) ? HUGE_VAL : -HUGE_VAL) : qd_real(U() * 3.0);
    default: return I(0, 60) == 0 ? qd_real(std::nan(""), 0.0, 0.0, 0.0) : qd_real(U()) * qd_real(U());
    }
}

static long cases = 0, failures = 0;
static bool quiet = false;

static bool same(const qd_real &a, const qd_real &b) {
    for (int c = 0; c < 4; ++c) {
        if (std::isnan(a[c]) && std::isnan(b[c])) continue;
        if (std::memcmp(&a.x[c], &b.x[c], sizeof(double)) != 0) return false;
    }
    return true;
}

static void check(const char *what, long m, const std::vector<qd_real> &got, const std::vector<qd_real> &want) {
    ++cases;
    for (long i = 0; i < m; i++) {
        if (same(got[i], want[i])) continue;
        if (++failures <= 10 && !quiet)
            std::fprintf(stderr, "DIFF %s m=%ld i=%ld: kernel (%a %a %a %a) scalar (%a %a %a %a)\n", what, m, i,
                         got[i][0], got[i][1], got[i][2], got[i][3], want[i][0], want[i][1], want[i][2], want[i][3]);
        return;
    }
}

int main() {
    // Self-test: the comparison must see a one-ulp change in the lowest component.
    {
        std::vector<qd_real> a(1, qd_real(1.0, 1e-17, 1e-34, 1e-51)), b = a;
        b[0][3] = std::nextafter(b[0][3], 1.0);
        const long before = failures;
        quiet = true;
        check("self-test", 1, a, b);
        quiet = false;
        if (failures != before + 1) { std::fprintf(stderr, "FAIL: self-test not detected\n"); return 1; }
        failures = before;
        cases = 0;
        std::printf("self-test: a one-ulp change in the lowest component is detected\n");
    }
    std::printf("SIMD level %d\n", qd_simd::level());
    if (qd_simd::level() == 0) std::printf("note: no SIMD path on this machine/build; the scalar loops are compared with themselves\n");

    for (int rep = 0; rep < 20000; ++rep) {
        const long m = rep % 50;
        std::vector<qd_real> A(m), C(m);
        for (long i = 0; i < m; i++) { A[i] = draw(); C[i] = draw(); }
        qd_real temp = draw();
        // cancellation on purpose: C = -(temp*A) in some elements
        for (long i = 0; i < m; i++)
            if (I(0, 7) == 0) C[i] = -(temp * A[i]);

        std::vector<qd_real> got = C, want = C;
        qd_simd::axpy(m, temp, A.data(), got.data());
        for (long i = 0; i < m; i++) want[i] = want[i] + temp * A[i];
        check("axpy", m, got, want);

        // B - temp*X cancels when B = temp*X
        for (long i = 0; i < m; i++)
            if (I(0, 7) == 0) C[i] = temp * A[i];
        got = C; want = C;
        qd_simd::axmy(m, temp, A.data(), got.data());
        for (long i = 0; i < m; i++) want[i] = want[i] - temp * A[i];
        check("axmy", m, got, want);

        got = C; want = C;
        qd_simd::scale(m, temp, got.data());
        for (long i = 0; i < m; i++) want[i] = temp * want[i];
        check("scale", m, got, want);
    }
#if QD_SIMD_HAVE_AVX2
    // Added 2026-12-06: the register tile of Rgemm_NT_omp against the scalar statement
    // C = C + t(l, c) * A(r, l) for l = 0, 1, ..., k-1, skipping the zero entries of B.
    if (qd_simd::tile_rows() > 0) {
        const long L = qd_simd::tile_rows();
        for (int rep = 0; rep < 3000; ++rep) {
            const long k = 1 + rep % 30, ldc = L + I(0, 3), ldt = qd_simd::tile_cols() + I(0, 2);
            const int nr = 1 + rep % qd_simd::tile_cols();
            std::vector<qd_real> A(L * k), C(ldc * qd_simd::tile_cols());
            std::vector<double> Ap(4 * L * k), T(4 * ldt * k);
            std::vector<unsigned char> M(ldt * k);
            for (long l = 0; l < k; l++) {
                for (long r = 0; r < L; r++) {
                    A[r + L * l] = draw();
                    for (int q = 0; q < 4; q++) Ap[4 * L * l + L * q + r] = A[r + L * l][q];
                }
                for (long c = 0; c < ldt; c++) {
                    const qd_real t = draw();
                    M[c + l * ldt] = I(0, 4) != 0;
                    for (int q = 0; q < 4; q++) T[4 * (c + l * ldt) + q] = t[q];
                }
            }
            for (auto &x : C) x = draw();
            std::vector<qd_real> got = C, want = C;
            qd_simd::gemm_nt_tile(k, Ap.data(), T.data(), M.data(), ldt, got.data(), ldc, nr);
            for (int c = 0; c < nr; c++)
                for (long l = 0; l < k; l++)
                    if (M[c + l * ldt]) {
                        const double *t = &T[4 * (c + l * ldt)];
                        for (long r = 0; r < L; r++)
                            want[r + c * ldc] = want[r + c * ldc] + qd_real(t[0], t[1], t[2], t[3]) * A[r + L * l];
                    }
            check("gemm_nt_tile", (long)C.size(), got, want);
        }
    }
#endif
    std::printf("%ld cases, %ld different\n", cases, failures);
    return failures != 0;
}
