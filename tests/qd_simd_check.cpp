/* qd_simd_check.cpp -- the qd_simd kernels against QD's scalar statements, bit for bit.

   Copyright (C) 2026 Mattia Sabatini

   Offered under the GNU Lesser General Public License version 3, like mpack/qd_simd.h,
   which it tests. */
/* NEW FILE (LGPL-3; licensed like the mpack/qd_simd.h it tests), 2026-12-02, sdpa-qd-omp-simd.

   Build:  g++ -O2 -I./mpack tests/qd_simd_check.cpp -lqd -o qd_simd_check
   Run it once per SIMD path: as is (the widest the CPU has), SDPA_SIMD=2 (AVX2), SDPA_SIMD=0.
   Every kernel runs on vectors of every length 0..41, from operands drawn to reach every
   branch of qd::renorm (components that are zero, sums that cancel exactly, small
   integers, mixed magnitudes, signed zeros, infinities and NaN), and its output must equal
   the scalar loop's in every bit.  The one exception is the sign and payload of a NaN:
   IEEE 754 does not fix which NaN an operation on two NaNs returns, and the compiler may
   swap the operands of an addition, so those bits are not fixed even between two builds
   of the scalar code.  Any NaN therefore matches any NaN; every other bit must agree.  A self-test first proves that a one-bit difference in
   the lowest component is detected.  Exit status 0 only if every case agrees. */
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
    std::printf("%ld cases, %ld different\n", cases, failures);
    return failures != 0;
}
