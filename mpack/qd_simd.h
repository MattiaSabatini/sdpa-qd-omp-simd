/* qd_simd.h -- SIMD versions of the qd_real update loops of the blocked Cholesky.

   Copyright (C) 2026 Mattia Sabatini

   Offered under the GNU General Public License version 3 or later; see LICENSE. */
/* NEW FILE (GPLv3 or later), 2026-12-02,
   sdpa-qd-omp-simd: no upstream file corresponds to it.

   AVX2 version of the qd_real "axpy" statement

        C[i] = C[i] + temp * A[i]          for i in [0, m)

   that forms the innermost loop of Rgemm NN/NT and Rsyrk (lower and upper, no transpose):
   the gemm of the Schur-complement formulas and the update kernels of the blocked Cholesky.
   Four consecutive elements are loaded, transposed so that each vector holds one component
   of four elements, processed one element per lane, transposed back and stored.

   SAME RESULTS.  Each lane executes exactly the IEEE binary64 operations, in the same order,
   that QD's inline qd_real code executes for the scalar statement (sloppy multiplication,
   then sloppy addition); qd_simd_ops.inc lists them.  The only substitution is the exact
   error of a binary64 product, computed by one fused multiply-subtract instead of Dekker's
   split.  Nothing is fused anywhere else: the kernels are compiled with fp-contract=off.

   WHEN THE KERNELS ARE USED.  They replicate QD's sloppy add and sloppy multiply, so they
   are compiled only when QD is configured that way (QD's default, and Debian/Ubuntu's
   libqd-dev); with QD_IEEE_ADD or without QD_SLOPPY_MUL the scalar loops run.  They are
   also compiled out when the translation unit itself targets FMA (for example -march=native)
   and the build was not configured with --enable-fp-contract=off: the compiler may then
   fuse the scalar qd_real code, and the kernels could not match it.  The choice among the
   compiled paths is made at run time (__builtin_cpu_supports), so the binary stays generic
   x86-64; SDPA_SIMD=0 forces the original scalar loops.  Comparing SDPA_STATE_DIGEST with
   and without it on one machine checks the claim.

   AVX-512 (added 2026-12-02).  On CPUs with AVX-512F the same kernels run eight elements
   at a time: the namespace qd_simd::avx512 includes the same qd_simd_ops.inc with 512-bit
   vectors and mask registers, so every lane executes the same binary64 sequence as an AVX2
   lane, and hence as QD's scalar code; only the vector width and the (de)interleaving
   shuffles differ.

   OUT OF LINE.  The kernel entry points are noinline, so every instruction of a kernel stays
   under the kernel's own symbol, where the CI contraction guard can find it. */
#ifndef QD_SIMD_H
#define QD_SIMD_H

#include <qd/qd_real.h>
#include <cstdlib>

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__) && !defined(SDPA_NO_SIMD) \
    && !defined(QD_IEEE_ADD) && defined(QD_SLOPPY_MUL) && (!defined(__FMA__) || defined(SDPA_FP_CONTRACT_OFF))
#define QD_SIMD_HAVE_AVX2 1
#include <immintrin.h>
#endif

namespace qd_simd {

#if QD_SIMD_HAVE_AVX2
/* Run-time SIMD level: 0 = scalar, 2 = AVX2+FMA, 5 = AVX-512F (added 2026-12-02).
   SDPA_SIMD=0 forces the scalar loops and SDPA_SIMD=2 caps the level at AVX2, so one binary
   on one machine can run all three paths and compare their SDPA_STATE_DIGEST. */
__attribute__((unused)) static inline int level() {
    static int state = -1;          // benign race: every thread computes the same value
    if (state < 0) {
        const char *e = getenv("SDPA_SIMD");
        __builtin_cpu_init();
        int l = 0;
        if (!(e != NULL && e[0] == '0') && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
            l = 2;
            if (!(e != NULL && e[0] == '2') && __builtin_cpu_supports("avx512f"))
                l = 5;
        }
        state = l;
    }
    return state;
}
#else
__attribute__((unused)) static inline int level() { return 0; }
#endif

} // namespace qd_simd

#if QD_SIMD_HAVE_AVX2
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#pragma GCC optimize("fp-contract=off")
namespace qd_simd {
namespace avx2 {

typedef __m256d V;
typedef __m256d M;

static inline V v_add(V a, V b) { return _mm256_add_pd(a, b); }
static inline V v_sub(V a, V b) { return _mm256_sub_pd(a, b); }
static inline V v_mul(V a, V b) { return _mm256_mul_pd(a, b); }
static inline V v_fms(V a, V b, V c) { return _mm256_fmsub_pd(a, b, c); }
static inline V v_neg(V a) { return _mm256_xor_pd(a, _mm256_set1_pd(-0.0)); }
static inline V v_zero() { return _mm256_setzero_pd(); }
static inline M m_ne0(V x) { return _mm256_cmp_pd(x, _mm256_setzero_pd(), _CMP_NEQ_UQ); }
static inline M m_isinf(V x) {
    return _mm256_cmp_pd(_mm256_andnot_pd(_mm256_set1_pd(-0.0), x), _mm256_set1_pd(__builtin_inf()), _CMP_EQ_OQ);
}
static inline V v_sel(M m, V a, V b) { return _mm256_blendv_pd(a, b, m); }
static inline M m_and(M a, M b) { return _mm256_and_pd(a, b); }
static inline M m_or(M a, M b) { return _mm256_or_pd(a, b); }
static inline M m_not(M a) { return _mm256_xor_pd(a, _mm256_castsi256_pd(_mm256_set1_epi64x(-1))); }

#include "qd_simd_ops.inc"

/* Four consecutive qd_real (4x4 doubles) to one vector per component, and back: the 4x4
   transpose is its own inverse. */
static inline void transpose(V &r0, V &r1, V &r2, V &r3) {
    const V t0 = _mm256_unpacklo_pd(r0, r1), t1 = _mm256_unpackhi_pd(r0, r1);
    const V t2 = _mm256_unpacklo_pd(r2, r3), t3 = _mm256_unpackhi_pd(r2, r3);
    r0 = _mm256_permute2f128_pd(t0, t2, 0x20);
    r1 = _mm256_permute2f128_pd(t1, t3, 0x20);
    r2 = _mm256_permute2f128_pd(t0, t2, 0x31);
    r3 = _mm256_permute2f128_pd(t1, t3, 0x31);
}
static inline Q load(const qd_real *p) {
    const double *d = reinterpret_cast<const double *>(p);
    Q q;
    q.c0 = _mm256_loadu_pd(d);
    q.c1 = _mm256_loadu_pd(d + 4);
    q.c2 = _mm256_loadu_pd(d + 8);
    q.c3 = _mm256_loadu_pd(d + 12);
    transpose(q.c0, q.c1, q.c2, q.c3);
    return q;
}
static inline void store(qd_real *p, Q q) {
    double *d = reinterpret_cast<double *>(p);
    transpose(q.c0, q.c1, q.c2, q.c3);
    _mm256_storeu_pd(d, q.c0);
    _mm256_storeu_pd(d + 4, q.c1);
    _mm256_storeu_pd(d + 8, q.c2);
    _mm256_storeu_pd(d + 12, q.c3);
}
static inline Q broadcast(const qd_real &a) {
    Q q;
    q.c0 = _mm256_set1_pd(a[0]);
    q.c1 = _mm256_set1_pd(a[1]);
    q.c2 = _mm256_set1_pd(a[2]);
    q.c3 = _mm256_set1_pd(a[3]);
    return q;
}

/* Added 2026-12-02 for the four-lane F3 kernel of sdpa_newton.cpp (sdpa_f3simd.inc): */
static const int LANES = 4;
static inline Q gather(const qd_real *const p[LANES]) {   // one qd_real per lane, any addresses
    Q q;
    q.c0 = _mm256_loadu_pd(reinterpret_cast<const double *>(p[0]));
    q.c1 = _mm256_loadu_pd(reinterpret_cast<const double *>(p[1]));
    q.c2 = _mm256_loadu_pd(reinterpret_cast<const double *>(p[2]));
    q.c3 = _mm256_loadu_pd(reinterpret_cast<const double *>(p[3]));
    transpose(q.c0, q.c1, q.c2, q.c3);
    return q;
}
static inline M m_finite(V x) {                            // |x| < infinity; false for NaN
    return _mm256_cmp_pd(_mm256_andnot_pd(_mm256_set1_pd(-0.0), x), _mm256_set1_pd(__builtin_inf()), _CMP_LT_OQ);
}
static inline bool m_all(M m) { return _mm256_movemask_pd(m) == 0xf; }
static inline bool m_any(M m) { return _mm256_movemask_pd(m) != 0; }
static inline M m_from_bits(unsigned b) {                  // lane t is set iff bit t of b is
    return _mm256_castsi256_pd(_mm256_cmpgt_epi64(
        _mm256_and_si256(_mm256_set1_epi64x(b), _mm256_set_epi64x(8, 4, 2, 1)), _mm256_setzero_si256()));
}
static inline Q q_sel(M m, const Q &a, const Q &b) {
    Q r;
    r.c0 = v_sel(m, a.c0, b.c0);
    r.c1 = v_sel(m, a.c1, b.c1);
    r.c2 = v_sel(m, a.c2, b.c2);
    r.c3 = v_sel(m, a.c3, b.c3);
    return r;
}

/* C[i] = C[i] + temp * A[i].  Two groups of four per iteration: their dependency chains are
   independent, so the processor overlaps them.  The last m % 4 elements take the scalar
   statement. */
__attribute__((noinline, unused)) static void axpy(long m, const qd_real &temp, const qd_real *A, qd_real *C) {
    const Q t = broadcast(temp);
    const long m4 = m & ~3L;
    long i = 0;
    for (; i + 8 <= m4; i += 8) {
        const Q r0 = q_add(load(C + i), q_mul(t, load(A + i)));
        const Q r1 = q_add(load(C + i + 4), q_mul(t, load(A + i + 4)));
        store(C + i, r0);
        store(C + i + 4, r1);
    }
    if (i < m4)
        store(C + i, q_add(load(C + i), q_mul(t, load(A + i))));
    for (long k = 0; k < (m & 3); k++)
        C[m4 + k] = C[m4 + k] + temp * A[m4 + k];
}

/* Added 2026-12-02: the inner statements of Rtrsm's Right/Lower/Transpose branch (the panel
   solve of the lower blocked Cholesky) and of its Left/Lower/NoTranspose branch (Rtrsm_omp):

        B[i] = B[i] - temp * X[i]      QD: B[i] + (-(temp * X[i])), negation exact
        B[i] = temp * B[i] */
__attribute__((noinline, unused)) static void axmy(long m, const qd_real &temp, const qd_real *X, qd_real *B) {
    const Q t = broadcast(temp);
    const long m4 = m & ~3L;
    long i = 0;
    for (; i + 8 <= m4; i += 8) {
        const Q r0 = q_add(load(B + i), q_neg(q_mul(t, load(X + i))));
        const Q r1 = q_add(load(B + i + 4), q_neg(q_mul(t, load(X + i + 4))));
        store(B + i, r0);
        store(B + i + 4, r1);
    }
    if (i < m4)
        store(B + i, q_add(load(B + i), q_neg(q_mul(t, load(X + i)))));
    for (long k = 0; k < (m & 3); k++)
        B[m4 + k] = B[m4 + k] - temp * X[m4 + k];
}

__attribute__((noinline, unused)) static void scale(long m, const qd_real &temp, qd_real *B) {
    const Q t = broadcast(temp);
    const long m4 = m & ~3L;
    long i = 0;
    for (; i + 8 <= m4; i += 8) {
        const Q r0 = q_mul(t, load(B + i));
        const Q r1 = q_mul(t, load(B + i + 4));
        store(B + i, r0);
        store(B + i + 4, r1);
    }
    if (i < m4)
        store(B + i, q_mul(t, load(B + i)));
    for (long k = 0; k < (m & 3); k++)
        B[m4 + k] = temp * B[m4 + k];
}

/* Added 2026-12-06: a register tile of Rgemm_NT_omp's main loop, 4 rows x nr columns
   (nr <= TILE_COLS), for l = 0, 1, ..., k-1:

        C(r, c) = C(r, c) + T(l, c) * A(r, l)      where mask(l, c) != 0

   Ap holds the 4 rows of A packed per l: component 0 of the 4 rows, then components 1, 2, 3.
   T(l, c) = alpha * B(c, l) is computed by the caller, four doubles per entry, at
   T + 4 * (c + l * ldt); the mask is the caller's B(c, l) != 0 at M + c + l * ldt.  Each
   lane runs the statement of axpy above, in the same l order, so the result is the same as
   that loop's; the difference is that the tile stays in registers for the whole l loop. */
static const int TILE_ROWS = 4, TILE_COLS = 3;
__attribute__((noinline, unused)) static void gemm_nt_tile(long k, const double *Ap, const double *T, const unsigned char *M, long ldt, qd_real *C, long ldc, int nr) {
    Q acc[TILE_COLS];
#pragma GCC unroll 4
    for (int c = 0; c < TILE_COLS; c++)
        if (c < nr) acc[c] = load(C + c * ldc);
    for (long l = 0; l < k; l++) {
        Q a;
        a.c0 = _mm256_loadu_pd(Ap + 16 * l);
        a.c1 = _mm256_loadu_pd(Ap + 16 * l + 4);
        a.c2 = _mm256_loadu_pd(Ap + 16 * l + 8);
        a.c3 = _mm256_loadu_pd(Ap + 16 * l + 12);
        const double *t = T + 4 * l * ldt;
        const unsigned char *mk = M + l * ldt;
#pragma GCC unroll 4
        for (int c = 0; c < TILE_COLS; c++) {
            if (c < nr && mk[c]) {
                Q tb;
                tb.c0 = _mm256_broadcast_sd(t + 4 * c);
                tb.c1 = _mm256_broadcast_sd(t + 4 * c + 1);
                tb.c2 = _mm256_broadcast_sd(t + 4 * c + 2);
                tb.c3 = _mm256_broadcast_sd(t + 4 * c + 3);
                acc[c] = q_add(acc[c], q_mul(tb, a));
            }
        }
    }
#pragma GCC unroll 4
    for (int c = 0; c < TILE_COLS; c++)
        if (c < nr) store(C + c * ldc, acc[c]);
}

} // namespace avx2
} // namespace qd_simd
#pragma GCC pop_options
#endif

/* Added 2026-12-02: the AVX-512F kernels.  Same qd_simd_ops.inc, eight lanes, mask registers.
   Only AVX-512F instructions are used (no DQ/BW/VL), so every AVX-512 CPU runs them. */
#if QD_SIMD_HAVE_AVX2
#pragma GCC push_options
#pragma GCC target("avx512f,avx2,fma")
#pragma GCC optimize("fp-contract=off")
namespace qd_simd {
namespace avx512 {

typedef __m512d V;
typedef __mmask8 M;

static inline V v_add(V a, V b) { return _mm512_add_pd(a, b); }
static inline V v_sub(V a, V b) { return _mm512_sub_pd(a, b); }
static inline V v_mul(V a, V b) { return _mm512_mul_pd(a, b); }
static inline V v_fms(V a, V b, V c) { return _mm512_fmsub_pd(a, b, c); }
static inline V v_neg(V a) {                                // sign flip, like the scalar -x
    return _mm512_castsi512_pd(_mm512_xor_epi64(_mm512_castpd_si512(a), _mm512_set1_epi64((long long)0x8000000000000000ULL)));
}
static inline V v_zero() { return _mm512_setzero_pd(); }
static inline V v_abs(V x) {
    return _mm512_castsi512_pd(_mm512_and_epi64(_mm512_castpd_si512(x), _mm512_set1_epi64(0x7fffffffffffffffLL)));
}
static inline M m_ne0(V x) { return _mm512_cmp_pd_mask(x, _mm512_setzero_pd(), _CMP_NEQ_UQ); }
static inline M m_isinf(V x) { return _mm512_cmp_pd_mask(v_abs(x), _mm512_set1_pd(__builtin_inf()), _CMP_EQ_OQ); }
static inline V v_sel(M m, V a, V b) { return _mm512_mask_blend_pd(m, a, b); }   // b where m
static inline M m_and(M a, M b) { return (M)(a & b); }
static inline M m_or(M a, M b) { return (M)(a | b); }
static inline M m_not(M a) { return (M)~a; }

#include "qd_simd_ops.inc"

/* Eight qd_real as four rows of two (r_k holds elements 2k and 2k+1) to one vector per
   component, and back.  The two-source permutation below is its own inverse. */
static inline void deinterleave(V &r0, V &r1, V &r2, V &r3) {
    const __m512i i0 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    const __m512i i1 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    const V t0 = _mm512_permutex2var_pd(r0, i0, r1), t1 = _mm512_permutex2var_pd(r0, i1, r1);
    const V u0 = _mm512_permutex2var_pd(r2, i0, r3), u1 = _mm512_permutex2var_pd(r2, i1, r3);
    r0 = _mm512_shuffle_f64x2(t0, u0, 0x44);
    r1 = _mm512_shuffle_f64x2(t0, u0, 0xEE);
    r2 = _mm512_shuffle_f64x2(t1, u1, 0x44);
    r3 = _mm512_shuffle_f64x2(t1, u1, 0xEE);
}
static inline void interleave(V &c0, V &c1, V &c2, V &c3) {
    const __m512i i0 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    const __m512i i1 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    const V t0 = _mm512_shuffle_f64x2(c0, c1, 0x44), u0 = _mm512_shuffle_f64x2(c0, c1, 0xEE);
    const V t1 = _mm512_shuffle_f64x2(c2, c3, 0x44), u1 = _mm512_shuffle_f64x2(c2, c3, 0xEE);
    c0 = _mm512_permutex2var_pd(t0, i0, t1);
    c1 = _mm512_permutex2var_pd(t0, i1, t1);
    c2 = _mm512_permutex2var_pd(u0, i0, u1);
    c3 = _mm512_permutex2var_pd(u0, i1, u1);
}
static inline Q load(const qd_real *p) {
    const double *d = reinterpret_cast<const double *>(p);
    Q q;
    q.c0 = _mm512_loadu_pd(d);
    q.c1 = _mm512_loadu_pd(d + 8);
    q.c2 = _mm512_loadu_pd(d + 16);
    q.c3 = _mm512_loadu_pd(d + 24);
    deinterleave(q.c0, q.c1, q.c2, q.c3);
    return q;
}
static inline void store(qd_real *p, Q q) {
    double *d = reinterpret_cast<double *>(p);
    interleave(q.c0, q.c1, q.c2, q.c3);
    _mm512_storeu_pd(d, q.c0);
    _mm512_storeu_pd(d + 8, q.c1);
    _mm512_storeu_pd(d + 16, q.c2);
    _mm512_storeu_pd(d + 24, q.c3);
}
static inline Q broadcast(const qd_real &a) {
    Q q;
    q.c0 = _mm512_set1_pd(a[0]);
    q.c1 = _mm512_set1_pd(a[1]);
    q.c2 = _mm512_set1_pd(a[2]);
    q.c3 = _mm512_set1_pd(a[3]);
    return q;
}

/* Added 2026-12-02 for the eight-lane F3 kernel of sdpa_newton.cpp (sdpa_f3simd.inc): */
static const int LANES = 8;
static inline V pair(const qd_real *a, const qd_real *b) {  // two qd_real, any addresses
    return _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(reinterpret_cast<const double *>(a))),
                              _mm256_loadu_pd(reinterpret_cast<const double *>(b)), 1);
}
static inline Q gather(const qd_real *const p[LANES]) {     // one qd_real per lane
    Q q;
    q.c0 = pair(p[0], p[1]);
    q.c1 = pair(p[2], p[3]);
    q.c2 = pair(p[4], p[5]);
    q.c3 = pair(p[6], p[7]);
    deinterleave(q.c0, q.c1, q.c2, q.c3);
    return q;
}
static inline M m_finite(V x) { return _mm512_cmp_pd_mask(v_abs(x), _mm512_set1_pd(__builtin_inf()), _CMP_LT_OQ); }
static inline bool m_all(M m) { return m == 0xff; }
static inline bool m_any(M m) { return m != 0; }
static inline M m_from_bits(unsigned b) { return (M)b; }
static inline Q q_sel(M m, const Q &a, const Q &b) {
    Q r;
    r.c0 = v_sel(m, a.c0, b.c0);
    r.c1 = v_sel(m, a.c1, b.c1);
    r.c2 = v_sel(m, a.c2, b.c2);
    r.c3 = v_sel(m, a.c3, b.c3);
    return r;
}

/* C[i] = C[i] + temp * A[i], eight at a time; the last m % 8 elements take the scalar statement. */
__attribute__((noinline, unused)) static void axpy(long m, const qd_real &temp, const qd_real *A, qd_real *C) {
    const Q t = broadcast(temp);
    const long m8 = m & ~7L;
    long i = 0;
    for (; i + 16 <= m8; i += 16) {
        const Q r0 = q_add(load(C + i), q_mul(t, load(A + i)));
        const Q r1 = q_add(load(C + i + 8), q_mul(t, load(A + i + 8)));
        store(C + i, r0);
        store(C + i + 8, r1);
    }
    if (i < m8)
        store(C + i, q_add(load(C + i), q_mul(t, load(A + i))));
    for (long k = 0; k < (m & 7); k++)
        C[m8 + k] = C[m8 + k] + temp * A[m8 + k];
}

/* B[i] = B[i] - temp * X[i]  (QD: B[i] + (-(temp * X[i])), negation exact) */
__attribute__((noinline, unused)) static void axmy(long m, const qd_real &temp, const qd_real *X, qd_real *B) {
    const Q t = broadcast(temp);
    const long m8 = m & ~7L;
    long i = 0;
    for (; i + 16 <= m8; i += 16) {
        const Q r0 = q_add(load(B + i), q_neg(q_mul(t, load(X + i))));
        const Q r1 = q_add(load(B + i + 8), q_neg(q_mul(t, load(X + i + 8))));
        store(B + i, r0);
        store(B + i + 8, r1);
    }
    if (i < m8)
        store(B + i, q_add(load(B + i), q_neg(q_mul(t, load(X + i)))));
    for (long k = 0; k < (m & 7); k++)
        B[m8 + k] = B[m8 + k] - temp * X[m8 + k];
}

/* B[i] = temp * B[i] */
__attribute__((noinline, unused)) static void scale(long m, const qd_real &temp, qd_real *B) {
    const Q t = broadcast(temp);
    const long m8 = m & ~7L;
    long i = 0;
    for (; i + 16 <= m8; i += 16) {
        const Q r0 = q_mul(t, load(B + i));
        const Q r1 = q_mul(t, load(B + i + 8));
        store(B + i, r0);
        store(B + i + 8, r1);
    }
    if (i < m8)
        store(B + i, q_mul(t, load(B + i)));
    for (long k = 0; k < (m & 7); k++)
        B[m8 + k] = temp * B[m8 + k];
}

/* Added 2026-12-06: the register tile of avx2::gemm_nt_tile with 8 rows x nr columns
   (nr <= TILE_COLS); Ap holds component 0 of the 8 rows, then components 1, 2, 3. */
static const int TILE_ROWS = 8, TILE_COLS = 2;
__attribute__((noinline, unused)) static void gemm_nt_tile(long k, const double *Ap, const double *T, const unsigned char *M, long ldt, qd_real *C, long ldc, int nr) {
    Q acc[TILE_COLS];
#pragma GCC unroll 4
    for (int c = 0; c < TILE_COLS; c++)
        if (c < nr) acc[c] = load(C + c * ldc);
    for (long l = 0; l < k; l++) {
        Q a;
        a.c0 = _mm512_loadu_pd(Ap + 32 * l);
        a.c1 = _mm512_loadu_pd(Ap + 32 * l + 8);
        a.c2 = _mm512_loadu_pd(Ap + 32 * l + 16);
        a.c3 = _mm512_loadu_pd(Ap + 32 * l + 24);
        const double *t = T + 4 * l * ldt;
        const unsigned char *mk = M + l * ldt;
#pragma GCC unroll 4
        for (int c = 0; c < TILE_COLS; c++) {
            if (c < nr && mk[c]) {
                Q tb;
                tb.c0 = _mm512_set1_pd(t[4 * c]);
                tb.c1 = _mm512_set1_pd(t[4 * c + 1]);
                tb.c2 = _mm512_set1_pd(t[4 * c + 2]);
                tb.c3 = _mm512_set1_pd(t[4 * c + 3]);
                acc[c] = q_add(acc[c], q_mul(tb, a));
            }
        }
    }
#pragma GCC unroll 4
    for (int c = 0; c < TILE_COLS; c++)
        if (c < nr) store(C + c * ldc, acc[c]);
}

} // namespace avx512
} // namespace qd_simd
#pragma GCC pop_options
#endif

namespace qd_simd {

/* C[i] = C[i] + temp * A[i] for i in [0, m), with the same results as that loop.
   A and C must not overlap. */
__attribute__((unused)) static inline void axpy(long m, const qd_real &temp, const qd_real *A, qd_real *C) {
#if QD_SIMD_HAVE_AVX2
    if (m >= 8 && level() >= 5) {
        avx512::axpy(m, temp, A, C);
        return;
    }
    if (m >= 4 && level() >= 2) {
        avx2::axpy(m, temp, A, C);
        return;
    }
#endif
    for (long i = 0; i < m; i++)
        C[i] = C[i] + temp * A[i];
}

/* B[i] = B[i] - temp * X[i] for i in [0, m), with the same results as that loop.
   X and B must not overlap; temp may be an element of B outside [B, B + m). */
__attribute__((unused)) static inline void axmy(long m, const qd_real &temp, const qd_real *X, qd_real *B) {
#if QD_SIMD_HAVE_AVX2
    if (m >= 8 && level() >= 5) {
        avx512::axmy(m, temp, X, B);
        return;
    }
    if (m >= 4 && level() >= 2) {
        avx2::axmy(m, temp, X, B);
        return;
    }
#endif
    for (long i = 0; i < m; i++)
        B[i] = B[i] - temp * X[i];
}

/* B[i] = temp * B[i] for i in [0, m), with the same results as that loop. */
__attribute__((unused)) static inline void scale(long m, const qd_real &temp, qd_real *B) {
#if QD_SIMD_HAVE_AVX2
    if (m >= 8 && level() >= 5) {
        avx512::scale(m, temp, B);
        return;
    }
    if (m >= 4 && level() >= 2) {
        avx2::scale(m, temp, B);
        return;
    }
#endif
    for (long i = 0; i < m; i++)
        B[i] = temp * B[i];
}

#if QD_SIMD_HAVE_AVX2
/* Added 2026-12-06: the register tile of Rgemm_NT_omp on the widest path the CPU has.
   tile_rows() is 0 when no tile kernel runs (scalar path); the packing of Ap is described
   at avx2::gemm_nt_tile. */
__attribute__((unused)) static inline int tile_rows() {
    return level() >= 5 ? avx512::TILE_ROWS : level() >= 2 ? avx2::TILE_ROWS : 0;
}
__attribute__((unused)) static inline int tile_cols() {
    return level() >= 5 ? avx512::TILE_COLS : avx2::TILE_COLS;
}
__attribute__((unused)) static inline void gemm_nt_tile(long k, const double *Ap, const double *T, const unsigned char *M, long ldt, qd_real *C, long ldc, int nr) {
    if (level() >= 5)
        avx512::gemm_nt_tile(k, Ap, T, M, ldt, C, ldc, nr);
    else
        avx2::gemm_nt_tile(k, Ap, T, M, ldt, C, ldc, nr);
}
#endif

} // namespace qd_simd

#endif
