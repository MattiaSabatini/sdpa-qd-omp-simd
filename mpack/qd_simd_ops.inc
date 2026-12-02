/* qd_simd_ops.inc -- QD's qd_real arithmetic, one independent element per SIMD lane.

   Copyright (C) 2026 Mattia Sabatini

   This file lives in the bundled MPACK tree and is offered under the
   GNU Lesser General Public License version 3, like the files around it. */
/* NEW FILE (LGPL-3; this file is LGPL-3 like the MPACK tree it lives in), 2026-12-02,
   sdpa-qd-omp-simd: no upstream file corresponds to it.

   Included by qd_simd.h once per vector width, inside a namespace that defines the vector
   type V, the lane-mask type M and the primitives

       v_add v_sub v_mul        one IEEE binary64 operation per lane, never fused
       v_fms(a, b, c)           a*b - c with one rounding (the exact product error)
       v_neg v_zero             sign flip; +0.0
       m_ne0(x)                 x != 0.0 per lane, true for NaN (C's != on doubles)
       m_isinf(x)               |x| == infinity per lane
       v_sel(m, a, b)           b in the lanes of m, a elsewhere
       m_and m_or m_not         lane-mask logic

   Every function below transcribes, operation for operation, the inline code of QD 2.3
   (qd/inline.h, qd/qd_inline.h) for the configuration this project builds with: sloppy
   qd_real addition (no QD_IEEE_ADD) and sloppy multiplication (QD_SLOPPY_MUL).  The only
   substitution is in two_prod: QD computes the error of a binary64 product with Dekker's
   split unless QD_FMS is defined, these functions always with one fused multiply-subtract.
   Both return the EXACT error, so the bits agree for every product that neither overflows
   nor underflows into the subnormal range.

   qd::renorm branches on whether intermediate components are zero.  Here every lane follows
   its own branch: the branch tree of renorm is equivalent to a running index k (the
   component being accumulated) that advances when the error of a quick_two_sum is nonzero,
   so each step performs ONE quick_two_sum on the component selected by k, exactly as the
   scalar code does, and blends the results into place per lane. */

static inline V quick_two_sum(V a, V b, V &err) {
    const V s = v_add(a, b);
    err = v_sub(b, v_sub(s, a));
    return s;
}

static inline V two_sum(V a, V b, V &err) {
    const V s = v_add(a, b);
    const V bb = v_sub(s, a);
    err = v_add(v_sub(a, v_sub(s, bb)), v_sub(b, bb));
    return s;
}

static inline V two_prod(V a, V b, V &err) {
    const V p = v_mul(a, b);
    err = v_fms(a, b, p);
    return p;
}

static inline void three_sum(V &a, V &b, V &c) {
    V t1, t2, t3;
    t1 = two_sum(a, b, t2);
    a = two_sum(c, t1, t3);
    b = two_sum(t2, t3, c);
}

static inline void three_sum2(V &a, V &b, V &c) {
    V t1, t2, t3;
    t1 = two_sum(a, b, t2);
    a = two_sum(c, t1, t3);
    b = v_add(t2, t3);
}

/* qd::renorm(c0, c1, c2, c3, c4) */
static inline void renorm(V &c0, V &c1, V &c2, V &c3, V c4) {
    const V i0 = c0, i1 = c1, i2 = c2, i3 = c3;
    const M inf = m_isinf(c0);              // QD returns at once, leaving c0..c3 unchanged
    V s0, s1, s2 = v_zero(), s3 = v_zero(), n, e;

    s0 = quick_two_sum(c3, c4, c4);
    s0 = quick_two_sum(c2, s0, c3);
    s0 = quick_two_sum(c1, s0, c2);
    c0 = quick_two_sum(c0, s0, c1);
    s0 = c0;
    s1 = c1;

    // k = 1 if s1 != 0, else 0.  Step c2 (k in {0, 1}).
    const M a1 = m_ne0(s1);
    n = quick_two_sum(v_sel(a1, s0, s1), c2, e);
    s0 = v_sel(a1, n, s0);
    s1 = v_sel(a1, e, n);
    s2 = v_sel(a1, s2, e);
    M nz = m_ne0(e);
    const M b0 = m_and(m_not(a1), m_not(nz));
    const M b1 = m_or(m_and(m_not(a1), nz), m_and(a1, m_not(nz)));
    const M b2 = m_and(a1, nz);

    // Step c3 (k in {0, 1, 2}).
    n = quick_two_sum(v_sel(b2, v_sel(b1, s0, s1), s2), c3, e);
    s0 = v_sel(b0, s0, n);
    s1 = v_sel(b1, v_sel(b0, s1, e), n);
    s2 = v_sel(b2, v_sel(b1, s2, e), n);
    s3 = v_sel(b2, s3, e);
    nz = m_ne0(e);
    const M k0 = m_and(b0, m_not(nz));
    const M k1 = m_or(m_and(b1, m_not(nz)), m_and(b0, nz));
    const M k2 = m_or(m_and(b2, m_not(nz)), m_and(b1, nz));
    const M k3 = m_and(b2, nz);

    // Step c4 (k in {0, 1, 2, 3}); for k == 3 QD adds c4 to s3 without an error term.
    n = quick_two_sum(v_sel(k2, v_sel(k1, s0, s1), s2), c4, e);
    const V p3 = v_add(s3, c4);
    s0 = v_sel(k0, s0, n);
    s1 = v_sel(k1, v_sel(k0, s1, e), n);
    s2 = v_sel(k2, v_sel(k1, s2, e), n);
    s3 = v_sel(k3, v_sel(k2, s3, e), p3);

    c0 = v_sel(inf, s0, i0);
    c1 = v_sel(inf, s1, i1);
    c2 = v_sel(inf, s2, i2);
    c3 = v_sel(inf, s3, i3);
}

struct Q {
    V c0, c1, c2, c3;
};

static inline Q q_neg(const Q &a) {
    Q r;
    r.c0 = v_neg(a.c0);
    r.c1 = v_neg(a.c1);
    r.c2 = v_neg(a.c2);
    r.c3 = v_neg(a.c3);
    return r;
}

/* qd_real::sloppy_add(a, b), i.e. a + b */
static inline Q q_add(const Q &a, const Q &b) {
    V s0, s1, s2, s3, t0, t1, t2, t3, v0, v1, v2, v3, u0, u1, u2, u3, w0, w1, w2, w3;
    s0 = v_add(a.c0, b.c0);
    s1 = v_add(a.c1, b.c1);
    s2 = v_add(a.c2, b.c2);
    s3 = v_add(a.c3, b.c3);
    v0 = v_sub(s0, a.c0);
    v1 = v_sub(s1, a.c1);
    v2 = v_sub(s2, a.c2);
    v3 = v_sub(s3, a.c3);
    u0 = v_sub(s0, v0);
    u1 = v_sub(s1, v1);
    u2 = v_sub(s2, v2);
    u3 = v_sub(s3, v3);
    w0 = v_sub(a.c0, u0);
    w1 = v_sub(a.c1, u1);
    w2 = v_sub(a.c2, u2);
    w3 = v_sub(a.c3, u3);
    u0 = v_sub(b.c0, v0);
    u1 = v_sub(b.c1, v1);
    u2 = v_sub(b.c2, v2);
    u3 = v_sub(b.c3, v3);
    t0 = v_add(w0, u0);
    t1 = v_add(w1, u1);
    t2 = v_add(w2, u2);
    t3 = v_add(w3, u3);
    s1 = two_sum(s1, t0, t0);
    three_sum(s2, t0, t1);
    three_sum2(s3, t0, t2);
    t0 = v_add(v_add(t0, t1), t3);
    renorm(s0, s1, s2, s3, t0);
    Q r;
    r.c0 = s0;
    r.c1 = s1;
    r.c2 = s2;
    r.c3 = s3;
    return r;
}

/* qd_real::sloppy_mul(a, b), i.e. a * b (the operand order matters: QD's sums are not
   symmetric in a and b) */
static inline Q q_mul(const Q &a, const Q &b) {
    V p0, p1, p2, p3, p4, p5, q0, q1, q2, q3, q4, q5, t0, t1, s0, s1, s2;
    p0 = two_prod(a.c0, b.c0, q0);
    p1 = two_prod(a.c0, b.c1, q1);
    p2 = two_prod(a.c1, b.c0, q2);
    p3 = two_prod(a.c0, b.c2, q3);
    p4 = two_prod(a.c1, b.c1, q4);
    p5 = two_prod(a.c2, b.c0, q5);
    three_sum(p1, p2, q0);
    three_sum(p2, q1, q2);
    three_sum(p3, p4, p5);
    s0 = two_sum(p2, p3, t0);
    s1 = two_sum(q1, p4, t1);
    s2 = v_add(q2, p5);
    s1 = two_sum(s1, t0, t0);
    s2 = v_add(s2, v_add(t0, t1));
    // s1 += a[0]*b[3] + a[1]*b[2] + a[2]*b[1] + a[3]*b[0] + q0 + q3 + q4 + q5, left to right
    V o = v_add(v_mul(a.c0, b.c3), v_mul(a.c1, b.c2));
    o = v_add(o, v_mul(a.c2, b.c1));
    o = v_add(o, v_mul(a.c3, b.c0));
    o = v_add(o, q0);
    o = v_add(o, q3);
    o = v_add(o, q4);
    o = v_add(o, q5);
    s1 = v_add(s1, o);
    renorm(p0, p1, s0, s1, s2);
    Q r;
    r.c0 = p0;
    r.c1 = p1;
    r.c2 = s0;
    r.c3 = s1;
    return r;
}
