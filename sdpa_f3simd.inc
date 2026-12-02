/* -------------------------------------------------------------

This file is a component of SDPA
Copyright (C) 2026 Mattia Sabatini

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

------------------------------------------------------------- */
/* NEW FILE (GPLv2 or later), 2026-12-02, sdpa-qd-omp-simd: no upstream file corresponds to it.

   F3 Schur-complement entries, one entry per SIMD lane.  Included by sdpa_newton.cpp once
   per vector width, inside a namespace that provides LANES, V, M, Q, the lane-by-lane qd_real
   arithmetic of mpack/qd_simd.h and its gather/broadcast/store helpers.

   In compute_bMat_dense_SDP every entry (i, j) of one row i is an F3 contraction against the
   SAME sparse Ai: calF3's inner loop runs over Ai's nonzeros, and only the outer loop (Aj's
   nonzeros alpha, beta, value1) and the gathered operands depend on j.  calF3xN computes the
   entries of LANES different j's together, one per lane:
     - the inner loop over Ai is shared (gamma, delta and value2 are broadcast);
     - each lane gathers its own invZ[delta + n*beta] and X[alpha + n*gamma];
     - lanes whose Aj is shorter are masked: their accumulator is left untouched;
     - the second pass (alpha != beta) is masked per lane in the same way.

   SAME RESULTS.  Each lane performs, for its own entry, exactly calF3's sequence: sum starts
   at 0; every term is (value2 * z) * x with QD's sloppy product (a = left operand); sum += term
   with QD's sloppy addition; then ret += value1 * sum; passes and terms in calF3's order.
   calF3 itself takes unitMul for +-1 coefficients, which gives the bits of the product (see
   the comment above calF3); here the coefficient product takes the same renorm form when
   value2 is +-1 and every lane's z qualifies, and QD's product otherwise, and value1 * sum is
   always QD's product.  The only substitution is the one of mpack/qd_simd.h: the exact error
   of a binary64 product by one fmsub.  Nothing is summed across lanes.  SDPA_F3_CHECK=1
   recomputes every batched entry with calF3 and aborts on the first differing bit. */

// value2 * z, lane by lane.
static inline Q coef_mul(int kind2, const Q &v2, const Q &z) {
    if (kind2 != 0) {
        const M nz = m_and(m_and(m_ne0(z.c0), m_ne0(z.c1)), m_and(m_ne0(z.c2), m_ne0(z.c3)));
        const M fin = m_and(m_and(m_finite(z.c0), m_finite(z.c1)), m_and(m_finite(z.c2), m_finite(z.c3)));
        if (m_all(m_and(nz, fin))) {
            Q u = (kind2 < 0) ? q_neg(z) : z;
            renorm(u.c0, u.c1, u.c2, u.c3, v_zero());
            return u;
        }
    }
    return q_mul(v2, z);
}

// One inner pass of calF3: sum over Ai of (value2 * invZ[d + zoff]) * X[xoff + nX*g].
// First pass: zoff = nZ*beta, xoff = alpha.  Second pass: zoff = nZ*alpha, xoff = beta.
static inline Q pass(const SparseMatrix &Ai, const qd_real *Ze, const qd_real *Xe, const long long nX,
                     const long long zoff[LANES], const long long xoff[LANES]) {
    Q sum = broadcast(qd_real(0.0));
    const qd_real *pz[LANES], *px[LANES];
    for (int index2 = 0; index2 < Ai.NonZeroCount; ++index2) {
        const long long gamma = Ai.row_index[index2];
        const long long delta = Ai.column_index[index2];
        const qd_real &value2 = Ai.sp_ele[index2];
        const int kind2 = unitKind(value2);
        const Q v2 = broadcast(value2);
        for (int t = 0; t < LANES; ++t) {
            pz[t] = Ze + (zoff[t] + delta);
            px[t] = Xe + (xoff[t] + nX * gamma);
        }
        sum = q_add(sum, q_mul(coef_mul(kind2, v2, gather(pz)), gather(px)));
        if (gamma != delta) {
            for (int t = 0; t < LANES; ++t) {
                pz[t] = Ze + (zoff[t] + gamma);
                px[t] = Xe + (xoff[t] + nX * delta);
            }
            sum = q_add(sum, q_mul(coef_mul(kind2, v2, gather(pz)), gather(px)));
        }
    }
    return sum;
}

// out[t] = calF3(X, invZ, Ai, *Aj[t]) for t < nl (1 <= nl <= LANES), bit for bit.
__attribute__((noinline)) static void calF3xN(qd_real *out, const int nl, const DenseMatrix &X, const DenseMatrix &invZ,
                                              const SparseMatrix &Ai, SparseMatrix *const *Aj) {
    const long long nX = X.nCol;
    const long long nZ = invZ.nCol;
    const qd_real *Xe = X.de_ele;
    const qd_real *Ze = invZ.de_ele;
    static const qd_real zero(0.0);
    int nnz[LANES];
    int maxnnz = 0;
    for (int t = 0; t < LANES; ++t) {
        nnz[t] = (t < nl) ? Aj[t]->NonZeroCount : 0;
        if (nnz[t] > maxnnz) maxnnz = nnz[t];
    }
    Q ret = broadcast(qd_real(0.0));
    for (int p = 0; p < maxnnz; ++p) {
        long long al[LANES], be[LANES], zb[LANES], za[LANES];
        const qd_real *pv[LANES];
        unsigned act = 0, offd = 0;
        for (int t = 0; t < LANES; ++t) {
            if (p < nnz[t]) {
                const SparseMatrix &A = *Aj[t];
                al[t] = A.row_index[p];
                be[t] = A.column_index[p];
                pv[t] = &A.sp_ele[p];
                act |= 1u << t;
                if (al[t] != be[t]) offd |= 1u << t;   // calF3 runs the second pass
            } else {                                    // masked lane: harmless operands
                al[t] = be[t] = 0;
                pv[t] = &zero;
            }
            zb[t] = nZ * be[t];
            za[t] = nZ * al[t];
        }
        const Q v1 = gather(pv);
        {
            const Q sum = pass(Ai, Ze, Xe, nX, zb, al);
            ret = q_sel(m_from_bits(act), ret, q_add(ret, q_mul(v1, sum)));
        }
        if (offd) {
            const Q sum = pass(Ai, Ze, Xe, nX, za, be);
            ret = q_sel(m_from_bits(offd), ret, q_add(ret, q_mul(v1, sum)));
        }
    }
    qd_real r[LANES];
    store(r, ret);
    for (int t = 0; t < nl; ++t)
        out[t] = r[t];
}
