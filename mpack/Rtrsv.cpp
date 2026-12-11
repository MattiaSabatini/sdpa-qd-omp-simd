/*************************************************************************
 *
 * DO NOT ALTER OR REMOVE COPYRIGHT NOTICES OR THIS FILE HEADER.
 * 
 * Copyright 2008 by Nakata, Maho
 * 
 * $Id: Rtrsv.cpp,v 1.4 2009/09/24 07:25:57 nakatamaho Exp $ 
 *
 * MPACK - multiple precision arithmetic library
 *
 * This file is part of MPACK.
 *
 * MPACK is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License version 3
 * only, as published by the Free Software Foundation.
 *
 * MPACK is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License version 3 for more details
 * (a copy is included in the LICENSE file that accompanied this code).
 *
 * You should have received a copy of the GNU Lesser General Public License
 * version 3 along with MPACK.  If not, see
 * <http://www.gnu.org/licenses/lgpl.html>
 * for a copy of the LGPLv3 License.
 *
 ************************************************************************/
/*
Copyright (c) 1992-2007 The University of Tennessee.  All rights reserved.

$COPYRIGHT$

Additional copyrights may follow

$HEADER$

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

- Redistributions of source code must retain the above copyright
  notice, this list of conditions and the following disclaimer. 
  
- Redistributions in binary form must reproduce the above copyright
  notice, this list of conditions and the following disclaimer listed
  in this license in the documentation and/or other materials
  provided with the distribution.
  
- Neither the name of the copyright holders nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.
  
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT  
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT 
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT  
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE. 
*/

/*
Based on http://www.netlib.org/blas/dtrsv.f
Rtrsv solves one of the systems of equations
 A*x = b, or A'*x = b,
where b and x are n element vectors and A is an n by n unit, or
non-unit, upper or lower triangular matrix.
*/

/* MODIFIED from upstream (LGPL-3 4a notice), 2026-12-11: use QD SIMD for
   independent updates in lower-triangular forward and backward substitution. */
#include <mblas_qd.h>
#include "qd_simd.h"
#if QD_SIMD_HAVE_AVX2
__attribute__((target("avx2,fma"), optimize("fp-contract=off"), noinline))
static void backward4(long n, const qd_real *a, long lda, qd_real *x, bool nounit) {
    using namespace qd_simd::avx2;
    long end = n;
    for (; end >= 4; end -= 4) {
        const long j = end - 4;
        // Each lane owns one column. Subtract already-solved terms in scalar order.
        Q acc = load(x + j);
        for (long i = n - 1; i >= end; --i) {
            const qd_real *p = a + i + j * lda;
            const qd_real *ptr[4] = {p, p + lda, p + 2 * lda, p + 3 * lda};
            acc = q_add(acc, q_neg(q_mul(gather(ptr), broadcast(x[i]))));
        }
        store(x + j, acc);
        // Within the group, later columns must finish before earlier ones.
        for (long c = end - 1; c >= j; --c) {
            qd_real sum = x[c];
            for (long i = end - 1; i > c; --i)
                sum = sum - a[i + c * lda] * x[i];
            x[c] = nounit ? sum / a[c + c * lda] : sum;
        }
    }
    for (long c = end - 1; c >= 0; --c) {
        qd_real sum = x[c];
        for (long i = n - 1; i > c; --i)
            sum = sum - a[i + c * lda] * x[i];
        x[c] = nounit ? sum / a[c + c * lda] : sum;
    }
}
#endif

void
Rtrsv(const char *uplo, const char *trans, const char *diag, mpackint n,
    qd_real * A, mpackint lda, qd_real * x, mpackint incx)
{
    mpackint ix, jx, kx;

    qd_real Zero = 0.0;

    qd_real temp;

//Test the input parameters.
    mpackint info = 0;

    if (!Mlsame_qd(uplo, "U") && !Mlsame_qd(uplo, "L"))
	info = 1;
    else if (!Mlsame_qd(trans, "N") && !Mlsame_qd(trans, "T") && !Mlsame_qd(trans, "C"))
	info = 2;
    else if (!Mlsame_qd(diag, "U") && !Mlsame_qd(diag, "N"))
	info = 3;
    else if (n < 0)
	info = 4;
    else if (lda < max((mpackint) 1, n))
	info = 6;
    else if (incx == 0)
	info = 8;
    if (info != 0) {
	Mxerbla_qd("Rtrsv ", info);
	return;
    }
    //quick return if possible.
    if (n == 0)
	return;

    mpackint nounit = Mlsame_qd(diag, "N");

    //set up the start point in x if the increment is not unity. this
    //will be (n-1)*incx too small for descending loops.
    if (incx <= 0)
	kx = (1 - n) * incx;
    else
	kx = 0;

    //start the operations. in this version the elements of a are
    //accessed sequentially with one pass through A.
    if (Mlsame_qd(trans, "N")) {
	//form  x := inv(A)*x.
	if (Mlsame_qd(uplo, "U")) {
	    jx = kx + (n - 1) * incx;
	    for (mpackint j = n - 1; j >= 0; j--) {
		if (x[jx] != Zero) {
		    if (nounit)
			x[jx] = x[jx] / A[j + j * lda];
		    temp = x[jx];
		    ix = jx;
		    for (mpackint i = j - 1; i >= 0; i--) {
			ix = ix - incx;
			x[ix] = x[ix] - temp * A[i + j * lda];
		    }
		}
		jx = jx - incx;
	    }
	} else {
	    jx = kx;
	    for (mpackint j = 0; j < n; j++) {
		if (x[jx] != Zero) {
		    if (nounit)
			x[jx] = x[jx] / A[j + j * lda];
		    temp = x[jx];
		    if (incx == 1) {
			if (j + 1 < n)
			    qd_simd::axmy(n - j - 1, temp, A + j * lda + j + 1, x + j + 1);
		    } else {
			ix = jx;
			for (mpackint i = j + 1; i < n; i++) {
			    ix += incx;
			    x[ix] = x[ix] - temp * A[i + j * lda];
			}
		    }
		}
		jx = jx + incx;
	    }
	}
    } else {
	//form x := inv(A')*x.
	if (Mlsame_qd(uplo, "U")) {
	    jx = kx;
	    for (mpackint j = 0; j < n; j++) {
		ix = kx;
		temp = x[jx];
		for (mpackint i = 0; i <= j - 1; i++) {
		    temp = temp - A[i + j * lda] * x[ix];
		    ix = ix + incx;
		}
		if (nounit)
		    temp = temp / A[j + j * lda];
		x[jx] = temp;
		jx = jx + incx;
	    }
	} else {
	    kx = kx + (n - 1) * incx;
#if QD_SIMD_HAVE_AVX2
            if (incx == 1 && n >= 64 && qd_simd::level() >= 2) {
                backward4(n, A, lda, x, nounit);
                return;
            }
#endif
	    jx = kx;
	    for (mpackint j = n - 1; j >= 0; j--) {
		ix = kx;
		temp = x[jx];
		for (mpackint i = n - 1; i >= j + 1; i--) {
		    temp = temp - A[i + j * lda] * x[ix];
		    ix = ix - incx;
		}
		if (nounit)
		    temp = temp / A[j + j * lda];
		x[jx] = temp;
		jx = jx - incx;
	    }
	}
    }
}
