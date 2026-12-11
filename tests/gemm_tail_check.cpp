/* Regression test for partial Cholesky update tiles.
   Distributed under the GNU General Public License version 3 or later; see LICENSE. */
/* NEW FILE (GPLv3 or later), 2026-12-11: compare the production update with its scalar reference. */
#include <mblas_qd.h>
#include <cstdio>
#include <cstring>
#include <vector>

extern void Rgemm_NT_omp(mpackint, mpackint, mpackint, qd_real, qd_real *, mpackint, qd_real *, mpackint, qd_real, qd_real *, mpackint);

static qd_real value(size_t i) {
    if (i % 11 == 0) return qd_real(-0.0);
    if (i % 13 == 0) return qd_real(0.0);
    return qd_real((int)(i % 29) - 14) / qd_real(11 + (int)(i % 5));
}

int main() {
    size_t elements = 0;
    int cases = 0;
    for (mpackint m : {64,65,66,67,68,69,70,71,127,129})
        for (mpackint n : {4,5,6,7,8,17})
            for (mpackint k : {128,137})
                for (int pad : {0,1}) {
                    const mpackint lda = m + 3*pad, ldb = n + 2*pad, ldc = m + 5*pad;
                    std::vector<qd_real> a(lda*k), b(ldb*k), c(ldc*n);
                    for (size_t i = 0; i < a.size(); ++i) a[i] = value(i+7);
                    for (size_t i = 0; i < b.size(); ++i) b[i] = value(2*i+1);
                    for (size_t i = 0; i < c.size(); ++i) c[i] = value(i+11);
                    std::vector<qd_real> ref = c;
                    const qd_real alpha = pad ? qd_real(2)/qd_real(3) : qd_real(-1);
                    const qd_real beta = pad ? qd_real(0) : qd_real(1);
                    for (mpackint j = 0; j < n; ++j) {
                        if (beta == 0.0)
                            for (mpackint i = 0; i < m; ++i) ref[i+j*ldc] = 0.0;
                        for (mpackint l = 0; l < k; ++l) {
                            if (b[j+l*ldb] == 0.0) continue;
                            const qd_real v = alpha * b[j+l*ldb];
                            for (mpackint i = 0; i < m; ++i)
                                ref[i+j*ldc] = ref[i+j*ldc] + v*a[i+l*lda];
                        }
                    }
                    Rgemm_NT_omp(m,n,k,alpha,a.data(),lda,b.data(),ldb,beta,c.data(),ldc);
                    if (std::memcmp(c.data(),ref.data(),c.size()*sizeof(qd_real))) {
                        std::fprintf(stderr,"Mismatch m=%ld n=%ld k=%ld pad=%d\n",
                                     (long)m,(long)n,(long)k,pad);
                        return 1;
                    }
                    ++cases;
                    elements += c.size();
                }
    std::printf("%d cases, %zu elements including padding: bit-identical\n", cases, elements);
}
