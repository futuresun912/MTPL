// Optional posterior covariance update for the 14-column Computer design.
// Eight independent systems per block, with SIMD across students.
#include <algorithm>
#include <cstdint>

namespace {
constexpr int D = 14, K = 8;
}

extern "C" int rating_cov(std::int64_t n, const double* in, double* out) {
    for (std::int64_t start = 0; start < n; start += K) {
        const int width = std::min<std::int64_t>(K, n-start);
        alignas(64) double a[D][D][K], c[D][D][K];
        // Fill any unused lanes from a real SPD matrix, never store them.
        for (int i=0; i<D; ++i)
            for (int j=0; j<=i; ++j)
                for (int b=0; b<K; ++b)
                    a[i][j][b] = in[((start+(b<width ? b : 0))*D+i)*D+j];

        // A = L diag(d) L^T. Store reciprocal pivots on the diagonal.
        for (int k=0; k<D; ++k) {
            for (int b=0; b<K; ++b) {
                if (!(a[k][k][b] > 0.)) return 1;
                a[k][k][b] = 1./a[k][k][b];
            }
            for (int i=k+1; i<D; ++i) {
                double l[K];
                for (int b=0; b<K; ++b) l[b] = a[i][k][b]*a[k][k][b];
                for (int j=i; j<D; ++j)
                    for (int b=0; b<K; ++b) a[j][i][b] -= l[b]*a[j][k][b];
                for (int b=0; b<K; ++b) a[i][k][b] = l[b];
            }
        }
        // Invert by bordering from the last column. With C the trailing
        // inverse, the new column below the diagonal equals -C L[k+1:,k].
        for (int k=D-1; k>=0; --k) {
            for (int j=k+1; j<D; ++j) {
                for (int b=0; b<K; ++b) c[j][k][b] = 0.;
                for (int i=k+1; i<D; ++i)
                    for (int b=0; b<K; ++b) c[j][k][b] -= a[i][k][b]*c[j][i][b];
                for (int b=0; b<K; ++b) c[k][j][b] = c[j][k][b];
            }
            for (int b=0; b<K; ++b) c[k][k][b] = a[k][k][b];
            for (int i=k+1; i<D; ++i)
                for (int b=0; b<K; ++b) c[k][k][b] -= a[i][k][b]*c[k][i][b];
        }
        for (int i=0; i<D; ++i)
            for (int j=0; j<D; ++j)
                for (int b=0; b<width; ++b)
                    out[((start+b)*D+i)*D+j] = c[i][j][b];
    }
    return 0;
}
