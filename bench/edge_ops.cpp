// Optional edge streaming for both Python solvers. Pair weights already
// include both orientations. Optimizer and line search stay in Python.
#include <cmath>
#include <cstdint>

using I = std::int64_t;

// Each SIMD lane sums one edge in increasing coordinate order. Do not
// contract multiply-adds if comparing trajectories with the scalar build.
#if defined(__GNUC__) && __GNUC__ >= 10 && defined(__x86_64__) && !defined(MTPL_SCALAR_EDGES)
#include <immintrin.h>
#define MTPL_VECTOR_EDGES
namespace {
__attribute__((target("avx")))
inline __m256d squared(const double *a, const double *b) {
    const __m256d v=_mm256_sub_pd(_mm256_loadu_pd(a),_mm256_loadu_pd(b));
    return _mm256_mul_pd(v,v);
}

template<I D>
__attribute__((target("avx")))
int batches(I n, I dim, I m, const I *i, const I *j,
            const double *x, double *out) {
    const I d=D ? D : dim;
    for (I e=0; e<m; e+=4) {
        const double *a[4], *b[4];
        for (I p=0; p<4; ++p) {
            const I u=i[e+p], v=j[e+p];
            if (u<0 || v<0 || u>=n || v>=n) return 1;
            a[p]=x+u*d;
            b[p]=x+v*d;
        }
        __m256d sum=_mm256_setzero_pd();
        I k=0;
        for (; k+3<d; k+=4) {
            // Transpose the 4 x 4 tile of squares before accumulation.
            const __m256d s=squared(a[0]+k,b[0]+k), t=squared(a[1]+k,b[1]+k);
            const __m256d u=squared(a[2]+k,b[2]+k), v=squared(a[3]+k,b[3]+k);
            const __m256d lo=_mm256_unpacklo_pd(s,t), hi=_mm256_unpackhi_pd(s,t);
            const __m256d lo2=_mm256_unpacklo_pd(u,v), hi2=_mm256_unpackhi_pd(u,v);
            sum=_mm256_add_pd(sum,_mm256_permute2f128_pd(lo,lo2,0x20));
            sum=_mm256_add_pd(sum,_mm256_permute2f128_pd(hi,hi2,0x20));
            sum=_mm256_add_pd(sum,_mm256_permute2f128_pd(lo,lo2,0x31));
            sum=_mm256_add_pd(sum,_mm256_permute2f128_pd(hi,hi2,0x31));
        }
        for (; k<d; ++k) {
            const __m256d v=_mm256_set_pd(a[3][k]-b[3][k],a[2][k]-b[2][k],
                                          a[1][k]-b[1][k],a[0][k]-b[0][k]);
            sum=_mm256_add_pd(sum,_mm256_mul_pd(v,v));
        }
        _mm256_storeu_pd(out+e,_mm256_sqrt_pd(sum));
    }
    return 0;
}
} // namespace
#endif

extern "C" int edge_distances(I n, I d, I m, const I *i, const I *j,
                              const double *x, double *out) {
    I e=0;
#ifdef MTPL_VECTOR_EDGES
    if (m>=4 && __builtin_cpu_supports("avx")) {
        e=m-m%4;
        // Specialize the common rank-five case. Other widths use the same
        // vector loop with a runtime bound.
        if (d==5 ? batches<5>(n,d,e,i,j,x,out) : batches<0>(n,d,e,i,j,x,out)) return 1;
    }
#endif
    for (; e<m; ++e) {
        if (i[e]<0 || j[e]<0 || i[e]>=n || j[e]>=n) return 1;
        const double *a=x+i[e]*d, *b=x+j[e]*d;
        double r=0;
        for (I k=0; k<d; ++k) {
            double v=a[k]-b[k];
            r+=v*v;
        }
        out[e]=std::sqrt(r);
    }
    return 0;
}

extern "C" int edge_product(I n, I d, I m, const I *i, const I *j,
                            const double *w, const double *x, double *out) {
    for (I e=0; e<m; ++e) {
        if (i[e]<0 || j[e]<0 || i[e]>=n || j[e]>=n) return 1;
        I a=i[e]*d, b=j[e]*d;
        for (I k=0; k<d; ++k) {
            double v=w[e]*(x[a+k]-x[b+k]);
            out[a+k]+=v;
            out[b+k]-=v;
        }
    }
    return 0;
}
