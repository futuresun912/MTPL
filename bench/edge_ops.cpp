// Optional edge streaming for both Python solvers. Pair weights already
// include both orientations. Optimizer and line search stay in Python.
#include <cmath>
#include <cstdint>

using I = std::int64_t;

extern "C" int edge_distances(I n, I d, I m, const I *i, const I *j,
                              const double *x, double *out) {
    for (I e=0; e<m; ++e) {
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
