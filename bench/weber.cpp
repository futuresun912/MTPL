// Optional native accelerator for the exact same modified Weiszfeld iteration.
// Each query owns a contiguous range of neighbor indices. No large tensor.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using index_t = std::int64_t;
extern "C" void weber(index_t n, index_t d, const double *theta, const double *x,
                      const index_t *ptr, const index_t *idx, const double *w,
                      double *out) {
    std::vector<double> z(d), force(d);
    for (index_t i=0; i<n; ++i) {
        std::fill(z.begin(), z.end(), 0.);
        double sum = 0;
        for (index_t j=ptr[i]; j<ptr[i+1]; ++j) {
            sum += w[j];
            const double *v=theta+idx[j]*d;
            for (index_t k=0;k<d;++k) z[k]+=w[j]*v[k];
        }
        for (auto &zk:z) zk/=sum;
        for (int it=0;it<60;++it) {
            std::fill(force.begin(), force.end(), 0.);
            double denom=0, hit=0;
            for (index_t j=ptr[i]; j<ptr[i+1]; ++j) {
                const double *v=theta+idx[j]*d;
                double norm2=0;
                for (index_t k=0;k<d;++k) {
                    const double dx=v[k]-z[k];
                    norm2 += dx*dx;
                }
                if (norm2<=1e-24) {hit+=w[j];continue;}
                double weight=w[j]/std::sqrt(norm2);
                denom+=weight;
                for (index_t k=0;k<d;++k) force[k]+=weight*(v[k]-z[k]);
            }
            double fn=0;
            for (auto f:force) fn+=f*f;
            fn=std::sqrt(fn);
            if (fn<=hit || denom==0) break;
            const double step=(1-hit/fn)/denom;
            for (index_t k=0;k<d;++k) z[k]+=force[k]*step;
            if (fn*step<1e-10) break;
        }
        out[i]=0;
        for (index_t k=0;k<d;++k) out[i]+=x[i*d+k]*z[k];
    }
}
