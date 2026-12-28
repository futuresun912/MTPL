// Optional CPU kernel for the B update. The Python driver retains graph
// reweighting, objective checks, fallbacks and all stopping decisions.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using I = std::int64_t;

extern "C" int prox_step(
    I n, I t, I d, I m, I steps, I begin, I end,
    const I* task, const I* src, const I* dst,
    const double* weight, const double* deg, const double* z,
    const double* y, const double* f, double* out, double l1, double rate) {
    if (n <= 0 || t <= 0 || d <= 0 || steps < 1 || begin < 0 ||
        end < begin || end > t+n) return 1;
    const I size = (t+n)*d;
    std::vector<double> eta(size), grad(size);
    for (I i=0; i<n; ++i) {
        if (task[i] < 0 || task[i] >= t) return 1;
        const double* x = z+i*d;
        double scale=0.;
        for (I j=0; j<d; ++j) scale += std::abs(x[j]);
        for (I j=0; j<d; ++j) {
            const double den=4.*std::abs(x[j])*scale;
            eta[(t+i)*d+j]=den;
            eta[task[i]*d+j]+=den;
        }
    }
    for (I i=0; i<t+n; ++i)
        for (I j=0; j<d; ++j)
            eta[i*d+j]=rate/std::max(eta[i*d+j]+2.*deg[i],1e-12);
    for (I e=0; e<m; ++e)
        if (src[e]<0 || dst[e]<0 || src[e]>=t+n || dst[e]>=t+n) return 1;
    for (I pass=0; pass<steps; ++pass) {
        const double* v = pass ? out : f;
        std::fill(grad.begin(),grad.begin()+t*d,0.);
        for (I i=0; i<n; ++i) {
            const I local=(t+i)*d, global=task[i]*d;
            const double* x=z+i*d;
            double pred=0.;
            for (I j=0; j<d; ++j) pred+=x[j]*(v[local+j]+v[global+j]);
            const double r=2.*(pred-y[i]);
            for (I j=0; j<d; ++j) {
                grad[local+j]=r*x[j];
                grad[global+j]+=r*x[j];
            }
        }
        for (I e=0; e<m; ++e) {
            const I a=src[e]*d, b=dst[e]*d;
            for (I j=0; j<d; ++j) {
                const double diff=weight[e]*(v[a+j]-v[b+j]);
                grad[a+j]+=diff;
                grad[b+j]-=diff;
            }
        }
        for (I i=0; i<size; ++i) {
            const double p=v[i]-eta[i]*grad[i];
            out[i]=std::copysign(std::max(std::abs(p)-l1*eta[i],0.),p);
        }
        std::fill(out+begin*d,out+end*d,0.);
    }
    return 0;
}
