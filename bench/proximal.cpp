// Optional CPU kernel for the B update. The Python driver retains graph
// reweighting, objective checks, fallbacks and all stopping decisions.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>

using I = std::int64_t;

namespace {
// Global-only fits allocate just the task workspace. Local-only fits can
// skip the task reductions. For full fits, fuse step-size calculation with
// the local denominator pass. All variants retain the old reduction order.
// Keep the generic fallback on CPUs without AVX2.
template<bool Global, bool Local=false>
#if defined(__GNUC__) && __GNUC__ >= 10 && defined(__x86_64__) && defined(__GLIBC__)
__attribute__((target_clones("avx2", "default")))
#endif
void solve(I n, I t, I d, I m, I steps, I begin, I end,
           const I* task, const I* src, const I* dst,
           const double* weight, const double* deg, const double* z,
           const double* y, const double* f, double* out, double l1, double rate) {
    const I size=(Global ? t : t+n)*d;
    // Each sample entry is overwritten before use, only task rows accumulate.
    std::unique_ptr<double[]> eta(new double[size]), grad(new double[size]);
    std::fill_n(eta.get(),t*d,0.);
    for (I i=0; i<n; ++i) {
        const double* x=z+i*d;
        double scale=0.;
        for (I j=0; j<d; ++j) scale+=std::abs(x[j]);
        for (I j=0; j<d; ++j) {
            const double den=4.*std::abs(x[j])*scale;
            if (!Local) eta[task[i]*d+j]+=den;
            if (!Global) eta[(t+i)*d+j]=rate/std::max(den+2.*deg[t+i],1e-12);
        }
    }
    if (!Local) {
        for (I i=0; i<t; ++i)
            for (I j=0; j<d; ++j)
                eta[i*d+j]=rate/std::max(eta[i*d+j]+2.*deg[i],1e-12);
    }
    if (Global) std::fill(out+t*d,out+(t+n)*d,0.);
    if (Local) std::fill_n(out,t*d,0.);
    for (I pass=0; pass<steps; ++pass) {
        const double* v=pass ? out : f;
        if (!Local) std::fill_n(grad.get(),t*d,0.);
        for (I i=0; i<n; ++i) {
            const I local=(t+i)*d, global=task[i]*d;
            const double* x=z+i*d;
            double pred=0.;
            for (I j=0; j<d; ++j) pred+=x[j]*(v[local+j]+v[global+j]);
            const double r=2.*(pred-y[i]);
            for (I j=0; j<d; ++j) {
                if (!Global) grad[local+j]=r*x[j];
                if (!Local) grad[global+j]+=r*x[j];
            }
        }
        for (I e=0; e<m; ++e) {
            const I a=src[e]*d, b=dst[e]*d;
            const double w=weight[e];
            // Distinct feature indices never write the same cell.
            // Preserve the edge order for each feature.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
            for (I j=0; j<d; ++j) {
                const double diff=w*(v[a+j]-v[b+j]);
                grad[a+j]+=diff;
                grad[b+j]-=diff;
            }
        }
        for (I i=Local ? t*d : 0; i<size; ++i) {
            const double p=v[i]-eta[i]*grad[i];
            out[i]=std::copysign(std::max(std::abs(p)-l1*eta[i],0.),p);
        }
        if (!Global && !Local) std::fill(out+begin*d,out+end*d,0.);
    }
}
} // namespace

extern "C" int prox_step(
    I n, I t, I d, I m, I steps, I begin, I end,
    const I* task, const I* src, const I* dst,
    const double* weight, const double* deg, const double* z,
    const double* y, const double* f, double* out, double l1, double rate) {
    if (n<=0 || t<=0 || d<=0 || m<0 || steps<1 || begin<0 ||
        end<begin || end>t+n) return 1;
    for (I i=0; i<n; ++i)
        if (task[i]<0 || task[i]>=t) return 1;
    // Fall back for arbitrary freezes, older callers supplying the complete
    // graph and any edge touching the frozen block.
    bool local=begin==0 && end==t;
    bool compact=begin==t && end==t+n;
    for (I e=0; e<m; ++e) {
        if (src[e]<0 || dst[e]<0 || src[e]>=t+n || dst[e]>=t+n) return 1;
        if (src[e]>=t || dst[e]>=t) compact=false;
        if (src[e]<t || dst[e]<t) local=false;
    }
    try {
        auto fn=compact ? solve<true> : (local ? solve<false,true> : solve<false>);
        fn(n,t,d,m,steps,begin,end,task,src,dst,weight,deg,z,y,f,out,l1,rate);
    } catch (...) {
        return 2;
    }
    return 0;
}
