// Optional A updates for the batched MTPL and MMTPL solvers.
// Rows of F are the T task vectors followed by the N local vectors.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

using I = std::int64_t;
using Vector = std::vector<double>;

namespace {
struct Data {
    I n, t, d, k;
    const I* task;
    const double *x, *y, *f;
};

// The effective MMTPL design is x_i times (f_task + f_local).
// Accumulate the diagonal majorizer and first gradient in the same pass.
// GCC dispatches to AVX2 on compatible x86-64 CPUs, with a generic
// version on other targets. No fast-math or reordered reductions.
template<I Width>
#if defined(__GNUC__) && __GNUC__ >= 10 && defined(__x86_64__) && defined(__GLIBC__)
__attribute__((target_clones("avx2", "default")))
#endif
void mmtpl_rows(const Data& g, const double* a, double* residual,
                 double* grad, double* bounds) {
    const I d=Width ? Width : g.d;
    std::array<double, Width> fixed;
    Vector dynamic(Width ? 0 : d);
    double* z=Width ? fixed.data() : dynamic.data();
    for (I i=0; i<g.n; ++i) {
        const I task=g.task[i]*d, local=(g.t+i)*d;
        const double* x=g.x+i*d;
        double prediction=0., scale=0.;
        for (I j=0; j<d; ++j) {
            const double b=g.f[task+j]+g.f[local+j];
            if (residual) {
                // Match the product order of design(g,a) in objective().
                prediction+=(x[j]*a[task+j])*b;
            } else {
                z[j]=x[j]*b;
                prediction+=z[j]*a[task+j];
                if (bounds) scale+=std::abs(z[j]);
            }
        }
        const double r=prediction-g.y[i];
        if (residual) {
            residual[i]=r;
        } else {
            for (I j=0; j<d; ++j) grad[task+j]+=r*z[j];
            if (bounds)
                for (I j=0; j<d; ++j) bounds[task+j]+=std::abs(z[j])*scale;
        }
    }
}

void mmtpl_pass(const Data& g, const double* a, double* residual,
                double* grad, double* bounds) {
    // Specialize the common design widths, retaining dynamic storage
    // for other feature sets. All paths reduce in feature order.
    switch (g.d) {
        case 14: return mmtpl_rows<14>(g,a,residual,grad,bounds);
        case 15: return mmtpl_rows<15>(g,a,residual,grad,bounds);
        case 17: return mmtpl_rows<17>(g,a,residual,grad,bounds);
        default: return mmtpl_rows<0>(g,a,residual,grad,bounds);
    }
}

void mmtpl_update(const Data& g, double* a, I steps, double factor, double rate) {
    Vector bound(g.t*g.d), grad(g.t*g.d), eta(g.d), norm(g.d);
    for (I pass=0; pass<steps; ++pass) {
        std::fill(grad.begin(),grad.end(),0.);
        mmtpl_pass(g,a,nullptr,grad.data(),pass ? nullptr : bound.data());
        if (!pass) {
            for (I t=0; t<g.t; ++t)
                for (I j=0; j<g.d; ++j)
                    eta[j]=std::max(eta[j],bound[t*g.d+j]);
            for (double& e:eta) e=(.5*rate)/std::max(e,1e-12);
        }
        // One step size and one group shrinkage multiplier per feature.
        std::fill(norm.begin(),norm.end(),0.);
        for (I t=0; t<g.t; ++t) {
            for (I j=0; j<g.d; ++j) {
                const I h=t*g.d+j;
                a[h]-=2.*eta[j]*grad[h];
                norm[j]+=a[h]*a[h];
            }
        }
        for (I j=0; j<g.d; ++j)
            norm[j]=std::max(1.-factor*eta[j]/std::max(std::sqrt(norm[j]),1e-15),0.);
        for (I t=0; t<g.t; ++t)
            for (I j=0; j<g.d; ++j) a[t*g.d+j]*=norm[j];
    }
}

// MTPL has a d by k basis per task. Evaluate x_i A_t once for each
// sample, then accumulate the gradient as an outer product.
template<I Rank>
#if defined(__GNUC__) && __GNUC__ >= 10 && defined(__x86_64__) && defined(__GLIBC__)
__attribute__((target_clones("avx2", "default")))
#endif
void mtpl_rows(const Data& g, const double* a, double* residual,
               double* grad, double* bounds) {
    const I k=Rank ? Rank : g.k;
    // Reuse each basis row across up to four samples of the same task.
    // The feature reduction per sample and per-task sample order do not
    // change. The projection scratch is reused for scaled loadings.
    constexpr I batch=4;
    std::array<double, Rank*batch> fixed;
    Vector dynamic(Rank ? 0 : batch*k);
    double* z=Rank ? fixed.data() : dynamic.data();
    for (I i=0; i<g.n;) {
        const I task=g.task[i], off=task*g.d*k;
        I n=1;
        while (n<batch && i+n<g.n && g.task[i+n]==task) ++n;
        const double* x=g.x+i*g.d;
        std::fill_n(z,n*k,0.);
        for (I j=0; j<g.d; ++j) {
            for (I r=0; r<n; ++r) {
                for (I h=0; h<k; ++h)
                    z[r*k+h]+=x[r*g.d+j]*a[off+j*k+h];
            }
        }
        for (I r=0; r<n; ++r) {
            double pred=0.;
            double* u=z+r*k;
            for (I h=0; h<k; ++h) {
                const double b=g.f[task*k+h]+g.f[(g.t+i+r)*k+h];
                pred+=u[h]*b;
                u[h]=b;
            }
            const double e=pred-g.y[i+r];
            if (residual) {
                residual[i+r]=e;
                continue;
            }
            if (bounds) {
                double xx=0., uu=0.;
                for (I j=0; j<g.d; ++j) xx+=x[r*g.d+j]*x[r*g.d+j];
                for (I h=0; h<k; ++h) uu+=u[h]*u[h];
                bounds[task]+=xx*uu;
            }
            for (I h=0; h<k; ++h) u[h]*=e;
        }
        if (!residual) {
            for (I j=0; j<g.d; ++j) {
                for (I r=0; r<n; ++r) {
                    for (I h=0; h<k; ++h)
                        grad[off+j*k+h]+=x[r*g.d+j]*z[r*k+h];
                }
            }
        }
        i+=n;
    }
}

void mtpl_pass(const Data& g, const double* a, double* residual,
               double* grad, double* bounds) {
    // Unroll small latent dimensions used by the benchmark. Other ranks
    // use the same loop with a runtime bound.
    switch (g.k) {
        case 3: return mtpl_rows<3>(g,a,residual,grad,bounds);
        case 5: return mtpl_rows<5>(g,a,residual,grad,bounds);
        case 7: return mtpl_rows<7>(g,a,residual,grad,bounds);
        default: return mtpl_rows<0>(g,a,residual,grad,bounds);
    }
}

void mtpl_update(const Data& g, double* a, I steps, double factor, double rate) {
    const I size=g.d*g.k;
    Vector eta(g.t), grad(g.t*size), common(size);
    for (I pass=0; pass<steps; ++pass) {
        std::fill(grad.begin(),grad.end(),0.);
        mtpl_pass(g,a,nullptr,grad.data(),pass ? nullptr : eta.data());
        if (!pass)
            for (double& e:eta) e=(.5*rate)/std::max(e+factor,1e-12);
        std::fill(common.begin(),common.end(),0.);
        for (I t=0; t<g.t; ++t)
            for (I j=0; j<size; ++j) common[j]+=a[t*size+j];
        for (double& c:common) c/=g.t+1;
        for (I t=0; t<g.t; ++t) {
            for (I j=0; j<size; ++j) {
                const I h=t*size+j;
                a[h]-=2.*eta[t]*(grad[h]+factor*(a[h]-common[j]));
            }
        }
    }
}
} // namespace

// steps = -1 requests an N-element residual vector. Otherwise out has
// the same layout as a. The Python interface checks all extents.
extern "C" int factor_block(I n, I t, I d, I k, I steps, I mmtpl,
                            const I* task, const double* x, const double* y,
                            const double* a, const double* f, double* out,
                            double factor, double rate) noexcept {
    if (n<1 || t<1 || d<1 || k<1 || steps < -1 || (mmtpl && d!=k)) return 1;
    for (I i=0; i<n; ++i)
        if (task[i]<0 || task[i]>=t) return 1;
    const Data g{n,t,d,k,task,x,y,f};
    try {
        if (steps==-1) {
            if (mmtpl) mmtpl_pass(g,a,out,nullptr,nullptr);
            else mtpl_pass(g,a,out,nullptr,nullptr);
        } else {
            std::copy_n(a,mmtpl ? t*d : t*d*k,out);
            if (mmtpl) mmtpl_update(g,out,steps,factor,rate);
            else mtpl_update(g,out,steps,factor,rate);
        }
    } catch (...) {
        return 2;
    }
    return 0;
}
