// Optional A updates for the batched MTPL and MMTPL solvers.
// Rows of F are the T task vectors followed by the N local vectors.
#include <algorithm>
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
void mmtpl_pass(const Data& g, const double* a, double* residual,
                double* grad, double* bounds) {
    Vector z(g.d);
    for (I i=0; i<g.n; ++i) {
        const I task=g.task[i]*g.d, local=(g.t+i)*g.d;
        const double* x=g.x+i*g.d;
        double prediction=0., scale=0.;
        for (I j=0; j<g.d; ++j) {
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
            for (I j=0; j<g.d; ++j) grad[task+j]+=r*z[j];
            if (bounds)
                for (I j=0; j<g.d; ++j) bounds[task+j]+=std::abs(z[j])*scale;
        }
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
void mtpl_rows(const Data& g, const double* a, double* residual,
               double* grad, double* bounds) {
    const I k=Rank ? Rank : g.k;
    Vector z(k), u(k);
    for (I i=0; i<g.n; ++i) {
        const I task=g.task[i], off=task*g.d*k;
        const double* x=g.x+i*g.d;
        std::fill(z.begin(),z.end(),0.);
        for (I j=0; j<g.d; ++j)
            for (I h=0; h<k; ++h) z[h]+=x[j]*a[off+j*k+h];
        double prediction=0.;
        for (I h=0; h<k; ++h) {
            u[h]=g.f[task*k+h]+g.f[(g.t+i)*k+h];
            prediction+=z[h]*u[h];
        }
        const double r=prediction-g.y[i];
        if (residual) {
            residual[i]=r;
            continue;
        }
        if (bounds) {
            double xx=0., uu=0.;
            for (I j=0; j<g.d; ++j) xx+=x[j]*x[j];
            for (double v:u) uu+=v*v;
            bounds[task]+=xx*uu;
        }
        for (double& v:u) v*=r;
        for (I j=0; j<g.d; ++j)
            for (I h=0; h<k; ++h) grad[off+j*k+h]+=x[j]*u[h];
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
