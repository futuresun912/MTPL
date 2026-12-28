// Optional single-threaded accelerator for modified Weiszfeld prediction.
// Each query owns a contiguous range of neighbors. Keep all ties.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

using index_t = std::int64_t;
namespace {
struct Query {
    index_t d, count;
    const double *theta;
    const index_t *idx;
    const double *w;
    const double *row(index_t j) const { return theta+idx[j]*d; }
};

inline double weight(double norm2, double w, double& hit, double& denom) {
    if (norm2<=1e-24) {
        hit+=w;
        return 0.;
    }
    const double a=w/std::sqrt(norm2);
    denom+=a;
    return a;
}

// Five independent sums expose parallel operations across neighbors while
// retaining the original order of additions within each distance.
void five(const Query& q, const double* z, double* force, double& hit, double& denom) {
    const double *a=q.row(0), *b=q.row(1), *c=q.row(2), *d=q.row(3), *e=q.row(4);
    double u=0.,v=0.,w=0.,s=0.,t=0.;
    for (index_t k=0;k<q.d;++k) {
        const double m=z[k], f=a[k]-m, g=b[k]-m, h=c[k]-m, i=d[k]-m, j=e[k]-m;
        u+=f*f;
        v+=g*g;
        w+=h*h;
        s+=i*i;
        t+=j*j;
    }
    u=weight(u,q.w[0],hit,denom);
    v=weight(v,q.w[1],hit,denom);
    w=weight(w,q.w[2],hit,denom);
    s=weight(s,q.w[3],hit,denom);
    t=weight(t,q.w[4],hit,denom);
    for (index_t k=0;k<q.d;++k) {
        const double m=z[k];
        force[k]=u*(a[k]-m)+v*(b[k]-m)+w*(c[k]-m)+s*(d[k]-m)+t*(e[k]-m);
    }
}

void general(const Query& q, const double* z, double* force, double& hit, double& denom) {
    std::fill_n(force,q.d,0.);
    for (index_t j=0; j<q.count; ++j) {
        const double *v=q.row(j);
        double norm2=0;
        for (index_t k=0;k<q.d;++k) {
            const double dx=v[k]-z[k];
            norm2+=dx*dx;
        }
        const double a=weight(norm2,q.w[j],hit,denom);
        if (a!=0.)
            for (index_t k=0;k<q.d;++k) force[k]+=a*(v[k]-z[k]);
    }
}

// If all slopes and the current iterate match bit-for-bit, subsequent
// nonzero differences can occur only in the last coordinate.
void last_only(const Query& q, double& z, int remaining) {
    for (int it=0; it<remaining; ++it) {
        double hit=0., denom=0., f=0.;
        for (index_t j=0; j<q.count; ++j) {
            const double delta=q.row(j)[q.d-1]-z;
            f+=weight(delta*delta,q.w[j],hit,denom)*delta;
        }
        const double fn=std::sqrt(f*f);
        if (fn<=hit || denom==0) break;
        const double step=(1-hit/fn)/denom;
        z+=f*step;
        if (fn*step<1e-10) break;
    }
}

void solve(const Query& q, double* z, double* force) {
    std::fill_n(z,q.d,0.);
    const auto width=(q.d-1)*sizeof(double);
    bool equal=true, constant=true;
    double sum=0.;
    for (index_t j=0; j<q.count; ++j) {
        sum+=q.w[j];
        const double *v=q.row(j);
        if (equal && j>0) {
            equal=!std::memcmp(v,q.row(0),width);
            constant=constant && v[q.d-1]==q.row(0)[q.d-1];
        }
        for (index_t k=0;k<q.d;++k) z[k]+=q.w[j]*v[k];
    }
    for (index_t k=0;k<q.d;++k) z[k]/=sum;
    if (equal && constant) {
        // With identical neighbors the rounded weighted mean may differ
        // slightly from a training vector. Keep it if every neighbor hits.
        double norm2=0.;
        for (index_t k=0;k<q.d;++k) {
            const double dx=q.row(0)[k]-z[k];
            norm2+=dx*dx;
        }
        if (norm2<=1e-24) return;
    }
    for (int it=0; it<60; ++it) {
        if (equal && !std::memcmp(z,q.row(0),width)) {
            last_only(q,z[q.d-1],60-it);
            break;
        }
        double denom=0., hit=0.;
        if (q.count==5) five(q,z,force,hit,denom);
        else general(q,z,force,hit,denom);
        double fn=0.;
        for (index_t k=0;k<q.d;++k) fn+=force[k]*force[k];
        fn=std::sqrt(fn);
        if (fn<=hit || denom==0) break;
        const double step=(1-hit/fn)/denom;
        for (index_t k=0;k<q.d;++k) z[k]+=force[k]*step;
        if (fn*step<1e-10) break;
    }
}
} // namespace

extern "C" void weber(index_t n, index_t d, const double *theta, const double *x,
                      const index_t *ptr, const index_t *idx, const double *w,
                      double *out) {
    std::vector<double> z(d), force(d);
    for (index_t i=0; i<n; ++i) {
        out[i]=0.;
        if (!d || ptr[i+1]==ptr[i]) continue;
        const Query q{d,ptr[i+1]-ptr[i],theta,idx+ptr[i],w+ptr[i]};
        solve(q,z.data(),force.data());
        for (index_t k=0;k<d;++k) out[i]+=x[i*d+k]*z[k];
    }
}
