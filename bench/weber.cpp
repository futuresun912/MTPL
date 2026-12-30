// Optional single-threaded accelerator for modified Weiszfeld prediction.
// Each query owns a contiguous range of neighbors. Keep all ties.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__GNUC__) && __GNUC__ >= 10 && defined(__x86_64__) && !defined(MTPL_SCALAR_WEBER)
#define MTPL_BATCH_WEBER
#include <immintrin.h>
#endif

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

// Check once, including for queries routed through the batch dispatcher.
bool same_slopes(const Query& q) {
    for (index_t j=1; j<q.count; ++j)
        if (std::memcmp(q.row(0),q.row(j),(q.d-1)*sizeof(double))) return false;
    return true;
}

void solve(const Query& q, double* z, double* force, bool equal) {
    std::fill_n(z,q.d,0.);
    const auto width=(q.d-1)*sizeof(double);
    bool constant=true;
    double sum=0.;
    for (index_t j=0; j<q.count; ++j) {
        sum+=q.w[j];
        const double *v=q.row(j);
        if (equal && j>0)
            constant=constant && v[q.d-1]==q.row(0)[q.d-1];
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

#ifdef MTPL_BATCH_WEBER
namespace {
using V = __m256d;

// Four independent queries per register. Keep neighbor and feature order
// within each lane. Packing once amortizes the gathers over all iterations.
// Compile with -ffp-contract=off for the scalar sequence of roundings.
template<int D>
__attribute__((target("avx")))
void block(const Query *q, const index_t *owners, const double *x, double *out) {
    const V zero=_mm256_setzero_pd(), one=_mm256_set1_pd(1.);
    V p[5][D], w[5], z[D]={}, mass=zero;
    for (int r=0;r<5;++r) {
        const auto *a=q[0].row(r), *b=q[1].row(r), *c=q[2].row(r), *d=q[3].row(r);
        w[r]=_mm256_set_pd(q[3].w[r],q[2].w[r],q[1].w[r],q[0].w[r]);
        mass+=w[r];
        for (int k=0;k<D;++k) {
            p[r][k]=_mm256_set_pd(d[k],c[k],b[k],a[k]);
            z[k]+=w[r]*p[r][k];
        }
    }
    for (int k=0;k<D;++k) z[k]/=mass;
    V done=zero;
    for (int it=0;it<60;++it) {
        V u=zero,v=zero,h=zero,s=zero,t=zero;
        for (int k=0;k<D;++k) {
            const V m=z[k], a=p[0][k]-m, b=p[1][k]-m, c=p[2][k]-m, d=p[3][k]-m, e=p[4][k]-m;
            u+=a*a;
            v+=b*b;
            h+=c*c;
            s+=d*d;
            t+=e*e;
        }
        // Avoid dividing by zero when a neighbor coincides with a lane's
        // current estimate. Its mass belongs to hit, with zero pull.
        V len[5]={u,v,h,s,t}, gain[5], hit=zero,denom=zero;
        for (int r=0;r<5;++r) {
            const V mask=_mm256_cmp_pd(len[r],_mm256_set1_pd(1e-24),_CMP_LE_OQ);
            hit+=_mm256_and_pd(mask,w[r]);
            gain[r]=_mm256_andnot_pd(mask,w[r]/_mm256_sqrt_pd(_mm256_blendv_pd(len[r],one,mask)));
            denom+=gain[r];
        }
        V force[D], fn=zero;
        for (int k=0;k<D;++k) {
            const V m=z[k];
            const V f=gain[0]*(p[0][k]-m)+gain[1]*(p[1][k]-m)+gain[2]*(p[2][k]-m)+
                      gain[3]*(p[3][k]-m)+gain[4]*(p[4][k]-m);
            force[k]=f;
            fn+=f*f;
        }
        fn=_mm256_sqrt_pd(fn);
        // Freeze each completed lane in place. A force at or below hit
        // stops before the step, whereas a short step stops after it.
        done=_mm256_or_pd(done,_mm256_or_pd(_mm256_cmp_pd(fn,hit,_CMP_LE_OQ),
                                              _mm256_cmp_pd(denom,zero,_CMP_EQ_OQ)));
        const V step=(one-hit/_mm256_blendv_pd(fn,one,done))/_mm256_blendv_pd(denom,one,done);
        for (int k=0;k<D;++k) z[k]=_mm256_blendv_pd(z[k]+force[k]*step,z[k],done);
        done=_mm256_or_pd(done,_mm256_cmp_pd(fn*step,_mm256_set1_pd(1e-10),_CMP_LT_OQ));
        if (_mm256_movemask_pd(done)==15) break;
    }
    V val=zero;
    for (int k=0;k<D;++k) {
        val+=z[k]*_mm256_set_pd(x[owners[3]*D+k],x[owners[2]*D+k],x[owners[1]*D+k],x[owners[0]*D+k]);
    }
    for (int i=0;i<4;++i) out[owners[i]]=val[i];
}

// Queue only queries with five neighbors and nonconstant slopes.
// The existing solver handles ties, constant slopes and all leftovers.
template<int D>
void batch(index_t n,const double* theta, const double* x,const index_t* ptr,
           const index_t* idx, const double* w,double* out) {
    Query group[4];
    index_t owners[4]; int used=0;
    double z[D],force[D];
    auto single=[&](const Query& q,index_t i,bool equal) {
        out[i]=0.;
        if (q.count==0) return;
        solve(q,z,force,equal);
        for (int k=0;k<D;++k) out[i]+=x[i*D+k]*z[k];
    };
    for (index_t i=0;i<n;++i) {
        Query q{D,ptr[i+1]-ptr[i],theta,idx+ptr[i],w+ptr[i]};
        const bool equal=same_slopes(q);
        if (q.count!=5 || equal) {
            single(q,i,equal);
            continue;
        }
        group[used]=q;
        owners[used++]=i;
        if (used==4) {
            block<D>(group,owners,x,out);
            used=0;
        }
    }
    for (int r=0;r<used;++r) single(group[r],owners[r],false);
}
} // namespace
#endif

extern "C" void weber(index_t n, index_t d, const double *theta, const double *x,
                      const index_t *ptr, const index_t *idx, const double *w,
                      double *out) {
#ifdef MTPL_BATCH_WEBER
    if (n>=4 && __builtin_cpu_supports("avx")) {
        if (d==14) return batch<14>(n,theta,x,ptr,idx,w,out);
        if (d==17) return batch<17>(n,theta,x,ptr,idx,w,out);
        if (d==22) return batch<22>(n,theta,x,ptr,idx,w,out); // SARCOS
        if (d==65) return batch<65>(n,theta,x,ptr,idx,w,out); // RF1
    }
#endif
    std::vector<double> z(d), force(d);
    for (index_t i=0; i<n; ++i) {
        out[i]=0.;
        if (!d || ptr[i+1]==ptr[i]) continue;
        const Query q{d,ptr[i+1]-ptr[i],theta,idx+ptr[i],w+ptr[i]};
        solve(q,z.data(),force.data(),same_slopes(q));
        for (index_t k=0;k<d;++k) out[i]+=x[i*d+k]*z[k];
    }
}
