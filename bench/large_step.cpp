// Optional single-threaded MMTPL coefficient and factor updates for large.py.
// C-order arrays. Local graph edges are undirected with pair weights summed.
// Global nodes are coupled across tasks with directed weight 1 in each direction.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using I = std::int64_t;
using Vec = std::vector<double>;

static double magnitude(const double *a, const double *b, I d) {
    double v = 0;
    for (I l=0; l<d; ++l) {
        double x = a[l]-b[l];
        v += x*x;
    }
    return std::sqrt(v);
}

static double shrink(double x, double a) {
    return std::copysign(std::max(std::abs(x)-a,0.),x);
}

extern "C" double large_objective(I t,I n,I d,I ne,
        const double *x,const double *y,const I *src,const I *dst,const double *w,
        const double *A,const double *G,const double *B,double factor,double fusion,double l1) {
    double value = 0;
    for (I j=0;j<d;++j) {
        double q=0;
        for (I m=0;m<t;++m) q+=A[m*d+j]*A[m*d+j];
        value+=factor*std::sqrt(q);
    }
    for (I m=0;m<t;++m) {
        auto a=A+m*d, g=G+m*d, b=B+m*n*d;
        double sse=0, reg=0, tv=0;
        for (I j=0;j<d;++j) reg+=std::abs(g[j]);
        for (I i=0;i<n;++i) {
            double pred=0;
            for (I j=0;j<d;++j) {
                pred+=x[i*d+j]*a[j]*(b[i*d+j]+g[j]);
                reg+=std::abs(b[i*d+j]);
            }
            const double r=pred-y[m*n+i];
            sse+=r*r;
        }
        for (I e=0;e<ne;++e) tv+=w[e]*magnitude(b+src[e]*d,b+dst[e]*d,d);
        for (I k=0;k<m;++k) tv+=2*magnitude(g,G+k*d,d);
        value+=sse+l1*reg+fusion*tv;
    }
    return value;
}

template<bool local_only>
static int step(I t,I n,I d,I ne,
        const double *x,const double *y,const I *src,const I *dst,const double *w,
        double *A,double *G,double *B,double factor,double fusion,double l1,
        double smooth,I inner) {
  try {
    // Frozen reweighting for every inner update of the coefficients.
    Vec edge(t*ne), degree(t*n), task(t*t), deg(t), grad(n*d), global(t*d), den(t*d);
    Vec z(n*d), steps(n*d), top(d), row(d), delta(t*d);
    for (I m=0;m<t;++m) {
        auto b=B+m*n*d;
        for (I e=0;e<ne;++e) {
            const double r=magnitude(b+src[e]*d,b+dst[e]*d,d);
            const double c=fusion*w[e]/std::hypot(r,smooth);
            edge[m*ne+e]=c;
            degree[m*n+src[e]]+=c;
            degree[m*n+dst[e]]+=c;
        }
        for (I k=0;k<m;++k) {
            const double r=magnitude(G+m*d,G+k*d,d);
            const double c=2*fusion/std::hypot(r,smooth);
            task[m*t+k]=task[k*t+m]=c;
            deg[m]+=c;
            deg[k]+=c;
        }
    }
    // The global coefficient block couples tasks. Use the values at the
    // start of each inner step, then commit all tasks simultaneously.
    for (I it=0;it<inner;++it) {
        std::fill(global.begin(),global.end(),0.);
        for (I m=0;m<t;++m) {
            auto b=B+m*n*d, a=A+m*d, g=G+m*d;
            auto u=global.data()+m*d;
            for (I k=0;k<t;++k)
                for (I j=0;j<d;++j)
                    u[j]+=task[m*t+k]*(g[j]-G[k*d+j]);
            for (I i=0;i<n;++i) {
                double pred=0, total=0;
                for (I j=0;j<d;++j) {
                    const double v=x[i*d+j]*a[j];
                    z[i*d+j]=v;
                    total+=std::abs(v);
                    pred+=v*(b[i*d+j]+g[j]);
                }
                const double err=2*(pred-y[m*n+i]);
                for (I j=0;j<d;++j) {
                    const double v=z[i*d+j];
                    const double scale=4*std::abs(v)*total;
                    if (it==0) den[m*d+j]+=scale;
                    steps[i*d+j]=1./std::max(scale+2*degree[m*n+i],1e-12);
                    grad[i*d+j]=v*err;
                    u[j]+=v*err;
                }
            }
            for (I e=0;e<ne;++e) {
                const I lo=src[e]*d, hi=dst[e]*d;
                const double c=edge[m*ne+e];
                for (I j=0;j<d;++j) {
                    const double v=c*(b[lo+j]-b[hi+j]);
                    grad[lo+j]+=v;
                    grad[hi+j]-=v;
                }
            }
            for (I k=0;k<n*d;++k) b[k]=shrink(b[k]-steps[k]*grad[k],l1*steps[k]);
        }
        if (!local_only) for (I k=0;k<t*d;++k) {
            const double eta=1./std::max(den[k]+2*deg[k/d],1e-12);
            G[k]=shrink(G[k]-eta*global[k],eta*l1);
        }
    }
    // Multiply the design and its transpose directly to avoid d-by-d
    // Gram matrices when only a few inner iterations are requested.
    for (I it=0;it<inner;++it) {
        std::fill(delta.begin(),delta.end(),0.);
        for (I m=0;m<t;++m) {
            auto b=B+m*n*d, g=G+m*d, a=A+m*d;
            auto p=delta.data()+m*d;
            std::fill(row.begin(),row.end(),0.);
            for (I i=0;i<n;++i) {
                double pred=0, size=0;
                for (I j=0;j<d;++j) {
                    z[j]=x[i*d+j]*(b[i*d+j]+g[j]);
                    pred+=z[j]*a[j];
                    if (it==0) size+=std::abs(z[j]);
                }
                const double r=pred-y[m*n+i];
                for (I j=0;j<d;++j) {
                    p[j]+=r*z[j];
                    if (it==0) row[j]+=size*std::abs(z[j]);
                }
            }
            if (it==0) for (I j=0;j<d;++j) top[j]=std::max(top[j],row[j]);
        }
        for (I j=0;j<d;++j) {
            const double eta=.5/std::max(top[j],1e-12);
            double q=0;
            for (I k=j;k<t*d;k+=d) {
                A[k]-=2*eta*delta[k];
                q+=A[k]*A[k];
            }
            const double s=std::max(1-factor*eta/std::max(std::sqrt(q),1e-15),0.);
            for (I k=j;k<t*d;k+=d) A[k]*=s;
        }
    }
    return 0;
  } catch (...) {
    return 1;
  }
}

// Keep the original symbol and calling convention for existing callers.
extern "C" int large_step(I t,I n,I d,I ne,
        const double *x,const double *y,const I *src,const I *dst,const double *w,
        double *A,double *G,double *B,double factor,double fusion,double l1,
        double smooth,I inner) {
    return step<false>(t,n,d,ne,x,y,src,dst,w,A,G,B,factor,fusion,l1,smooth,inner);
}

extern "C" int large_step_local(I t,I n,I d,I ne,
        const double *x,const double *y,const I *src,const I *dst,const double *w,
        double *A,double *G,double *B,double factor,double fusion,double l1,
        double smooth,I inner) {
    return step<true>(t,n,d,ne,x,y,src,dst,w,A,G,B,factor,fusion,l1,smooth,inner);
}
