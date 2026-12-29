#pragma once
#include "schur_trsm.hxx"

namespace sdpx_pc
{
using sdpx_dot::M;
using sdpx_dot::F;
using sdpx_dot::I;

struct LocalStats
{
  unsigned long long tri_terms=0, tri_vector_terms=0, mv_terms=0, mv_vector_terms=0;
};
inline LocalStats &pc_local_stats()
{
  static LocalStats totals;
  return totals;
}

namespace local_detail
{
// Signed strides cover transposed matrices and backward substitution without
// copying the matrix. A reversed view starts at its last diagonal element.
struct Matrix
{
  const F *origin;
  I row,col;
  const F &at(I i,I j) const { return origin[i*row+j*col]; }
  Matrix sub(I i,I j) const { return {&at(i,j),row,col}; }
};

inline void scalar(Matrix a,const F *x,F *y,I step,I rows,I k,bool minus,F &tmp)
{
  auto p=tmp.gmp_float.get_mpf_t();
  for(I t=0;t<k;++t)
    {
      const auto v=x[t*step].gmp_float.get_mpf_t();
      if(!v->_mp_size) continue;
      for(I i=0;i<rows;++i)
        {
          auto out=y[i*step].gmp_float.get_mpf_t();
          mpf_mul(p,a.at(i,t).gmp_float.get_mpf_t(),v);
          if(minus) mpf_sub(out,out,p);
          else mpf_add(out,out,p);
        }
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
namespace lanes = sdpx_dot::ifma;
using sdpx_schur::detail::Window;
using sdpx_schur::detail::Workspace;

inline Workspace &scratch()
{
  thread_local Workspace w;
  return w;
}

// One packed RHS per panel, reused across all groups of eight outputs.
// Never shrink the buffers between smaller triangular panels.
template<int N>
inline I packed(Matrix a,const F *x,F *y,I step,I rows,I k,bool minus,
                const Window &vx,const Window *ranges,Workspace &w)
{
  const size_t need=(k+1)*N;
  auto &buf=w.work;
  if(buf.ax.size()<need) buf.ax.resize(need);
  if(buf.by.size()<need) buf.by.resize(need);
  auto lhs=buf.ax.data();
  auto rhs=buf.by.data();
  std::fill_n(rhs+k*N,N,lanes::Word(0));
  for(I t=0;t<k;++t)
    lanes::pack<N>(x[t*step],vx.lo,rhs+t*N,rhs+k*N);
  I vector_terms=0;
  for(I i=0;i<rows;i+=8)
    {
      const I h=std::min<I>(8,rows-i);
      const Window &wa=ranges[i/8];
      const long scale=64*(wa.lo+vx.lo);
      if(!wa.span() || scale<mpfr_get_emin() || 64*(wa.hi+vx.hi)+8>=mpfr_get_emax())
        {
          scalar(a.sub(i,0),x,y+i*step,step,h,k,minus,w.tile[0]);
          continue;
        }
      std::fill_n(lhs+k*N,N,lanes::Lane{});
      for(I t=0;t<k;++t)
        for(I u=0;u<h;++u)
          lanes::pack<N>(a.at(i+u,t),wa.lo,lhs+t*N,lhs+k*N,u);
      lanes::block<N>(lhs,rhs,k,w.tile,h,scale,minus,buf.rounded);
      for(I u=0;u<h;++u)
        {
          auto out=y[(i+u)*step].gmp_float.get_mpf_t();
          auto dot=w.tile[u].gmp_float.get_mpf_t();
          // Keep the complete signed product through cancellation with y.
          mpf_add(dot,out,dot);
          mpf_set(out,dot);
        }
      vector_terms+=h*k;
    }
  return vector_terms;
}

inline I panel(Matrix a,const F *x,F *y,I step,I rows,I k,bool minus)
{
  auto &w=scratch();
  Window vx;
  for(I t=0;t<k;++t)
    if(!vx.add(x[t*step]))
      {
        scalar(a,x,y,step,rows,k,minus,w.tile[0]);
        return 0;
      }
  if(!vx.span()) return 0;
  std::array<Window,24> ranges;
  int span=vx.span();
  for(I i=0;i<rows;i+=8)
    {
      auto &wa=ranges[i/8];
      const I h=std::min<I>(8,rows-i);
      bool valid=true;
      for(I t=0;valid && t<k;++t)
        for(I u=0;u<h;++u)
          if(!wa.add(a.at(i+u,t))) { valid=false; break; }
      if(!valid) wa=Window{};
      span=std::max(span,wa.span());
    }
  if(sdpx_tune::mixed && span<=7) return packed<9>(a,x,y,step,rows,k,minus,vx,ranges.data(),w);
  else if(sdpx_tune::mixed && span<=8) return packed<11>(a,x,y,step,rows,k,minus,vx,ranges.data(),w);
  else if(span<=10) return packed<13>(a,x,y,step,rows,k,minus,vx,ranges.data(),w);
  if(span==11) return packed<14>(a,x,y,step,rows,k,minus,vx,ranges.data(),w);
  return packed<15>(a,x,y,step,rows,k,minus,vx,ranges.data(),w);
}
#endif

inline void forward(Matrix a,F *x,I step,I n,bool simd,F &tmp)
{
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if(simd && n>=16)
    {
      // Keep the receiving rows divisible by eight. The solved side has
      // 8..64 columns, respecting the IFMA kernel's integer carry bound.
      const I m=std::max<I>((n+7)/16*8,(n-64+7)/8*8), k=n-m;
      forward(a,x,step,k,true,tmp);
      pc_local_stats().tri_vector_terms+=
        panel(a.sub(k,0),x,x+k*step,step,m,k,true);
      forward(a.sub(k,k),x+k*step,step,m,true,tmp);
      return;
    }
#else
  (void)simd;
#endif
  for(I j=0;j<n;++j)
    {
      auto v=x[j*step].gmp_float.get_mpf_t();
      mpf_div(v,v,a.at(j,j).gmp_float.get_mpf_t());
      if(j+1<n) scalar(a.sub(j+1,j),x+j*step,x+(j+1)*step,step,n-j-1,1,true,tmp);
    }
}
} // namespace local_detail

// In-place solution of op(L) x = b for a non-unit triangular L.
inline void trsv(const M &L,M &x,bool upper,bool transpose,bool simd)
{
  const I n=L.Height();
  if(!n) return;
  pc_local_stats().tri_terms+=static_cast<unsigned long long>(n)*(n-1)/2;
  const bool backward=upper!=transpose;
  const I step=backward ? -1 : 1, start=backward ? n-1 : 0;
  local_detail::Matrix a{L.LockedBuffer(start,start),
                         step*(transpose ? L.LDim() : 1),
                         step*(transpose ? 1 : L.LDim())};
  thread_local F tmp;
  local_detail::forward(a,x.Buffer(start,0),step,n,simd && n<=192,tmp);
}

// y += (+/-) op(P) x. The input and output vectors must be disjoint.
inline void gemv(const M &P,const M &x,M &y,bool transpose,bool minus,bool simd)
{
  const I m=transpose ? P.Width() : P.Height(), k=transpose ? P.Height() : P.Width();
  if(!m || !k) return;
  auto &count=pc_local_stats();
  count.mv_terms+=static_cast<unsigned long long>(m)*k;
  local_detail::Matrix a{P.LockedBuffer(),transpose ? P.LDim() : 1,
                         transpose ? 1 : P.LDim()};
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if(simd && m>=4 && m<=192 && k>=8 && k<=192)
    {
      F *out=y.Buffer();
      // For long reductions avoid rounding a partial sum to working
      // precision at each panel boundary. Allocate the wide vector lazily.
      thread_local std::vector<F> wide;
      if(k>64)
        {
          if(wide.size()<static_cast<size_t>(m))
            {
              const auto old=wide.size();
              if(!old) wide.reserve(192);
              wide.resize(m);
              for(size_t i=old;i<wide.size();++i) wide[i].gmp_float.set_prec(1600);
            }
          for(I i=0;i<m;++i) wide[i].gmp_float=out[i].gmp_float;
          out=wide.data();
        }
      const I panels=(k+63)/64;
      for(I p=0;p<panels;++p)
        {
          const I j=p*k/panels, len=(p+1)*k/panels-j;
          count.mv_vector_terms+=local_detail::panel(a.sub(0,j),x.LockedBuffer()+j,
                                                     out,1,m,len,minus);
        }
      if(k>64)
        for(I i=0;i<m;++i) y(i,0).gmp_float=out[i].gmp_float;
      return;
    }
#else
  (void)simd;
#endif
  thread_local F tmp;
  local_detail::scalar(a,x.LockedBuffer(),y.Buffer(),1,m,k,minus,tmp);
}
} // namespace sdpx_pc
