#pragma once

#include "exact_dot.hxx"
#include <array>
#include <vector>

// Forward substitution for the lower Schur Cholesky factor. All dependencies
// of one right-hand side stay on its column owner. No global Q is gathered.
namespace sdpx_schur
{
using sdpx_dot::D;
using sdpx_dot::M;
using sdpx_dot::F;
using sdpx_dot::I;
using Count = unsigned long long;
struct Stats
{
  Count solves = 0, vectorized = 0, scalar = 0, terms = 0, vector_terms = 0;
};
inline Stats &stats()
{
  static Stats s;
  return s;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
namespace detail
{
namespace simd = sdpx_dot::ifma;

// The product of two windows of at most 12 GMP words, summed up to 64
// times, needs at most 1542 bits. Keep the complete update through the
// subtraction before storing it in the solver's native GMP format.
struct Workspace
{
  simd::Scratch work;
  F tile[8], tmp;
  Workspace()
  {
    mpfr_set_prec(work.rounded,1600);
    for(auto &v : tile) v.gmp_float.set_prec(1600);
  }
};

struct Window
{
  long lo = 2000000, hi = -2000000;
  bool add(const F &f)
  {
    const auto v = f.gmp_float.get_mpf_t();
    if(!v->_mp_size) return true;
    if(v->_mp_exp < -1000000 || v->_mp_exp > 1000000) return false;
    lo = std::min(lo,v->_mp_exp-std::abs(v->_mp_size));
    hi = std::max(hi,v->_mp_exp);
    return hi-lo <= 12;
  }
  int span() const { return hi > lo ? int(hi-lo) : 0; }
};

// Subtract L(i:i+h,s:s+k) times the already solved panel of one column.
// Native GMP handles exceptionally wide ranges and the diagonal leaves.
inline void scalar(const M &l, M &p, I i, I h, I s, I k, I col, Workspace &w,
                   Stats &counts=stats())
{
  for(I t=s; t<s+k; ++t)
    {
      const auto y = p(t,col).gmp_float.get_mpf_t();
      if(!y->_mp_size) continue;
      for(I r=i; r<i+h; ++r)
        {
          auto out = p(r,col).gmp_float.get_mpf_t();
          auto tmp = w.tmp.gmp_float.get_mpf_t();
          mpf_mul(tmp,l(r,t).gmp_float.get_mpf_t(),y);
          mpf_sub(out,out,tmp);
        }
    }
  counts.scalar += h;
  counts.terms += h*k;
}

// Within one strip, all eight L rows share a scale. Each RHS column
// chooses its own scale so a small column need not widen all the others.
template<int N>
inline void update(const M &l, M &p, I s, I k, I m, Workspace &w,
                   const Window *a, const Window *b, Stats &counts, const I *limits)
{
  const I n = p.Width(), stride = (k+1)*N;
  auto &buf = w.work;
  buf.ax.resize(stride);
  buf.by.resize(n*stride);
  for(I j=0; j<n; ++j)
    if(b[j].span())
      {
        auto y = buf.by.data()+j*stride;
        std::fill_n(y+k*N,N,simd::Word(0));
        for(I t=0; t<k; ++t)
          simd::pack<N>(p(s+t,j),b[j].lo,y+t*N,y+k*N);
      }
  for(I r=0; r<m; r+=8)
    {
      const auto &range = a[r/8];
      const I i = s+k+r, rows = std::min<I>(8,m-r);
      auto x = buf.ax.data();
      if(range.span())
        {
          std::fill_n(x+k*N,N,simd::Lane{});
          for(I t=0; t<k; ++t)
            for(I u=0; u<rows; ++u)
              simd::pack<N>(l(i+u,s+t),range.lo,x+t*N,x+k*N,u);
        }
      for(I j=0; j<n; ++j)
        {
          const I len = limits ? std::min(rows,limits[j]-r) : rows;
          if(len<=0) continue;
          if(!range.span() || !b[j].span()
             || 64*(range.lo+b[j].lo) < mpfr_get_emin()
             || 64*(range.hi+b[j].hi)+8 >= mpfr_get_emax())
            {
              scalar(l,p,i,len,s,k,j,w,counts);
              continue;
            }
          simd::block<N>(x,buf.by.data()+j*stride,k,w.tile,len,
                         64*(range.lo+b[j].lo),false,buf.rounded);
          for(I u=0; u<len; ++u)
            {
              auto val = p(i+u,j).gmp_float.get_mpf_t();
              auto dot = w.tile[u].gmp_float.get_mpf_t();
              mpf_sub(dot,val,dot);
              mpf_set(val,dot);
            }
          counts.vectorized += len;
          counts.vector_terms += len*k;
          counts.terms += len*k;
        }
    }
}

// Common rectangular update for the triangular solve and upper Cholesky.
// Optional limits give the active row count per column of the upper triangle.
inline void panel(const M &l, M &p, I s, I k, I m, Workspace &w,
                  Stats &counts, const I *limits=nullptr)
{
  std::array<Window,24> a;
  std::vector<Window> b(p.Width());
  int span = 0;
  for(I i=0; i<m; i+=8)
    {
      auto &r = a[i/8];
      bool valid = true;
      for(I t=0; valid && t<k; ++t)
        for(I u=0; u<std::min<I>(8,m-i); ++u)
          if(!r.add(l(s+k+i+u,s+t))) { valid=false; break; }
      if(!valid) r = Window{};
      span = std::max(span,r.span());
    }
  for(I j=0; j<p.Width(); ++j)
    {
      for(I t=0; t<k; ++t)
        if(!b[j].add(p(s+t,j))) { b[j] = Window{}; break; }
      span = std::max(span,b[j].span());
    }
  if(sdpx_tune::mixed && span<=7) update<9>(l,p,s,k,m,w,a.data(),b.data(),counts,limits);
  else if(sdpx_tune::mixed && span<=8) update<11>(l,p,s,k,m,w,a.data(),b.data(),counts,limits);
  else if(span<=10) update<13>(l,p,s,k,m,w,a.data(),b.data(),counts,limits);
  else if(span==11) update<14>(l,p,s,k,m,w,a.data(),b.data(),counts,limits);
  else update<15>(l,p,s,k,m,w,a.data(),b.data(),counts,limits);
}

inline void solve(const M &l, M &p, I s, I n, Workspace &w)
{
  if(n<16)
    {
      for(I j=0; j<p.Width(); ++j)
        for(I i=s; i<s+n; ++i)
          {
            auto v = p(i,j).gmp_float.get_mpf_t();
            mpf_div(v,v,l(i,i).gmp_float.get_mpf_t());
            if(i+1<s+n) scalar(l,p,i+1,s+n-i-1,i,1,j,w);
          }
      return;
    }
  // Split so the trailing update uses complete 8-row groups. With n<=128
  // every inner panel has 8..64 terms, within the IFMA carry bound.
  const I m = ((n+7)/16)*8, k = n-m;
  solve(l,p,s,k,w);
  panel(l,p,s,k,m,w,stats());
  solve(l,p,s+k,m,w);
}
} // namespace detail
#endif

// The caller handles BOOTLAB_SCHUR_TRSM. A false return is collective
// within this grid and never changes P, so the caller may use El::Trsm.
inline bool try_trsm(const D &L, D &P)
{
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  const I n = L.Height();
  const auto grid_size = P.Grid().Size();
  if(n<16 || n>128 || L.Width()!=n || P.Height()!=n ||
     P.Width()<8*grid_size || P.Width()>4096) return false;
  int valid = sdpx_dot::ifma::available() && sdpx_tune::supported();
  for(I j=0; j<L.LocalWidth(); ++j)
    {
      const I t = L.GlobalCol(j);
      if(L.IsLocalRow(t) && L.LockedMatrix()(L.LocalRow(t),j).gmp_float<=0)
        valid = 0;
    }
  if(grid_size>1) valid = El::mpi::AllReduce(valid,El::mpi::MIN,P.DistComm());
  if(!valid) return false;
  thread_local detail::Workspace w;
  if(grid_size==1)
    detail::solve(L.LockedMatrix(),P.Matrix(),0,n,w);
  else
    {
      El::DistMatrix<F,El::STAR,El::STAR> factor(L);
      El::DistMatrix<F,El::STAR,El::VR> rhs(P);
      detail::solve(factor.LockedMatrix(),rhs.Matrix(),0,n,w);
      P = rhs;
    }
  if(P.DistComm().Rank()==0) ++stats().solves;
  return true;
#else
  (void)L; (void)P;
  return false;
#endif
}
} // namespace sdpx_schur
