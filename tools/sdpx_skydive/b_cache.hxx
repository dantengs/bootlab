#pragma once
#include "exact_dot.hxx"
#include <memory>

// The central SDP is const for the lifetime of one run_dynamical call.
// Only match its actual B blocks. External SDPs and new inputs never alias
// them. No solution-dependent vector or output is retained.
namespace sdpx_b
{
using namespace sdpx_dot;
using Replica=El::DistMatrix<F,El::STAR,El::STAR>;
struct Packed
{
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  std::vector<ifma::Lane> lhs;
  ifma::Range left;
  I first=-1,step=0,m=0;
  bool apply(const M &a,const M &b,D &c,bool trans)
  {
    using namespace ifma;
    const I k=b.Height(), h=c.LocalHeight();
    if(!c.LocalWidth() || h<4 || k<8 || k>256 || !available()) return false;
    Range right;
    if(!right.scan(b)) return false;
    if(lhs.empty())
      {
        left=Range{};
        if(!left.scan(a)) return false;
        m=h; first=c.GlobalRow(0); step=c.GlobalRow(1)-first;
        lhs.resize(size_t((h+7)/8)*(k+1)*15);
        for(I row=0;row<h;++row)
          {
            auto x=lhs.data()+(row/8)*(k+1)*15;
            const I r=c.GlobalRow(row);
            for(I t=0;t<k;++t)
              pack<15>(trans ? a(t,r) : a(r,t),left.lo,x+15*t,x+15*k,row%8);
          }
        ++sdpx_tune::hits[sdpx_tune::packs];
      }
    if(m!=h || first!=c.GlobalRow(0) || step!=c.GlobalRow(1)-first) return false;
    const long scale=64*(left.lo+right.lo);
    if(scale<mpfr_get_emin() || 64*(left.hi+right.hi)+10>=mpfr_get_emax()) return false;
    if(!trans)
      for(I i=0;i<h;++i)
        {
          auto v=c.LockedMatrix()(i,0).gmp_float.get_mpf_t();
          if(std::abs(v->_mp_size)>11 || (v->_mp_size &&
             (v->_mp_exp < -1000000 || v->_mp_exp>1000000 ||
              64*(v->_mp_exp-11)<mpfr_get_emin() || 64*(v->_mp_exp+1)>=mpfr_get_emax())))
            return false;
        }
    thread_local Scratch s;
    thread_local Addend add;
    s.by.resize((k+1)*15);
    auto y=s.by.data();
    std::fill_n(y+15*k,15,0);
    for(I t=0;t<k;++t) pack<15>(b(t,0),right.lo,y+15*t,y+15*k);
    thread_local Accumulator acc;
    for(I i=0;i<h;i+=8)
      {
        I rows=std::min<I>(8,h-i);
        auto dst=c.Matrix().Buffer(i,0);
        thread_local F expected[8];
        if(sdpx_tune::verify)
          for(I u=0;u<rows;++u)
            {
              auto r=c.GlobalRow(i+u);
              if(!trans) expected[u]=dst[u];
              if(!acc.dot(trans ? a.LockedBuffer(0,r) : a.LockedBuffer(r,0),
                          trans ? 1 : a.LDim(),b.LockedBuffer(),1,k,true,0,!trans,expected[u]))
                throw std::runtime_error("unverified cached B input");
            }
        block<15,true>(lhs.data()+(i/8)*(k+1)*15,y,k,dst,rows,scale,true,s.rounded,
                       trans ? nullptr : &add);
        if(sdpx_tune::verify)
          for(I u=0;u<rows;++u)
            {
              if(expected[u]!=dst[u]) throw std::runtime_error("cached B mismatch");
              ++sdpx_tune::hits[sdpx_tune::checked];
            }
      }
    stats().hits+=h; stats().terms+=h*k;
    stats().batches+=(h+7)/8; stats().vectorized+=h; stats().vector_terms+=h*k;
    sdpx_tune::hits[trans ? sdpx_tune::trans_mv : sdpx_tune::long_mv]+=h*k;
    return true;
  }
#else
  bool apply(const M &,const M &,D &,bool){return false;}
#endif
};

struct Entry
{
  const D *source;
  std::unique_ptr<Replica> replica;
  std::unique_ptr<El::DistMatrix<F,El::STAR,El::VR>> columns;
  Packed forward,transpose;
};
struct Storage;
inline thread_local Storage *storage=nullptr;
struct Storage
{
  Storage *previous=storage;
  std::vector<Entry> entries;
  explicit Storage(const std::vector<D> &input)
  {
    storage=nullptr;
    if(!(sdpx_tune::br || sdpx_tune::bp || sdpx_tune::bcols) || !sdpx_tune::supported()) return;
    size_t budget=131072;
    for(const auto &a:input)
      {
        const I k=a.Width(), h=a.Height();
        if(k>256 || h>256 || k<1 || h<1 || size_t(k*h)>budget) continue;
        budget-=size_t(k*h);
        entries.emplace_back();
        entries.back().source=&a;
      }
    storage=this;
  }
  Storage(const Storage &)=delete;
  ~Storage(){storage=previous;}
};
inline El::DistMatrix<F,El::STAR,El::VR> columns(const D &p,const D *source)
{
  using BCols=El::DistMatrix<F,El::STAR,El::VR>;
  if(storage && sdpx_tune::bcols)
    for(auto &e:storage->entries)
      if(e.source==source)
        {
          if(!e.columns)
            {
              e.columns=std::make_unique<BCols>(*source);
              ++sdpx_tune::hits[sdpx_tune::bloaded];
            }
          return *e.columns;
        }
  return BCols(p);
}

inline void multiply(const D &a,const D &x,D &out,bool trans)
{
  const F minus(-1),keep(trans ? 0 : 1);
  if(storage && (sdpx_tune::br || sdpx_tune::bp) && (trans ? sdpx_tune::btx : sdpx_tune::by) &&
     x.Width()==1 && out.Width()==1)
    for(auto &e:storage->entries)
      if(e.source==&a)
        {
          const bool local=a.Grid().Size()==1;
          if(!local && !e.replica)
            {
              e.replica=std::make_unique<Replica>(a);
              ++sdpx_tune::hits[sdpx_tune::gathers];
            }
          std::unique_ptr<Replica> v;
          if(!local) v=std::make_unique<Replica>(x);
          const M &aa=local ? a.LockedMatrix() : e.replica->LockedMatrix();
          const M &bb=local ? x.LockedMatrix() : v->LockedMatrix();
          if(sdpx_tune::bp && (trans ? e.transpose : e.forward).apply(aa,bb,out,trans)) return;
          return local_product(trans,false,minus,aa,bb,keep,out);
        }
  gemm(trans ? El::TRANSPOSE : El::NORMAL,El::NORMAL,minus,a,x,keep,out);
}
}
