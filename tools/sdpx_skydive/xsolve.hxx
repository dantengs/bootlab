#pragma once

#include "schur_trsm.hxx"
#include <iostream>
#include <optional>
#include <memory>

// X = L L^T. Keep both solves on the owner of each RHS column, including
// in the predictor, corrector and recovery of dY.
namespace sdpx_xsolve
{
using sdpx_dot::D;
using sdpx_dot::M;
using sdpx_dot::I;
using sdpx_dot::F;
using sdpx_schur::Count;
using sdpx_schur::Stats;

inline bool enabled=false, verify=false;
inline Stats counts;
inline Count distributed=0, checked=0;
inline double max_error=0;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
namespace detail
{
namespace trsm = sdpx_schur::detail;

// The O(2) blocks start at 13 rows. Use complete eight-row strips even
// for 12..15 rows, and the same <=64-term IFMA bound as the Schur solve.
inline void forward(const M &l,M &b,I s,I n,trsm::Workspace &w,Stats &stats)
{
  if(n<12)
    {
      F inv;
      for(I i=s;i<s+n;++i)
        {
          const auto diagonal=l(i,i).gmp_float.get_mpf_t();
          if(b.Width()>1) mpf_ui_div(inv.gmp_float.get_mpf_t(),1,diagonal);
          for(I j=0;j<b.Width();++j)
            {
              auto v=b(i,j).gmp_float.get_mpf_t();
              if(b.Width()>1) mpf_mul(v,v,inv.gmp_float.get_mpf_t());
              else mpf_div(v,v,diagonal);
              if(i+1<s+n) trsm::scalar(l,b,i+1,s+n-i-1,i,1,j,w,stats);
            }
        }
      return;
    }
  const I m=((n+7)/16)*8, k=n-m;
  forward(l,b,s,k,w,stats);
  trsm::panel(l,b,s,k,m,w,stats);
  forward(l,b,s+k,m,w,stats);
}
} // namespace detail
#endif

// Shared with the bilinear pairing path. The caller owns the statistics,
// and chooses the column distribution and validates precision/capability.
inline void lower(const M &l,M &b,Stats &stats)
{
  if(!b.Width() || !b.Height()) return;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if(l.Height()<=128 && sdpx_dot::ifma::available() && sdpx_tune::supported())
    {
      thread_local detail::trsm::Workspace w;
      detail::forward(l,b,0,l.Height(),w,stats);
      return;
    }
#endif
  El::Trsm(El::LEFT,El::LOWER,El::NORMAL,El::NON_UNIT,F(1),l,b);
}

inline void reverse_rows(M &b)
{
  for(I j=0;j<b.Width();++j)
    for(I i=0;i<b.Height()/2;++i)
      mpf_swap(b(i,j).gmp_float.get_mpf_t(),b(b.Height()-1-i,j).gmp_float.get_mpf_t());
}

inline void solve_columns(const M &l,M &b,M *reuse=nullptr)
{
  if(!b.Width()) return;
  lower(l,b,counts);
  // With J the row reversal, J L^T J is lower triangular. Never access
  // the unused upper half of L. Reverse the RHS in place without rounding.
  thread_local M scratch;
  const I n=l.Height();
  M &reversed=reuse ? *reuse : scratch;
  if(!reuse || !reversed.Height())
    {
      reversed.Resize(n,n);
      for(I j=0;j<n;++j)
        for(I i=j;i<n;++i)
          reversed(i,j)=l(n-1-j,n-1-i);
    }
  reverse_rows(b);
  lower(reversed,b,counts);
  reverse_rows(b);
}

inline void check(const D &b,const D &ref)
{
  double worst=0;
  for(I j=0;j<b.LocalWidth();++j)
    for(I i=0;i<b.LocalHeight();++i)
      {
        const auto &r=ref.LockedMatrix()(i,j).gmp_float;
        mpf_class scale=abs(r);
        if(scale<1) scale=1;
        mpf_class err=abs(b.LockedMatrix()(i,j).gmp_float-r)/scale;
        worst=std::max(worst,err.get_d());
      }
  worst=El::mpi::AllReduce(worst,El::mpi::MAX,b.DistComm());
  max_error=std::max(max_error,worst);
  if(!(worst<1e-55)) throw std::runtime_error("X Cholesky solve outside verification tolerance");
  if(!b.DistComm().Rank()) ++checked;
}

// No reuse across nonlinear iterations. Factors are keyed by the actual
// const matrix objects passed to a single internal predictor/corrector.
using Replica=El::DistMatrix<F,El::STAR,El::STAR>;
struct Slot
{
  const D *key;
  std::unique_ptr<Replica> factor;
  M reversed,inverse;
  bool rejected=false;
  explicit Slot(const D *p):key(p){}
};
struct Frame;
inline thread_local Frame *current=nullptr;
struct Frame
{
  Frame *prev=current;
  std::vector<Slot> slots;
  explicit Frame(const std::vector<D> &blocks)
  {
    current=nullptr;
    if(!(sdpx_tune::xfactors || sdpx_tune::xinverse) || !enabled || !sdpx_tune::supported()) return;
    size_t budget=65536;
    slots.reserve(blocks.size());
    for(const auto &l:blocks)
      {
        const auto n=l.Height();
        if(n<12 || n>128 || size_t(n*n)>budget) continue;
        budget-=n*n;
        slots.emplace_back(&l);
      }
    current=this;
  }
  ~Frame(){current=prev;}
  Frame(const Frame &)=delete;
  Slot *get(const D &l)
  {
    for(auto &s:slots) if(s.key==&l) return &s;
    return nullptr;
  }
};

inline void cached_solve(Slot &state,const D &l,D &b)
{
  const bool multi=b.Grid().Size()>1;
  if(multi && !state.factor)
    {
      state.factor=std::make_unique<Replica>(l);
      ++sdpx_tune::hits[sdpx_tune::xstored];
    }
  const M &lower=multi ? state.factor->LockedMatrix() : l.LockedMatrix();
  if(sdpx_tune::xinverse && b.Width()<=128 && !state.rejected && El::gmp::Precision()==512)
    {
      if(!state.inverse.Height())
        {
          El::Identity(state.inverse,l.Height(),l.Height());
          solve_columns(lower,state.inverse,&state.reversed);
          // A conservative scale indicator n^3 max|L|^2 max|H| for X=LL^T,
          // H approximately X^-1. Use solves on extremely ill-scaled blocks.
          // All owners have the same complete L and H. This is a heuristic,
          // not a certificate of the inversion error.
          F largest(0);
          for(I j=0;j<l.Height();++j)
            for(I i=j;i<l.Height();++i) largest=std::max(largest,El::Abs(lower(i,j)));
          const F n(l.Height());
          if(n*n*n*largest*largest*El::MaxAbs(state.inverse)>(F(1)<<256))
            {
              state.rejected=true;
              ++sdpx_tune::hits[sdpx_tune::guarded];
              return cached_solve(state,l,b);
            }
        }
      if(multi)
        {
          Replica rhs(b);
          sdpx_dot::local_product(false,false,F(1),state.inverse,rhs.LockedMatrix(),F(0),b);
        }
      else
        {
          M rhs(b.LockedMatrix());
          sdpx_dot::local_product(false,false,F(1),state.inverse,rhs,F(0),b);
        }
      ++sdpx_tune::hits[sdpx_tune::xapplied];
    }
  else if(multi)
    {
      El::DistMatrix<F,El::STAR,El::VR> columns(b);
      solve_columns(lower,columns.Matrix(),&state.reversed);
      b=columns;
    }
  else solve_columns(lower,b.Matrix(),&state.reversed);
}

// A false return leaves B untouched on every rank of its block grid.
inline bool try_solve(const D &l,D &b)
{
  const I n=l.Height();
  if(n<12 || n>128 || l.Width()!=n || b.Height()!=n || !b.Width() || b.Width()>4096)
    return false;
  const bool multi=b.Grid().Size()>1;
  int valid=sdpx_dot::ifma::available() && sdpx_tune::supported();
  for(I j=0;j<l.LocalWidth();++j)
    {
      const I i=l.GlobalCol(j);
      if(l.IsLocalRow(i) && l.LockedMatrix()(l.LocalRow(i),j).gmp_float<=0) valid=0;
    }
  if(multi) valid=El::mpi::AllReduce(valid,El::mpi::MIN,b.DistComm());
  if(!valid) return false;

  std::optional<D> reference;
  if(verify)
    {
      reference.emplace(b);
      El::cholesky::SolveAfter(El::LOWER,El::NORMAL,l,*reference);
    }
  auto slot=current ? current->get(l) : nullptr;
  if(slot) cached_solve(*slot,l,b);
  else if(multi)
    {
      El::DistMatrix<F,El::STAR,El::STAR> factor(l);
      El::DistMatrix<F,El::STAR,El::VR> columns(b);
      solve_columns(factor.LockedMatrix(),columns.Matrix());
      b=columns;
    }
  else solve_columns(l.LockedMatrix(),b.Matrix());
  if(reference) check(b,*reference);
  if(!b.DistComm().Rank())
    {
      ++counts.solves;
      if(multi) ++distributed;
    }
  return true;
}

inline void report()
{
  if(!enabled) return;
  Count local[]={counts.solves,distributed,checked,counts.vector_terms,counts.terms}, total[5]={};
  MPI_Reduce(local,total,5,MPI_UNSIGNED_LONG_LONG,MPI_SUM,0,MPI_COMM_WORLD);
  const auto worst=El::mpi::AllReduce(max_error,El::mpi::MAX,El::mpi::COMM_WORLD);
  if(!El::mpi::Rank())
    std::cerr<<"BOOTLAB_X_IFMA solves="<<total[0]<<" distributed="<<total[1]
             <<" checked="<<total[2]<<" vector_terms="<<total[3]
             <<" terms="<<total[4]<<" max_error="<<worst<<'\n';
}
} // namespace sdpx_xsolve
