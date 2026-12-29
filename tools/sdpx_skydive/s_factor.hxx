#pragma once
#include "schur_chol.hxx"
#include "pc_solve.hxx"
#include "xsolve.hxx"
#include "b_cache.hxx"

namespace sdpx_s
{
using sdpx_dot::D;
using sdpx_dot::M;
using sdpx_dot::F;
using sdpx_dot::I;
using sdpx_pc::Replica;
using sdpx_schur::Stats;
using sdpx_chol::Columns;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
// In the scratch copy, the lower triangle holds L, the upper triangle
// holds the unfactored trailing matrix and solved block rows. The input
// lower triangle alone determines the result.
inline bool local(M &a,Stats &work)
{
  const I n=a.Height();
  for(I j=0;j<n;++j)
    for(I i=0;i<j;++i) a(i,j)=a(j,i);
  thread_local sdpx_schur::detail::Workspace w;
  for(I s=0;s<n;s+=sdpx_tune::sc)
    {
      const I k=std::min<I>(sdpx_tune::sc,n-s), end=s+k, m=n-end;
      auto tile=El::View(a,s,s,k,k);
      if(!sdpx_chol::factor(tile)) return false;
      for(I j=0;j<k;++j)
        for(I i=j+1;i<k;++i) tile(i,j)=tile(j,i);
      if(!m) break;
      auto top=El::View(a,s,end,k,m);
      sdpx_xsolve::lower(tile,top,work);
      for(I j=0;j<k;++j)
        for(I i=0;i<m;++i) a(end+i,s+j)=top(j,i);
      auto left=El::LockedView(a,s,s,m+k,k);
      auto right=El::View(a,s,end,m+k,m);
      std::vector<I> limits(m);
      std::iota(limits.begin(),limits.end(),1);
      sdpx_schur::detail::panel(left,right,0,k,m,w,work,limits.data());
    }
  return true;
}

// Gather one full panel (diagonal tile and block row together) at a
// time. Replicate the small triangular solve, distribute the much larger
// trailing update. The completed lower factor already has the layout of
// the following P solve. Never modify the input on a failed pivot.
inline bool row_panels(const D &input,Replica &output,Stats &work)
{
  const I n=input.Height();
  Columns cols(input.Grid()),part(input.Grid());
  El::Transpose(input,cols);
  auto &full=output.Matrix();
  El::Zero(full);
  thread_local sdpx_schur::detail::Workspace workspace;
  I first=0;
  for(I s=0;s<n;s+=sdpx_tune::sc)
    {
      const I k=std::min<I>(n-s,sdpx_tune::sc), end=s+k,m=n-end;
      El::LockedView(part,cols,s,s,k,k+m);
      Replica panel(part);
      ++sdpx_tune::hits[sdpx_tune::panels];
      auto tile=El::View(panel.Matrix(),0,0,k,k);
      if(!sdpx_chol::factor(tile)) return false;
      for(I j=0;j<k;++j)
        for(I i=j;i<k;++i)
          {
            full(s+i,s+j)=tile(j,i);
            if(i!=j) tile(i,j)=tile(j,i);
          }
      if(!m) break;
      auto top=El::View(panel.Matrix(),0,k,k,m);
      sdpx_xsolve::lower(tile,top,work);
      for(I j=0;j<k;++j)
        for(I i=0;i<m;++i) full(end+i,s+j)=top(j,i);
      while(first<cols.LocalWidth() && cols.GlobalCol(first)<end) ++first;
      const I width=cols.LocalWidth()-first;
      if(!width) continue;
      std::vector<I> limits(width);
      auto right=El::View(cols.Matrix(),s,first,m+k,width);
      for(I j=0;j<width;++j)
        {
          const I col=cols.GlobalCol(first+j)-end;
          limits[j]=col+1;
          for(I i=0;i<k;++i) right(i,j)=top(i,col);
        }
      auto left=El::LockedView(full,s,s,m+k,k);
      sdpx_schur::detail::panel(left,right,0,k,m,workspace,work,limits.data());
    }
  return true;
}
#endif

inline bool factor(D &a,std::unique_ptr<Replica> *saved=nullptr,bool cone=false)
{
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  using namespace sdpx_tune;
  const auto n=a.Height();
  if(!(cone ? xychol : sf) || n<12 || n>128 || a.Width()!=n || !sdpx_tune::supported()) return false;
  const bool multi=a.Grid().Size()>1;
  int ready=sdpx_dot::ifma::available();
  if(multi) ready=El::mpi::AllReduce(ready,El::mpi::MIN,a.DistComm());
  if(!ready) return false;
  Stats work;
  if(!cone && sd && multi && n>=16)
    {
      // Mirror only the active triangle. Native S is symmetric, but the
      // public contract of lower Cholesky permits a poisoned upper half.
      D upper(a.Grid());
      El::Transpose(a,upper);
      if(!sdpx_chol::try_chol(upper,nullptr,&work)) return false;
      El::Transpose(upper,a);
      if(!a.DistComm().Rank()) ++hits[sdist];
    }
  else if(multi)
    {
      const bool rows=!cone && srow && n>=16;
      auto full=rows ? std::make_unique<Replica>(n,n,a.Grid()) : std::make_unique<Replica>(a);
      if(rows ? !row_panels(a,*full,work) : !local(full->Matrix(),work)) return false;
      a=*full;
      if(saved && lshare) *saved=std::move(full);
    }
  else
    {
      M full(a.LockedMatrix());
      if(!local(full,work)) return false;
      a.Matrix()=full;
    }
  if(cone)
    {
      if(!a.DistComm().Rank()) ++hits[xycholesky];
      return true;
    }
  hits[svec]+=work.vector_terms; hits[sterms]+=work.terms;
  if(!a.DistComm().Rank()) ++hits[ssolve];
  return true;
#else
  return false;
#endif
}

// Across one block grid, each P column is solved in full on one owner.
inline bool solve(const D &l,D &p,size_t block,std::unique_ptr<Replica> lower,
                  const D *source)
{
  if(!sdpx_tune::pf || l.Height()<12 || l.Height()>128 || p.Width()<8 ||
     p.Width()>4096 || p.Height()!=l.Height() || l.Height()!=l.Width() ||
     !sdpx_tune::supported()) return false;
  const bool multi=p.Grid().Size()>1;
  int ready=sdpx_dot::ifma::available();
  if(multi) ready=El::mpi::AllReduce(ready,El::mpi::MIN,p.DistComm());
  if(!ready) return false;
  auto &st=sdpx_schur::stats();
  if(!multi) sdpx_xsolve::lower(l.LockedMatrix(),p.Matrix(),st);
  else
    {
      auto f=sdpx_pc::current ? sdpx_pc::current->reserve(block,p) : nullptr;
      if(!lower) lower=std::make_unique<Replica>(l);
      else ++sdpx_tune::hits[sdpx_tune::lreused];
      auto cols=sdpx_b::columns(p,source);
      sdpx_xsolve::lower(lower->LockedMatrix(),cols.Matrix(),st);
      if(f)
        {
          f->l=std::move(lower);
          if(sdpx_tune::overlap)
            {
              f->p=std::make_unique<Replica>(p.Height(),p.Width(),p.Grid());
              f->pending=std::make_unique<sdpx_pc::Pending>(cols);
            }
          else f->p=std::make_unique<Replica>(cols);
        }
      p=cols;
    }
  if(!p.DistComm().Rank()) ++st.solves;
  return true;
}

inline void check(const D &l,const D &a,bool triangle)
{
  double worst=0;
  for(I j=0;j<a.LocalWidth();++j)
    for(I i=0;i<a.LocalHeight();++i)
      {
        if(triangle && a.GlobalRow(i)<a.GlobalCol(j)) continue;
        const auto &r=a.LockedMatrix()(i,j).gmp_float;
        mpf_class den=abs(r);
        if(den<1) den=1;
        mpf_class diff=abs(l.LockedMatrix()(i,j).gmp_float-r)/den;
        worst=std::max(worst,diff.get_d());
      }
  worst=El::mpi::AllReduce(worst,El::mpi::MAX,l.DistComm());
  if(!(worst<1e-55)) throw std::runtime_error("S/P comparison failed");
}
}
