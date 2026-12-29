#pragma once
#include "schur_trsm.hxx"
#include "schur_q.hxx"

// Small dense upper Cholesky, Q = R^T R. Redistribute columns once,
// replicate only the current diagonal tile and its solved block row.
// The IFMA update uses the same panel code as P = L^-1 B.
namespace sdpx_chol
{
using sdpx_dot::F;
using sdpx_dot::D;
using sdpx_dot::M;
using sdpx_dot::I;
using Columns = El::DistMatrix<F,El::STAR,El::VR>;
using Replica = El::DistMatrix<F,El::STAR,El::STAR>;
inline sdpx_schur::Stats counts;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
inline bool factor(M &tile)
{
  F tmp;
  for(I i=0; i<tile.Height(); ++i)
    {
      auto pivot=tile(i,i).gmp_float.get_mpf_t();
      if(mpf_sgn(pivot)<=0) return false;
      mpf_sqrt(pivot,pivot);
      for(I j=i+1; j<tile.Width(); ++j)
        {
          auto x=tile(i,j).gmp_float.get_mpf_t();
          mpf_div(x,x,pivot);
          for(I t=i+1; t<=j; ++t)
            {
              auto y=tile(t,j).gmp_float.get_mpf_t();
              mpf_mul(tmp.gmp_float.get_mpf_t(),x,tile(i,t).gmp_float.get_mpf_t());
              mpf_sub(y,y,tmp.gmp_float.get_mpf_t());
            }
        }
    }
  return true;
}
#endif

inline bool try_chol(D &q,M *upper=nullptr,sdpx_schur::Stats *small=nullptr)
{
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  const I n=q.Height();
  if(n<(small ? 16 : 64) || n>192 || q.Width()!=n) return false;
  int ok=sdpx_dot::ifma::available() && sdpx_tune::supported();
  if(!El::mpi::AllReduce(ok,El::mpi::MIN,q.DistComm())) return false;
  if(upper) upper->Resize(n,n);
  sdpx_tune::Timer move(small ? sdpx_tune::stages : sdpx_tune::q_move);
  const bool direct=sdpx_q::current && &sdpx_q::current->target==&q && sdpx_q::current->columns;
  auto work=direct ? std::move(sdpx_q::current->columns) : std::make_unique<Columns>(q);
  Columns &cols=*work;
  Columns view(q.Grid());
  // On a rejected pivot the original (unfactored) Q is still needed.
  std::unique_ptr<Columns> original;
  if(direct) original=std::make_unique<Columns>(cols);
  if(!small) move.next(sdpx_tune::stages);
  auto &a=cols.Matrix();
  thread_local sdpx_schur::detail::Workspace w;
  sdpx_schur::Stats used;
  const I step=small ? sdpx_tune::sc : sdpx_tune::qc;
  for(I s=0; s<n; s+=step)
    {
      const I k=std::min<I>(step,n-s), end=s+k, m=n-end;
      El::LockedView(view,cols,s,s,k,k);
      Replica tile(view);
      // This replicated factorization uses the same arithmetic on all
      // ranks. Keep q untouched until every pivot has succeeded.
      if(!factor(tile.Matrix()))
        {
          if(original) q=*original;
          return false;
        }
      const auto &r=tile.LockedMatrix();
      if(upper)
        for(I j=0;j<k;++j)
          for(I i=0;i<=j;++i) (*upper)(s+i,s+j)=r(i,j);
      I first=0;
      while(first<cols.LocalWidth() && cols.GlobalCol(first)<end)
        {
          const I j=cols.GlobalCol(first)-s;
          for(I i=0; i<=j; ++i) a(s+i,first)=r(i,j);
          ++first;
        }
      if(!m) break;
      std::vector<I> limits;
      std::vector<F> inv;
      if(sdpx_tune::qinv)
        {
          inv.resize(k);
          for(I i=0;i<k;++i)
            mpf_ui_div(inv[i].gmp_float.get_mpf_t(),1,r(i,i).gmp_float.get_mpf_t());
        }
      for(I j=first; j<cols.LocalWidth(); ++j)
        {
          limits.push_back(cols.GlobalCol(j)-end+1);
          for(I i=0; i<k; ++i)
            {
              auto x=a(s+i,j).gmp_float.get_mpf_t();
              if(sdpx_tune::qinv) mpf_mul(x,x,inv[i].gmp_float.get_mpf_t());
              else mpf_div(x,x,r(i,i).gmp_float.get_mpf_t());
              for(I u=i+1; u<k; ++u)
                {
                  auto y=a(s+u,j).gmp_float.get_mpf_t();
                  mpf_mul(w.tmp.gmp_float.get_mpf_t(),x,r(i,u).gmp_float.get_mpf_t());
                  mpf_sub(y,y,w.tmp.gmp_float.get_mpf_t());
                }
            }
        }
      El::LockedView(view,cols,s,end,k,m);
      Replica row(view);
      if(upper)
        for(I j=0;j<m;++j)
          for(I i=0;i<k;++i) (*upper)(s+i,end+j)=row.LockedMatrix()(i,j);
      if(limits.empty()) continue;
      M left(k+m,k), rhs;
      for(I t=0; t<k; ++t)
        for(I i=0; i<m; ++i) left(k+i,t)=row.LockedMatrix()(t,i);
      El::View(rhs,a,s,first,k+m,cols.LocalWidth()-first);
      sdpx_schur::detail::panel(left,rhs,0,k,m,w,used,limits.data());
    }
  sdpx_tune::Timer back(small ? sdpx_tune::stages : sdpx_tune::q_move);
  q=cols;
  auto &st=small ? *small : counts;
  if(q.DistComm().Rank()==0) ++st.solves;
  st.vector_terms+=used.vector_terms;
  st.terms+=used.terms;
  return true;
#else
  (void)q;
  return false;
#endif
}
} // namespace sdpx_chol
