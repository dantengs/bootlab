#pragma once
#include "exact_dot.hxx"
#include "sdp_solve/Block_Diagonal_Matrix.hxx"
#include <memory>

void scale_multiply_add(const El::BigFloat &,const Block_Diagonal_Matrix &,
                        const Block_Diagonal_Matrix &,const El::BigFloat &,
                        Block_Diagonal_Matrix &);
El::BigFloat frobenius_product_symmetric(const Block_Diagonal_Matrix &,
                                         const Block_Diagonal_Matrix &);

namespace sdpx_res
{
using F=El::BigFloat;
using B=Block_Diagonal_Matrix;
using namespace sdpx_tune;
struct Frame;
inline thread_local Frame *current=nullptr;
inline F local_abs(const B &b)
{
  F v(0);
  for(const auto &a:b.blocks)
    if(a.LocalHeight() && a.LocalWidth()) v=std::max(v,El::MaxAbs(a.LockedMatrix()));
  return v;
}
inline void equal(const B &a,const B &b)
{
  for(size_t k=0;k<a.blocks.size();++k)
    {
      auto &l=a.blocks[k].LockedMatrix(), &r=b.blocks[k].LockedMatrix();
      for(El::Int j=0;j<l.Width();++j)
        for(El::Int i=0;i<l.Height();++i)
          if(l(i,j)!=r(i,j)) throw std::runtime_error("cached product mismatch");
    }
}

// Only the main residual pass publishes -XY and the raw trace. The ordinary
// internal step explicitly enables consumption. Other paths keep native
// callbacks, even during an external step with the same addresses.
struct Frame
{
  Frame *previous=current;
  const B &x,&y;
  F trace;
  std::unique_ptr<B> t,w;
  bool pending=maxima, ordinary=false;
  Frame(const B &X,const B &Y):x(X),y(Y)
  { current=(reuse || maxima) ? this : nullptr; }
  ~Frame(){current=previous;}
  Frame(const Frame &)=delete;

  // Eigenvalues of XY are real and positive. The RMS relative deviation
  // from mu equals sqrt(Tr((XY-mu I)^2)/(n mu^2)), invariant under changes
  // of basis. It is a heuristic for choosing the direction only.
  bool predictor(size_t n,const F &mu) const
  {
    if(!ordinary || !skip || !t || mu<=F(0)) return false;
    if(skip<10000)
      {
        F local(0);
        for(const auto &a:t->blocks)
          {
            if(!a.Height()) continue;
            El::DistMatrix<F> at(a.Grid());
            El::Transpose(a,at);
            F part=El::Dot(a,at);
            if(!a.DistComm().Rank()) local+=part;
          }
        const auto square=El::mpi::AllReduce(local,El::mpi::SUM,El::mpi::COMM_WORLD);
        const F k=F(skip)/F(100);
        if(El::Abs(square-F(n)*mu*mu)>k*k*F(n)*mu*mu) return false;
      }
    if(!El::mpi::Rank()) ++hits[skipped];
    return true;
  }

  void finish(size_t n,F &dual_error,F &matrix_error,F &r)
  {
    trace=frobenius_product_symmetric(x,y);
    const F mu=trace/n;
    t=std::make_unique<B>(x);
    scale_multiply_add(F(-1),x,y,F(0),*t);
    // The diagonal can be highly cancelling. Never recover -XY by
    // subtracting mu from a rounded sum.
    r=0;
    for(auto &a:t->blocks)
      for(El::Int j=0;j<a.LocalWidth();++j)
        {
          const auto column=a.GlobalCol(j);
          for(El::Int i=0;i<a.LocalHeight();++i)
            {
              const auto &v=a.LockedMatrix()(i,j);
              if(a.GlobalRow(i)==column) r=std::max(r,El::Abs(v+mu));
              else if(cmp(abs(v.gmp_float),r.gmp_float)>0)
                r=El::Abs(v);
            }
        }
    Timer clock(maximum);
    if(pending)
      {
        F v[3]={dual_error,matrix_error,r};
        El::mpi::AllReduce(v,3,El::mpi::MAX,El::mpi::COMM_WORLD);
        dual_error=v[0]; matrix_error=v[1]; r=v[2];
        ++hits[merged];
        pending=false;
      }
    else r=El::mpi::AllReduce(r,El::mpi::MAX,El::mpi::COMM_WORLD);
    if(!reuse) t.reset();
  }
};
inline bool defer(){return current && current->pending;}
inline bool match(const B &x,const B &y)
{
  return current && current->t && &current->x==&x && &current->y==&y;
}
inline void negative(const B &x,const B &y,B &r)
{
  if(match(x,y) && current->ordinary)
    {
      if(verify)
        {
          scale_multiply_add(F(-1),x,y,F(0),r);
          equal(r,*current->t);
        }
      r=*current->t;
      ++hits[xy];
    }
  else scale_multiply_add(F(-1),x,y,F(0),r);
}
inline void weighted(const B &p,const B &y,B &z)
{
  if(!current || !current->ordinary || !current->t || &current->y!=&y)
    return scale_multiply_add(F(1),p,y,F(0),z);
  if(!current->w)
    {
      scale_multiply_add(F(1),p,y,F(0),z);
      current->w=std::make_unique<B>(z);
    }
  else
    {
      if(verify)
        {
          scale_multiply_add(F(1),p,y,F(0),z);
          equal(z,*current->w);
        }
      z=*current->w;
      ++hits[py];
    }
}
}
