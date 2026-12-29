#pragma once
#include "exact_dot.hxx"
#include <memory>

// Only the basis matrices of the fixed central SDP live across iterations.
// In a distributed block each basis is gathered at most once. The amplitude
// vector, Z and the results have a lifetime of one call.
namespace sdpx_basis
{
using namespace sdpx_dot;
using Replica=El::DistMatrix<F,El::STAR,El::STAR>;
struct Cache;
inline thread_local Cache *current=nullptr;
struct Cache
{
  Cache *previous=current;
  struct Entry {const D *key; std::unique_ptr<Replica> copy;};
  std::vector<Entry> entries;
  explicit Cache(const std::vector<D> &matrices)
  {
    current=nullptr;
    if(!enabled() || !(sdpx_tune::bases || sdpx_tune::projected) || !sdpx_tune::supported()) return;
    size_t available=65536;
    for(auto &a:matrices)
      {
        const I h=a.Height(),w=a.Width();
        if(a.Grid().Size()<2 || h<1 || w<1 || h>128 || w>128 || size_t(h*w)>available) continue;
        entries.push_back({&a,nullptr});
        available-=h*w;
      }
    current=this;
  }
  Cache(const Cache&)=delete;
  ~Cache(){current=previous;}
  const M *get(const D &a)
  {
    for(auto &e:entries)
      if(e.key==&a)
        {
          if(!e.copy)
            {
              e.copy=std::make_unique<Replica>(a);
              ++sdpx_tune::hits[sdpx_tune::basis_loads];
            }
          return &e.copy->LockedMatrix();
        }
    return nullptr;
  }
};

inline bool valid(const D &a,const D *v,I n,I d)
{
  if(!current || n<1 || n>128 || d<1 || d>3 ||
     a.Width()!=1 || a.Height()!=n*d*(d+1)/2 || a.Grid().Size()<2) return false;
  for(int p=0;p<2;++p)
    if(v[p].Width()!=n || !v[p].Height() || v[p].Height()*d>128) return false;
  return true;
}

inline bool weighted(const D &a,const D *v,D *out,I n,I d)
{
  if(!sdpx_tune::bases || !valid(a,v,n,d)) return false;
  const M *mat[]={current->get(v[0]),current->get(v[1])};
  if(!mat[0] || !mat[1]) return false;
  Replica amplitudes(a);
  for(int p=0;p<2;++p)
    {
      const M &q=*mat[p];
      const I h=q.Height();
      for(I j=0;j<d;++j)
        for(I i=0;i<=j;++i)
          {
            const I pos=(j*(j+1)/2+i)*n;
            M scaled(q);
            auto vec=El::LockedView(amplitudes.LockedMatrix(),pos,0,n,1);
            El::DiagonalScale(El::RIGHT,El::NORMAL,vec,scaled);
            auto dst=El::View(out[p],i*h,j*h,h,h);
            local_product(false,true,F(i==j ? 1.0 : 0.5),q,scaled,F(0),dst);
          }
      if(d>1) El::MakeSymmetric(El::UPPER,out[p]);
      ++sdpx_tune::hits[sdpx_tune::weights];
    }
  return true;
}

// Zq and its final scalar product use the same owner for an entire column.
// Accumulate both parities before the single redistribution to the dx grid.
inline bool projected(const D *z,const D *v,D &dx,I n,I d)
{
  if(!sdpx_tune::projected || !valid(dx,v,n,d)) return false;
  const M *mat[]={current->get(v[0]),current->get(v[1])};
  if(!mat[0] || !mat[1]) return false;
  El::DistMatrix<F,El::VR,El::STAR> traces(dx.Height(),1,dx.Grid());
  El::Zero(traces);
  F tmp;
  for(int p=0;p<2;++p)
    {
      Replica full(z[p]);
      const M &q=*mat[p];
      const I h=q.Height();
      for(I j=0;j<d;++j)
        for(I i=0;i<=j;++i)
          {
            const I pos=(j*(j+1)/2+i)*n;
            auto block=El::LockedView(full.LockedMatrix(),i*h,j*h,h,h);
            El::DistMatrix<F,El::STAR,El::VR> t(dx.Grid());
            t.AlignRows((traces.ColAlign()+pos)%dx.Grid().Size());
            t.Resize(h,n);
            local_product(false,false,F(1),block,q,F(0),t);
            for(I k=0;k<t.LocalWidth();++k)
              {
                const I col=t.GlobalCol(k);
                if(!traces.IsLocalRow(pos+col)) throw std::logic_error("trace ownership");
                auto dst=traces.Matrix()(traces.LocalRow(pos+col),0).gmp_float.get_mpf_t();
                for(I r=0;r<h;++r)
                  {
                    mpf_mul(tmp.gmp_float.get_mpf_t(),t.LockedMatrix()(r,k).gmp_float.get_mpf_t(),
                            q(r,col).gmp_float.get_mpf_t());
                    mpf_add(dst,dst,tmp.gmp_float.get_mpf_t());
                  }
              }
            sdpx_tune::hits[sdpx_tune::traces]+=t.LocalWidth();
          }
    }
  D result(traces);
  El::Axpy(F(-1),result,dx);
  return true;
}

inline void check(const D &actual,const D &ref)
{
  double worst=0;
  for(I j=0;j<ref.LocalWidth();++j)
    for(I i=0;i<ref.LocalHeight();++i)
      {
        const auto &value=ref.LockedMatrix()(i,j).gmp_float;
        mpf_class scale=abs(value);
        if(scale<1) scale=1;
        mpf_class error=abs(actual.LockedMatrix()(i,j).gmp_float-value)/scale;
        worst=std::max(worst,error.get_d());
      }
  if(!(El::mpi::AllReduce(worst,El::mpi::MAX,ref.DistComm())<1e-65))
    throw std::runtime_error("weighted constraint or Schur RHS mismatch");
}
}
