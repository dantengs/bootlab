#pragma once
#include "step_refine.hxx"
#include "xsolve.hxx"

// A <- L^-1 A L^-T via two batches of column solves. Transpose twice
// even when A is nearly symmetric, matching the order used by Elemental.
namespace bootlab_sdpx_step
{
inline sdpx_schur::Stats congruences;
inline int checked_transforms=0;
inline double transform_error=0;

inline bool transform(const sdpx_dot::D &l,sdpx_dot::D &a)
{
  const auto n=l.Height();
  if(!refine || n<12 || n>48 || l.Width()!=n || a.Height()!=n || a.Width()!=n ||
     !sdpx_tune::supported() || !sdpx_dot::ifma::requested())
    return false;
  int valid=sdpx_dot::ifma::available();
  const bool multi=l.Grid().Size()>1;
  if(multi) valid=El::mpi::AllReduce(valid,El::mpi::MIN,l.DistComm());
  if(!valid) return false;
  std::optional<sdpx_dot::D> reference;
  if(verify)
    {
      reference.emplace(a);
      El::Trsm(El::RIGHT,El::LOWER,El::TRANSPOSE,El::NON_UNIT,Real(1),l,*reference);
      El::Trsm(El::LEFT,El::LOWER,El::NORMAL,El::NON_UNIT,Real(1),l,*reference);
    }
  if(multi)
    {
      El::DistMatrix<Real,El::STAR,El::STAR> factor(l);
      El::DistMatrix<Real,El::STAR,El::VR> t(l.Grid()),u(l.Grid());
      El::Transpose(a,t);
      sdpx_xsolve::lower(factor.LockedMatrix(),t.Matrix(),congruences);
      El::Transpose(t,u);
      sdpx_xsolve::lower(factor.LockedMatrix(),u.Matrix(),congruences);
      a=u;
    }
  else
    {
      Local t;
      El::Transpose(a.LockedMatrix(),t);
      sdpx_xsolve::lower(l.LockedMatrix(),t,congruences);
      El::Transpose(t,a.Matrix());
      sdpx_xsolve::lower(l.LockedMatrix(),a.Matrix(),congruences);
    }
  if(reference)
    {
      double worst=0;
      for(int j=0;j<a.LocalWidth();++j)
        for(int i=0;i<a.LocalHeight();++i)
          {
            const auto &r=reference->LockedMatrix()(i,j);
            const Real err=El::Abs(a.LockedMatrix()(i,j)-r)/std::max(Real(1),El::Abs(r));
            worst=std::max(worst,static_cast<double>(err));
          }
      worst=El::mpi::AllReduce(worst,El::mpi::MAX,a.DistComm());
      if(!(worst<1e-55)) throw std::runtime_error("step congruence mismatch");
      transform_error=std::max(transform_error,worst);
      if(!a.DistComm().Rank()) ++checked_transforms;
    }
  if(!a.DistComm().Rank()) ++congruences.solves;
  return true;
}

inline void report_transforms()
{
  if(!refine) return;
  const auto &s=congruences;
  unsigned long long fields[]={s.solves,s.vector_terms,s.terms,
                               static_cast<unsigned long long>(checked_transforms)},sum[4]={};
  MPI_Reduce(fields,sum,4,MPI_UNSIGNED_LONG_LONG,MPI_SUM,0,MPI_COMM_WORLD);
  const auto err=El::mpi::AllReduce(transform_error,El::mpi::MAX,El::mpi::COMM_WORLD);
  if(!El::mpi::Rank())
    std::cerr<<"BOOTLAB_CONGRUENCE transforms="<<sum[0]<<" vector_terms="<<sum[1]
             <<" terms="<<sum[2]<<" checked="<<sum[3]<<" max_error="<<err<<'\n';
}
}
