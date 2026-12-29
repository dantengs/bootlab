#pragma once

#include <El.hpp>
#include "tuning.hxx"
#include <algorithm>
#include <vector>

// Small 512-bit symmetric blocks only. Use the f64 estimate solely as a
// shift. Neither a binary64 value nor convergence of an iteration is an
// acceptance criterion. Only the stored lower triangle defines A.
namespace bootlab_sdpx_step
{
using Real = El::BigFloat;
using Local = El::Matrix<Real>;
inline bool refine=false, verify=false;
struct Refinements
{
  int accepted=0, native=0, cleared=0, checked=0, sweeps=0;
  double max_error=0;
};
inline Refinements work;

namespace spectral
{
inline mpf_ptr raw(Real &x) { return x.gmp_float.get_mpf_t(); }
inline mpf_srcptr raw(const Real &x) { return x.gmp_float.get_mpf_t(); }

// Factor A-zI using only one square root and one reciprocal per column.
// A bad pivot always refuses the bound, including in the last column.
inline bool positive(const Local &a,const Real &z,Local &l)
{
  const int n=a.Height();
  Real tmp,inv;
  for(int j=0;j<n;++j)
    {
      for(int i=j;i<n;++i)
        {
          auto v=raw(l(i,j));
          if(i==j) mpf_sub(v,raw(a(i,j)),raw(z));
          else mpf_set(v,raw(a(i,j)));
          for(int k=0;k<j;++k)
            {
              mpf_mul(raw(tmp),raw(l(i,k)),raw(l(j,k)));
              mpf_sub(v,v,raw(tmp));
            }
          if(i==j)
            {
              if(mpf_sgn(v)<=0) return false;
              mpf_sqrt(v,v);
              mpf_ui_div(raw(inv),1,v);
            }
          else mpf_mul(v,v,raw(inv));
        }
    }
  return true;
}

inline void solve(const Local &l,Real *x)
{
  const int n=l.Height();
  Real tmp;
  for(int h=0;h<2;++h)
    for(int j=0;j<n;++j)
      {
        const int i=h ? n-1-j : j;
        auto v=raw(x[i]);
        for(int t=0;t<j;++t)
          {
            const int k=h ? n-1-t : t;
            mpf_mul(raw(tmp),raw(h ? l(k,i) : l(i,k)),raw(x[k]));
            mpf_sub(v,v,raw(tmp));
          }
        mpf_div(v,v,raw(l(i,i)));
      }
}

// Evaluate the Rayleigh quotient directly on A, independently of the
// shifted factor, including if the iteration converged to a different mode.
inline Real rayleigh(const Local &a,const Real *x)
{
  Real num(0),den(0),v,tmp;
  for(int i=0;i<a.Height();++i)
    {
      mpf_mul(raw(v),raw(x[i]),raw(x[i]));
      mpf_add(raw(den),raw(den),raw(v));
      mpf_set_ui(raw(v),0);
      for(int k=0;k<i;++k)
        {
          mpf_mul(raw(tmp),raw(a(i,k)),raw(x[k]));
          mpf_add(raw(v),raw(v),raw(tmp));
        }
      mpf_mul_2exp(raw(v),raw(v),1);
      mpf_mul(raw(tmp),raw(a(i,i)),raw(x[i]));
      mpf_add(raw(v),raw(v),raw(tmp));
      mpf_mul(raw(v),raw(v),raw(x[i]));
      mpf_add(raw(num),raw(num),raw(v));
    }
  return num/den;
}

// If A-(rho-tol)I is positive definite and rho is an actual quotient,
// rho-tol < lambda_min <= rho (up to rounding). A separate tighter
// scale check below rejects cancellation-dominated estimates. This is a
// numerical safeguard, not directed interval arithmetic.
inline bool smallest_bounded(const Local &a,const Real &scale,const Real &guess,
                             const Real *threshold,Real &result,bool &cleared)
{
  cleared=false;
  const int n=a.Height();
  if(n==1) { result=a(0,0); return true; }
  if(scale==Real(0)) { result=0; return true; }
  Local l(n,n);
  const Real tol=El::gmp::Precision()==512 ? scale*Real("1e-137") :
                  (scale >> (El::gmp::Precision()-56));
  if(threshold && guess>=*threshold-scale*Real("1e-10") && positive(a,*threshold+tol,l))
    {
      result=*threshold;
      cleared=true;
      return true;
    }
  Real shift=guess-scale*Real("1e-13");
  if(!positive(a,shift,l)) return false;
  // Seed the inverse iteration at the smallest diagonal pivot. Rescale
  // with a power of two to avoid expensive vector division.
  int start=0;
  for(int i=1;i<n;++i) if(l(i,i)<l(start,start)) start=i;
  std::vector<Real> x(n,Real(0));
  x[start]=1;
  for(int iter=1;iter<=14;++iter)
    {
      ++work.sweeps;
      solve(l,x.data());
      Real norm(0);
      for(const auto &v:x) norm=std::max(norm,El::Abs(v));
      if(norm==Real(0)) return false;
      const auto exp=raw(norm)->_mp_exp;
      if(exp < -2000000 || exp > 2000000) return false;
      for(auto &v:x)
        {
          if(exp>0) mpf_div_2exp(raw(v),raw(v),exp*GMP_NUMB_BITS);
          else if(exp<0) mpf_mul_2exp(raw(v),raw(v),-exp*GMP_NUMB_BITS);
        }
      if(iter!=7 && iter!=14) continue;
      const Real rho=rayleigh(a,x.data());
      if(El::Abs(rho)<scale*Real("1e-10")) return false;
      Local check(n,n);
      if(positive(a,rho-tol,check))
        {
          // Use the conservative end, including when gamma is close to 1.
          result=rho-tol;
          return true;
        }
    }
  return false;
}
}
}
