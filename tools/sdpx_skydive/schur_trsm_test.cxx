// 512-bit Schur triangular solve. Run on one and four IFMA-capable ranks.
#include "schur_trsm.hxx"
#include <iostream>
#include <random>

namespace
{
using namespace sdpx_schur;

F scaled(const mpz_class &z, int exponent)
{
  F f;
  f.gmp_float=z;
  if(exponent<0) f.gmp_float >>= -exponent;
  else f.gmp_float <<= exponent;
  return f;
}

int coeff(int i, int j)
{
  return i==j ? 768 : ((i*11+j*37+i*j)%7)-3;
}

int factor(int i,int n,int spread)
{
  return (2*i*spread)/(n-1)-spread;
}

// L = 3 diag(2^r) T diag(2^s), X = diag(2^-s) U diag(2^h) / 3.
// T has diagonal 768, modest off-diagonal entries and a bounded inverse.
// B = diag(2^r) T U diag(2^h) is exact even though X is usually non-dyadic.
// Unscale before measuring forward error so small solution rows count too.
struct Problem
{
  const int n, width, spread;
  D l,b;
  std::vector<mpz_class> u;
  Problem(int n_,int width_,int spread_)
    : n(n_),width(width_),spread(spread_),l(n,n),b(n,width),u(n*width)
  {
    std::mt19937_64 rng(199527);
    for(auto &v : u)
      {
        v=1;
        for(int t=0;t<7;++t) v=(v<<64)+static_cast<unsigned long>(rng());
        if(rng()%2) v=-v;
      }
    for(int j=0;j<l.LocalWidth();++j)
      for(int i=0;i<l.LocalHeight();++i)
        {
          const int r=l.GlobalRow(i),s=l.GlobalCol(j);
          l.SetLocal(i,j,s>r ? F(-991) :
            scaled(3*coeff(r,s),factor(r,n,spread/2)+factor(s,n,spread)));
        }
    for(int j=0;j<b.LocalWidth();++j)
      for(int i=0;i<b.LocalHeight();++i)
        {
          const int r=b.GlobalRow(i),col=b.GlobalCol(j);
          mpz_class v=0;
          for(int t=0;t<=r;++t) v+=coeff(r,t)*u[col*n+t];
          b.SetLocal(i,j,scaled(v,factor(r,n,spread/2)+h(col)));
        }
  }
  static int h(int col) {return -450+23*(col%11-5);}

  // Relative forward error and residual in the equilibrated system.
  // All products and differences here are exact rationals.
  std::pair<double,double> error(const D &p) const
  {
    El::DistMatrix<F,El::STAR,El::VR> columns(p);
    mpq_class worst=0, residual=0;
    std::vector<mpq_class> e(n);
    for(int j=0;j<columns.LocalWidth();++j)
      {
        const int col=columns.GlobalCol(j);
        for(int i=0;i<n;++i)
          {
            const auto &v=columns.LockedMatrix()(i,j).gmp_float;
            mpq_set_f(e[i].get_mpq_t(),v.get_mpf_t());
            int shift=factor(i,n,spread)-h(col);
            if(shift>=0) e[i]<<=shift;
            else e[i]>>=-shift;
            e[i]=e[i]*3-u[col*n+i];
            mpq_class rel=abs(e[i]/u[col*n+i]);
            if(rel>worst) worst=rel;
            mpq_class r=0;
            mpz_class norm=0;
            for(int t=0;t<=i;++t)
              {
                r+=coeff(i,t)*e[t];
                norm+=abs(coeff(i,t)*u[col*n+t]);
              }
            r=abs(r)/norm;
            if(r>residual) residual=r;
          }
      }
    return {El::mpi::AllReduce(worst.get_d(),El::mpi::MAX,El::mpi::COMM_WORLD),
            El::mpi::AllReduce(residual.get_d(),El::mpi::MAX,El::mpi::COMM_WORLD)};
  }
};

int check(int n,int width,int spread)
{
  Problem p(n,width,spread);
  D actual(p.b), baseline(p.b);
  const auto before=stats();
  const bool used=try_trsm(p.l,actual);
  El::Trsm(El::LEFT,El::LOWER,El::NORMAL,El::NON_UNIT,F(1),p.l,baseline);
  auto err=p.error(actual), base=p.error(baseline);
  const auto &s=stats();
  Count local[]={s.solves-before.solves,s.terms-before.terms,
                 s.vector_terms-before.vector_terms,s.vectorized-before.vectorized};
  Count total[4]={};
  MPI_Allreduce(local,total,4,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
  if(!El::mpi::Rank())
    std::cout<<"n="<<n<<" width="<<width<<" spread="<<spread
             <<" forward="<<err.first<<" residual="<<err.second
             <<" baseline_forward="<<base.first<<" baseline_residual="<<base.second
             <<" terms="<<total[1]<<" vector_terms="<<total[2]<<"\n";
  constexpr double tolerance=0x1p-490;
  return !used || total[0]!=1 || total[1]!=Count(n)*(n-1)*width/2
         || total[2]>total[1] || (spread==0 && (!local[3] || !total[2]))
         || err.first>tolerance || err.second>tolerance
         || base.first>tolerance || base.second>tolerance;
}

int unchanged(int n,bool bad)
{
  Problem p(n,49,0);
  if(bad) p.l.Set(n/2,n/2,F(0));
  D actual(p.b);
  if(try_trsm(p.l,actual)) return 1;
  for(I j=0;j<actual.LocalWidth();++j)
    for(I i=0;i<actual.LocalHeight();++i)
      if(actual.GetLocal(i,j)!=p.b.GetLocal(i,j)) return 1;
  return 0;
}
}

int main(int argc,char **argv)
{
  El::Environment env(argc,argv);
  El::gmp::SetPrecision(512);
  int errors=unchanged(9,false);
  errors+=unchanged(47,true);
  errors+=check(16,47,0);
  errors+=check(33,49,0);
  errors+=check(78,146,0);
  errors+=check(96,146,160);
  errors+=check(128,47,1900);
  errors=El::mpi::AllReduce(errors,El::mpi::SUM,El::mpi::COMM_WORLD);
  if(!El::mpi::Rank()) std::cout<<"schur_trsm checks "<<(errors?"failed":"passed")<<"\n";
  return errors?1:0;
}
