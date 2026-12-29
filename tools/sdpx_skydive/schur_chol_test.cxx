// Independent upper Cholesky checks for one or more MPI ranks at 512 bits.
// Reconstruct every entry of R^T R from the stored dyadics with GMP integers.
#include "schur_chol.hxx"
#include "s_factor.hxx"
#include "q_column.hxx"
#include <iostream>
#include <random>
#include <vector>

namespace
{
using sdpx_dot::D;
using sdpx_dot::F;
using sdpx_dot::I;

mpq_class rational(const F &f)
{
  mpq_class q;
  mpq_set_f(q.get_mpq_t(),f.gmp_float.get_mpf_t());
  return q;
}

// Each diagonal of A is in [512,513), every |A_ij| in [1,2) off diagonal.
// A is strictly diagonally dominant and positive definite for these sizes.
// Q = D A D, with power-of-two scales varying across the columns. A spread
// of 96 gives a largest-to-smallest diagonal ratio of about 2^384.
mpq_class make_input(D &q,int spread)
{
  const int n=q.Height();
  auto exponent=[=](int i){ return (2*spread*i)/(n-1)-spread; };
  std::mt19937_64 rng(172929u+n);
  El::Fill(q,F(-32761)); // lower triangle is deliberately not a copy
  mpq_class max_q=0;
  for(int j=0;j<n;++j)
    for(int i=0;i<=j;++i)
      {
        mpz_class z=i==j ? 512 : 1;
        for(int d=0;d<6;++d) z=(z<<64)+static_cast<unsigned long>(rng());
        if(i!=j && (rng()&1)) z=-z;
        F f;
        f.gmp_float=z;
        f.gmp_float>>=384-exponent(i)-exponent(j);
        if(i==j && rational(f)>max_q) max_q=rational(f);
        if(q.IsLocal(i,j)) q.SetLocal(q.LocalRow(i),q.LocalCol(j),f);
      }
  return max_q;
}

// Bring each column to one common dyadic denominator. This preserves all
// stored guard words and avoids relying on either GEMM or the IFMA kernel.
struct Column
{
  std::vector<mpz_class> mantissa;
  unsigned long shift=0;
  Column(const El::Matrix<F> &r,int j) : mantissa(j+1)
  {
    std::vector<unsigned long> shifts(j+1);
    for(int t=0;t<=j;++t)
      {
        const auto q=rational(r(t,j));
        shifts[t]=mpz_sizeinbase(q.get_den_mpz_t(),2)-1;
        shift=std::max(shift,shifts[t]);
        mantissa[t]=q.get_num();
      }
    for(int t=0;t<=j;++t) mantissa[t]<<=shift-shifts[t];
  }
};

enum class Mode { blocked, streamed, lower, distributed, panels };
Mode mode=Mode::blocked;
bool decompose(D &a)
{
  if(mode==Mode::blocked) return sdpx_chol::try_chol(a);
  if(mode==Mode::streamed) return sdpx_column::factor(a,nullptr,512);
  // Poison is now in the upper triangle. Convert back for the common
  // independent reconstruction, including for a rejected last pivot.
  sdpx_tune::sf=true;
  sdpx_tune::sd=mode==Mode::distributed;
  sdpx_tune::srow=mode==Mode::panels;
  D p(a.Grid());
  El::Transpose(a,p);
  const bool ok=sdpx_s::factor(p);
  El::Transpose(p,a);
  return ok;
}

int positive(int n,int spread)
{
  D input(n,n);
  const mpq_class max_q=make_input(input,spread);
  D result(input);
  const auto world=El::mpi::COMM_WORLD;
  const int success=decompose(result) ? 1 : 0;
  if(!El::mpi::AllReduce(success,El::mpi::MIN,world))
    {
      if(!El::mpi::Rank())
        std::cerr<<"unexpected Cholesky fallback n="<<n<<" spread="<<spread<<"\n";
      return 1;
    }
  El::DistMatrix<F,El::STAR,El::STAR> full(result);
  std::vector<Column> r;
  r.reserve(n);
  int error=0;
  for(int j=0;j<n;++j)
    {
      if(full.LockedMatrix()(j,j).gmp_float<=0) error=1;
      r.emplace_back(full.LockedMatrix(),j);
    }
  mpq_class worst_abs=0,worst_relative=0;
  int count=0;
  for(I jj=0;jj<input.LocalWidth();++jj)
    for(I ii=0;ii<input.LocalHeight();++ii)
      {
        const I i=input.GlobalRow(ii),j=input.GlobalCol(jj);
        if(i>j) continue;
        ++count;
        mpz_class sum=0;
        for(I t=0;t<=i;++t)
          mpz_addmul(sum.get_mpz_t(),r[i].mantissa[t].get_mpz_t(),
                     r[j].mantissa[t].get_mpz_t());
        mpq_class reconstructed(sum);
        reconstructed>>=r[i].shift+r[j].shift;
        const auto q=rational(input.LockedMatrix()(ii,jj));
        const mpq_class delta=abs(reconstructed-q);
        const mpq_class relative=delta/abs(q);
        if(delta>worst_abs) worst_abs=delta;
        if(relative>worst_relative) worst_relative=relative;
      }
  // Componentwise residual also checks small rows of badly scaled Q.
  // Only the printed diagnostics are converted to binary64.
  const mpq_class relative_max=worst_abs/max_q;
  if((relative_max<<490)>1 || (worst_relative<<490)>1) error=1;
  const double norm=El::mpi::AllReduce(relative_max.get_d(),El::mpi::MAX,world);
  const double entry=El::mpi::AllReduce(worst_relative.get_d(),El::mpi::MAX,world);
  count=El::mpi::AllReduce(count,El::mpi::SUM,world);
  if(!El::mpi::Rank())
    std::cout<<"n="<<n<<" spread="<<spread<<" checked="<<count
             <<" max_abs_over_max_Q="<<norm<<" max_entrywise="<<entry<<"\n";
  return error || count!=n*(n+1)/2;
}

int fallback(int n,int kind)
{
  D q(n,n);
  El::Fill(q,F(-1997));
  for(I j=0;j<q.LocalWidth();++j)
    for(I i=0;i<q.LocalHeight();++i)
      {
        const I row=q.GlobalRow(i),col=q.GlobalCol(j);
        if(row<=col) q.SetLocal(i,j,F(row==col ? 4 : 0));
      }
  if(kind==1) q.Set(0,0,F(-1)); // initial negative pivot
  // Positive input diagonals. The last pivot becomes zero or negative
  // only after earlier panels have been factored and the last row updated.
  if(kind==2 || kind==3) q.Set(n-2,n-1,F(kind==2 ? 4 : 5));
  D before(q);
  int bad=decompose(q) ? 1 : 0;
  for(I j=0;j<q.LocalWidth();++j)
    for(I i=0;i<q.LocalHeight();++i)
      if(q.LockedMatrix()(i,j)!=before.LockedMatrix()(i,j)) bad=1;
  if(bad) std::cerr<<"Cholesky fallback changed input or succeeded, n="<<n
                   <<" kind="<<kind<<" rank="<<El::mpi::Rank()<<"\n";
  return bad;
}
}

int main(int argc,char **argv)
{
  El::Environment env(argc,argv);
  El::gmp::SetPrecision(512);
  int errors=fallback(63,0);
  errors+=fallback(193,0);
  errors+=positive(64,0);
  errors+=positive(96,0);
  errors+=positive(96,64);
  errors+=positive(146,0);
  errors+=positive(146,96);
  errors+=positive(192,0);
  errors+=fallback(64,1);
  errors+=fallback(96,2);
  errors+=fallback(146,3);
  sdpx_tune::tileout=true;
  for(auto m:{Mode::streamed,Mode::lower,Mode::distributed,Mode::panels})
    {
      mode=m;
      if(!El::mpi::Rank()) std::cout<<"additional mode="<<int(mode)<<"\n";
      errors+=positive(64,0);
      errors+=positive(93,64);
      errors+=positive(128,0);
      errors+=fallback(64,1);
      errors+=fallback(96,2);
      errors+=fallback(97,3);
      errors+=fallback(193,0);
      if(mode==Mode::streamed) errors+=positive(146,96);
      if(mode==Mode::lower)
        {
          errors+=positive(13,0);
          errors+=positive(47,0);
          errors+=fallback(11,0);
        }
    }
  errors=El::mpi::AllReduce(errors,El::mpi::MAX,El::mpi::COMM_WORLD);
  if(!El::mpi::Rank()) std::cout<<"schur_chol checks "<<(errors?"failed":"passed")<<"\n";
  return errors?1:0;
}
