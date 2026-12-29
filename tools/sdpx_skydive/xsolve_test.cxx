// Compare both triangular solves to an exact rational solution and Elemental.
#include "xsolve.hxx"
#include <random>

namespace
{
using namespace sdpx_xsolve;

F scaled(const mpz_class &z,int shift)
{
  F v;
  v.gmp_float=z;
  if(shift<0) v.gmp_float>>=-shift;
  else v.gmp_float<<=shift;
  return v;
}

// L=3 D T with D diagonal (powers of two), T lower triangular and integral.
// B=D T T^T U H for diagonal H gives the exact solution D^-1 U H / 9.
// The unused upper triangle is deliberately nonzero.
int run(int n,int width,int spread=0)
{
  D l(n,n),b(n,width);
  auto t=[](int i,int j){ return i==j ? 512 : (7*i+5*j+i*j)%11-5; };
  auto d=[=](int i){ return 2*spread*i/(n-1)-spread; };
  auto h=[](int j){ return -450+36*(j%9-4); };
  for(I j=0;j<l.LocalWidth();++j)
    for(I i=0;i<l.LocalHeight();++i)
      {
        const I r=l.GlobalRow(i),c=l.GlobalCol(j);
        l.SetLocal(i,j,c>r ? F(-991) : scaled(3*t(r,c),d(r)));
      }
  std::mt19937_64 random(62193);
  std::vector<mpz_class> u(n*width),v(n);
  for(int j=0;j<width;++j)
    {
      for(int i=0;i<n;++i)
        {
          auto &z=u[j*n+i];
          z=1;
          for(int k=0;k<7;++k) z=(z<<64)+static_cast<unsigned long>(random());
          if(random()%2) z=-z;
          if(j==3) z=0;
        }
      if(!b.IsLocalCol(j)) continue;
      for(int i=0;i<n;++i)
        {
          v[i]=0;
          for(int k=i;k<n;++k) v[i]+=t(k,i)*u[j*n+k];
        }
      for(I i=0;i<b.LocalHeight();++i)
        {
          const I r=b.GlobalRow(i);
          mpz_class z=0;
          for(int k=0;k<=r;++k) z+=t(r,k)*v[k];
          b.SetLocal(i,b.LocalCol(j),scaled(z,d(r)+h(j)));
        }
    }
  const auto before=counts;
  const auto old_checked=checked, old_distributed=distributed;
  if(!try_solve(l,b)) return 1;
  mpq_class worst=0;
  for(I j=0;j<b.LocalWidth();++j)
    for(I i=0;i<b.LocalHeight();++i)
      {
        const I r=b.GlobalRow(i),c=b.GlobalCol(j);
        mpq_class x;
        mpq_set_f(x.get_mpq_t(),b.LockedMatrix()(i,j).gmp_float.get_mpf_t());
        const int shift=d(r)-h(c);
        if(shift<0) x>>=-shift;
        else x<<=shift;
        const auto &z=u[c*n+r];
        mpq_class err=abs(9*x-z);
        if(z!=0) err/=abs(z);
        if(err>worst) worst=err;
      }
  const double error=El::mpi::AllReduce(worst.get_d(),El::mpi::MAX,b.DistComm());
  Count local[]={counts.solves-before.solves,counts.terms-before.terms,
                 counts.vector_terms-before.vector_terms,checked-old_checked,
                 distributed-old_distributed},total[5]={};
  MPI_Allreduce(local,total,5,MPI_UNSIGNED_LONG_LONG,MPI_SUM,b.DistComm().comm);
  if(!b.DistComm().Rank())
    std::cout<<"n="<<n<<" width="<<width<<" spread="<<spread<<" forward="<<error
             <<" terms="<<total[1]<<" vector_terms="<<total[2]<<"\n";
  return error>0x1p-485 || total[0]!=1 || total[1]!=Count(n)*(n-1)*width
         || total[2]>total[1] || (!spread && !total[2]) || total[3]!=Count(verify)
         || total[4]!=Count(b.Grid().Size()>1);
}

int reuse(bool ill)
{
  constexpr I n=23;
  std::vector<D> factors(1);
  auto &l=factors.front();
  El::Identity(l,n,n);
  const F pivot=F(1)<<(ill ? 160 : 5);
  l.Set(0,0,pivot);
  if(current) return 1;
  sdpx_tune::xinverse=true;
  const auto before=sdpx_tune::hits[sdpx_tune::guarded];
  const auto applied=sdpx_tune::hits[sdpx_tune::xapplied];
  Frame frame(factors);
  for(int pass=1;pass<=4;++pass)
    {
      D rhs(n,n);
      El::Fill(rhs,F(pass));
      if(!try_solve(l,rhs)) return 1;
      for(I j=0;j<rhs.LocalWidth();++j)
        for(I i=0;i<rhs.LocalHeight();++i)
          {
            F expected(pass);
            if(rhs.GlobalRow(i)==0) expected/=pivot*pivot;
            if(rhs.GetLocal(i,j)!=expected) return 1;
          }
    }
  sdpx_tune::xinverse=false;
  return sdpx_tune::hits[sdpx_tune::guarded]-before!=unsigned(ill) ||
         sdpx_tune::hits[sdpx_tune::xapplied]-applied!=unsigned(ill ? 0 : 4);
}

int unchanged(int n,bool bad)
{
  D l(n,n),b(n,3);
  El::Identity(l,n,n);
  if(bad) l.Set(n/2,n/2,F(0));
  El::Ones(b,n,3);
  if(try_solve(l,b)) return 1;
  for(I j=0;j<b.LocalWidth();++j)
    for(I i=0;i<b.LocalHeight();++i)
      if(b.GetLocal(i,j)!=F(1)) return 1;
  return 0;
}
} // namespace

int main(int argc,char **argv)
{
  El::Environment env(argc,argv);
  El::gmp::SetPrecision(512);
  sdpx_xsolve::enabled=true;
  int errors=unchanged(0,false);
  errors+=unchanged(2,false);
  errors+=unchanged(129,false);
  errors+=unchanged(19,true);
  errors+=run(13,13);
  sdpx_xsolve::verify=true;
  for(int n : {12,14,15,16,17,18,19,20,21,22,23,26,28,30,32}) errors+=run(n,n);
  errors+=run(25,1);
  errors+=run(47,11,160);
  errors+=run(128,5,1900);
  errors+=reuse(false);
  errors+=reuse(true);
  sdpx_xsolve::report();
  errors=El::mpi::AllReduce(errors,El::mpi::SUM,El::mpi::COMM_WORLD);
  if(!El::mpi::Rank()) std::cout<<"xsolve checks "<<(errors?"failed":"passed")<<"\n";
  return errors?1:0;
}
