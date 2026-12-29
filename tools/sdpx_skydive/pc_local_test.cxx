// Local vector primitives at 512 bits. Each MPI rank checks its own inputs
// against exact dyadic data and a known non-dyadic triangular solution.
#include "pc_local.hxx"
#include <iostream>
#include <random>
#include <vector>

namespace
{
using namespace sdpx_pc;
using Count = unsigned long long;
std::mt19937_64 rng;
int errors=0;
Count outputs=0;
double max_tri=0, max_mv=0;

mpz_class random_integer(int words)
{
  mpz_class v=1;
  for(int t=0;t<words;++t) v=(v<<64)+static_cast<unsigned long>(rng());
  if(rng()&1) v=-v;
  return v;
}

void assign(F &out,const mpz_class &v,int shift)
{
  out.gmp_float=v;
  if(shift<0) out.gmp_float>>=-shift;
  else out.gmp_float<<=shift;
}

mpq_class exact(const F &f)
{
  mpq_class v;
  mpq_set_f(v.get_mpq_t(),f.gmp_float.get_mpf_t());
  return v;
}

void check(bool ok,const char *what,int n)
{
  if(!ok && errors++<4)
    std::cerr<<what<<" n="<<n<<" rank="<<El::mpi::Rank()<<"\n";
}

void triangular(int n,bool upper,bool transpose,bool simd,bool wide)
{
  // op(L) = 3 diag(2^r) T diag(2^s), x = diag(2^-s) u / 3.
  // T and u are integers with independent signs. T is diagonally dominant.
  const bool backward=upper!=transpose;
  const auto r=[&](int i){return (i%2 ? 1 : -1)*(wide ? 1200 : 21);};
  const auto s=[&](int j){return (j%2 ? -1 : 1)*(wide ? 1550 : 33);};
  std::vector<mpz_class> u(n);
  for(auto &v:u) v=random_integer(5);
  M backing(n+3,n+2), rhs(n+2,1), a,x;
  El::Fill(backing,F(-12347)); El::Fill(rhs,F(913));
  El::View(a,backing,2,1,n,n);
  El::View(x,rhs,1,0,n,1);
  for(int i=0;i<n;++i)
    {
      mpz_class sum=0;
      for(int j=backward?i:0;j<(backward?n:i+1);++j)
        {
          mpz_class v=random_integer(2);
          if(j==i) v=abs(v)<<10;
          else if((i+j)%11==7) v=0;
          assign(transpose?a(j,i):a(i,j),3*v,r(i)+s(j)-128);
          mpz_addmul(sum.get_mpz_t(),v.get_mpz_t(),u[j].get_mpz_t());
        }
      assign(x(i,0),sum,r(i)-448);
    }
  const auto before=pc_local_stats();
  trsv(a,x,upper,transpose,simd);
  const auto &after=pc_local_stats();
  const Count vector=after.tri_vector_terms-before.tri_vector_terms;
  const Count total=Count(n)*(n-1)/2;
  check(after.tri_terms-before.tri_terms==total && vector<=total,"tri counts",n);
  check((vector>0)==(simd && n>=16 && !wide),"tri dispatch",n);
  check(rhs(0,0)==F(913) && rhs(n+1,0)==F(913),"tri view guard",n);
  for(int i=0;i<n;++i)
    {
      mpq_class v=3*exact(x(i,0));
      const int shift=s(i)+320;
      if(shift>=0) v<<=shift;
      else v>>=-shift;
      const mpq_class err=abs((v-u[i])/u[i]);
      max_tri=std::max(max_tri,err.get_d());
      check((err<<480)<=1,"tri forward error",n);
      ++outputs;
    }
}

void matrix_vector(int m,int k,bool transpose,bool minus,bool simd,bool wide)
{
  const int h=transpose?k:m, w=transpose?m:k;
  M storage(h+5,w+3),v(m+2,1),p,x(k,1),y;
  El::Fill(storage,F(607)); El::Fill(v,F(-43));
  El::View(p,storage,3,1,h,w);
  El::View(y,v,1,0,m,1);
  std::vector<mpz_class> u(k), ref(m), norm(m);
  for(int i=0;i<m;++i)
    {
      ref[i]=random_integer(7);
      assign(y(i,0),ref[i],-448);
      ref[i]<<=448;
      norm[i]=abs(ref[i]);
    }
  for(int j=0;j<k;++j)
    {
      const int scale=wide?(j%2 ? 1600 : -1600):0;
      u[j]=random_integer(7);
      if(j%17==4) u[j]=0;
      assign(x(j,0),u[j],scale-448);
      for(int i=0;i<m;++i)
        {
          mpz_class z=random_integer(7);
          if((i+j)%13==5) z=0;
          assign(transpose?p(j,i):p(i,j),z,-448-scale);
          mpz_class product=z*u[j];
          if(minus) ref[i]-=product;
          else ref[i]+=product;
          norm[i]+=abs(product);
        }
    }
  const auto before=pc_local_stats();
  gemv(p,x,y,transpose,minus,simd);
  const auto &after=pc_local_stats();
  const Count vector=after.mv_vector_terms-before.mv_vector_terms;
  check(after.mv_terms-before.mv_terms==Count(m)*k && vector<=Count(m)*k,
        "gemv counts",k);
  check((vector>0)==(simd && m>=4 && k>=8 && !wide),"gemv dispatch",k);
  check(v(0,0)==F(-43) && v(m+1,0)==F(-43),"gemv view guard",k);
  for(int i=0;i<m;++i)
    {
      const mpq_class err=abs(((exact(y(i,0))<<896)-ref[i])/norm[i]);
      max_mv=std::max(max_mv,err.get_d());
      check((err<<480)<=1,"gemv backward error",k);
      ++outputs;
    }
}

void cancellation(bool minus)
{
  // The leading and trailing products cancel across three IFMA panels.
  M a(13,129),x(129,1),y(13,1);
  El::Zero(a); El::Fill(x,F(1)); El::Fill(y,F(1));
  for(int i=0;i<13;++i)
    {
      assign(a(i,0),1,900);
      a(i,64)=1;
      assign(a(i,128),-1,900);
    }
  gemv(a,x,y,false,minus,true);
  for(int i=0;i<13;++i)
    {
      check(y(i,0)==F(minus?0:2),"cross-panel cancellation",129);
      ++outputs;
    }
}
}

int main(int argc,char **argv)
{
  El::Environment env(argc,argv);
  El::gmp::SetPrecision(512);
  const bool has_ifma=sdpx_dot::ifma::available();
  for(bool simd:{false,true})
    {
      if(simd && !has_ifma) continue;
      rng.seed(11577+El::mpi::Rank());
      for(bool trans:{false,true})
        for(bool sign:{false,true})
          {
            for(int n:{1,15,16,33,65,96,146,192})
              triangular(n,sign,trans,simd,false);
            triangular(67,sign,trans,simd,true);
            for(auto dims:{std::pair<int,int>{1,1},{5,9},{17,65},{71,146},{192,192},{146,33}})
              matrix_vector(dims.first,dims.second,trans,sign,simd,false);
            matrix_vector(21,69,trans,sign,simd,true);
          }
    }
  if(has_ifma) { cancellation(false); cancellation(true); }
  errors=El::mpi::AllReduce(errors,El::mpi::SUM,El::mpi::COMM_WORLD);
  if(!El::mpi::Rank())
    {
      const auto &s=sdpx_pc::pc_local_stats();
      std::cout<<"pc_local checks "<<(errors?"failed":"passed")<<" IFMA="<<has_ifma
               <<" rank0_outputs="<<outputs<<" max_tri="<<max_tri<<" max_mv="<<max_mv
               <<" tri_vector_terms="<<s.tri_vector_terms
               <<" mv_vector_terms="<<s.mv_vector_terms<<" errors="<<errors<<"\n";
    }
  return errors?1:0;
}
