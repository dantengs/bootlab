// Check the normalized integer Schur kernel independently on each rank.
// The 512-bit result must match native mpf_set_z including GMP guard words.
// A second, wider destination also checks every bit below that cut.
#include "schur_q.hxx"
#include "sdpb_util/Shared_Window_Array.hxx"
#include <iostream>
#include <random>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
namespace
{
using sdpx_q::Sum;
using Word = std::uint64_t;

int shared_reciprocals()
{
  using namespace sdpx_q;
  sdpx_tune::qrec=true;
  const auto world=El::mpi::COMM_WORLD;
  El::mpi::Comm local;
  MPI_Comm_split_type(world.comm,MPI_COMM_TYPE_SHARED,world.Rank(),MPI_INFO_NULL,&local.comm);
  if(local.Size()!=world.Size())
    {
      MPI_Comm_free(&local.comm);
      return 1; // This test requires one node.
    }
  int errors=0;
  for(int n:{1,3,19,146,1024})
    {
      const size_t packed=80*n;
      const size_t need=packed+packet_words*n;
      // Let rank zero alone report a smaller budget or no IFMA.
      errors+=packing_path(true,true,need,packed,n)!=Packing::shared;
      errors+=packing_path(true,false,need,packed,n)!=Packing::per_block;
      errors+=packing_path(true,true,packed,packed,n)!=Packing::per_block;
      errors+=packing_path(true,true,world.Rank()?need:need-1,packed,n)!=Packing::per_block;
      errors+=packing_path(true,true,world.Rank()?need:packed-1,packed,n)!=Packing::native;
      errors+=packing_path(world.Rank()!=0,true,need,packed,n)!=Packing::native;
      Shared_Window_Array<double> win(local,need+1);
      std::vector<F> norms(n);
      std::vector<Scale> scales;
      for(int pass=0;pass<2;++pass)
        {
          for(int j=0;j<n;++j)
            {
              norms[j]=F((j+pass)%11==1 ? 0 : 2*j+3+pass);
              if(j%2) norms[j].gmp_float<<=700;
              else norms[j].gmp_float>>=500;
            }
          if(!world.Rank()) win[packed-1]=win[need]=-1234.5;
          win.Fence();
          const auto before=sdpx_tune::hits[sdpx_tune::quotients];
          if(!share_scales(win,win.data+packed,norms,scales)) ++errors;
          auto calls=sdpx_tune::hits[sdpx_tune::quotients]-before;
          MPI_Allreduce(MPI_IN_PLACE,&calls,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,world.comm);
          unsigned long long want=0;
          for(int j=0;j<n;++j)
            {
              Scale ref;
              ref.prepare(norms[j]);
              want+=mpf_sgn(ref.norm)!=0;
              if(scales[j].norm!=ref.norm || scales[j].reciprocal!=ref.reciprocal) ++errors;
            }
          if(calls!=want || win[packed-1]!=-1234.5 || win[need]!=-1234.5) ++errors;
          win.Fence();
        }
    }
  MPI_Comm_free(&local.comm);
  if(!world.Rank()) std::cout<<"Q shared reciprocals errors="<<errors<<"\n";
  return errors;
}

int reciprocal_edges()
{
  using sdpx_dot::F;
  int checked=0,errors=0;
  sdpx_tune::qrec=true;
  const auto before=sdpx_tune::hits[sdpx_tune::boundary];
  for(int norm:{1,3,7,127,65537})
    for(int exponent:{-700,0,400})
      for(int power:{0,1,63,64,350,511})
        for(int places:{0,1,32,63,64,66,80,100})
          for(int delta:{-1,0,1})
            for(int sign:{-1,1})
              {
                F s(norm),x,ref;
                if(exponent>0) s.gmp_float<<=exponent;
                else s.gmp_float>>=-exponent;
                mpz_class number=(mpz_class(1)<<(power+places))+delta;
                x.gmp_float=sign*number;
                x.gmp_float>>=places+512;
                x*=s;
                sdpx_q::Scale engine;
                engine.prepare(s);
                mpz_class got,want;
                mpz_set_f(got.get_mpz_t(),engine.apply(x.gmp_float.get_mpf_t()));
                mpf_div(ref.gmp_float.get_mpf_t(),x.gmp_float.get_mpf_t(),s.gmp_float.get_mpf_t());
                ref.gmp_float<<=512;
                mpz_set_f(want.get_mpz_t(),ref.gmp_float.get_mpf_t());
                if(got!=want) ++errors;
                ++checked;
              }
  const auto edges=sdpx_tune::hits[sdpx_tune::boundary]-before;
  if(!El::mpi::Rank()) std::cout<<"Q reciprocal trials="<<checked<<" boundary="<<edges
                                <<" errors="<<errors<<"\n";
  return errors+(edges==0 || edges>=size_t(checked));
}

template<int Digits>
int compact_width()
{
  constexpr int bits=64*(Digits-2);
  std::mt19937_64 rng(71878+Digits+El::mpi::Rank());
  const mpz_class bound=(mpz_class(1)<<(bits+1))-1;
  int errors=0;
  for(int size:{1,7,8,65,1023,1024,1025,1493,2039,2040})
    for(int mode=0;mode<5;++mode)
      {
        const int g=(size+7)/8;
        std::vector<double> a(g*8*Digits),b(a.size());
        mpz_class want=0;
        for(int i=0;i<8*g;++i)
          {
            mpz_class x=0,y=0;
            if(i<size)
              {
                x=y=bound;
                if(mode==1 || (mode==2 && (i&1))) x=-x;
                if(mode==3) {x-=i;if(i&1) y=-y;}
                if(mode==4)
                  {
                    x=y=0;
                    for(int j=0;j<bits/64;++j)
                      {
                        x=(x<<64)+static_cast<unsigned long>(rng());
                        y=(y<<64)+static_cast<unsigned long>(rng());
                      }
                    if(rng()&1) x=-x;
                    if(rng()&1) y=-y;
                  }
                want+=x*y;
              }
            if(!sdpx_q::put<Digits>(a.data(),i,x.get_mpz_t()) ||
               !sdpx_q::put<Digits>(b.data(),i,y.get_mpz_t())) ++errors;
          }
        const auto sa=sdpx_q::column_sum<Digits>(a.data(),g);
        const auto sb=sdpx_q::column_sum<Digits>(b.data(),g);
        for(int width:{bits,1088})
          {
            mpf_class actual(0,width),ref(0,width);
            mpf_set_z(ref.get_mpf_t(),want.get_mpz_t());
            sdpx_q::dot<true,Digits>(a.data(),b.data(),g,sa,sb,actual.get_mpf_t());
            if(actual!=ref) ++errors;
            sdpx_q::dot<false,Digits>(a.data(),b.data(),g,sa,sb,actual.get_mpf_t());
            if(actual!=ref) ++errors;
          }
        mpz_class overflow=bound+1;
        if(sdpx_q::put<Digits>(a.data(),0,overflow.get_mpz_t())) ++errors;
      }
  if(!El::mpi::Rank()) std::cout<<"Q bits="<<bits<<" compact checks=200 errors="<<errors<<"\n";
  return errors;
}

struct Column
{
  // Deliberately offset from the allocation. Protect both ends and fill
  // every padding lane via put(0), just as the shared-memory path does.
  static constexpr double guard = -98765.0;
  std::vector<double> storage;
  Sum expected = {};
  mpz_class exact_sum=0;
  explicit Column(int groups) : storage(groups*80+2,guard) {}
  double *data() { return storage.data()+1; }

  bool insert(int row,const mpz_class &z)
  {
    if(!sdpx_q::put(data(),row,z.get_mpz_t())) return false;
    // Independent representation: divide the nonnegative biased integer
    // repeatedly by 2^52. No IFMA packing helper enters this reference.
    mpz_class biased = (mpz_class(1)<<519)+z;
    exact_sum+=biased;
    for(int d=0; d<10; ++d)
      {
        const Word digit = biased.get_ui() & ((Word(1)<<52)-1);
        Word actual;
        std::memcpy(&actual,data()+80*(row/8)+8*d+row%8,sizeof(actual));
        if(actual!=digit) return false;
        expected[d]+=digit;
        biased >>= 52;
      }
    return biased==0 && storage.front()==guard && storage.back()==guard;
  }
};

bool rejected()
{
  Column a(1);
  const auto before = a.storage;
  for(int bit : {513,575,576,1024})
    for(int sign : {-1,1})
      {
        const mpz_class z = mpz_class(sign)<<bit;
        if(sdpx_q::put(a.data(),7,z.get_mpz_t())
           || std::memcmp(before.data(),a.storage.data(),before.size()*sizeof(double)))
          return false;
      }
  return true;
}

mpz_class random_value(std::mt19937_64 &rng)
{
  mpz_class z = static_cast<unsigned long>(rng() & 1);
  for(int j=0; j<8; ++j) z=(z<<64)+static_cast<unsigned long>(rng());
  if(rng()%9==0) z=0;
  if(rng()&1) z=-z;
  return z;
}

bool check(int k,int mode,std::mt19937_64 &rng)
{
  const int groups=(k+7)/8;
  Column a(groups), b(groups);
  const mpz_class limit = (mpz_class(1)<<513)-1;
  mpz_class ref=0, square=0;
  // Fill in reverse order to exercise the padding before any valid rows.
  for(int i=8*groups-1; i>=0; --i)
    {
      mpz_class x=0,y=0;
      if(i<k)
        switch(mode)
          {
          case 0: break;
          case 1: x=limit; y=limit; break;
          case 2: x=-limit; y=limit; break;
          case 3: x=-1; y=-1; break; // maximal low radix-52 digits
          case 4:
            // (L-2)L - (L-1)^2 = -1 even across a carry chunk boundary.
            if(i==0) {x=limit-2; y=limit;}
            else if(i==k-1) {x=1-limit; y=limit-1;}
            break;
          case 5:
            x=limit; y=limit;
            if(i&1) y=-y;
            if((k&1) && i==k-1) x=0;
            break;
          case 6:
            x=mpz_class(1)<<((53*i+511)%513);
            y=mpz_class(1)<<((47*i+63)%513);
            if(i&1) x=-x;
            if(i&2) y=-y;
            break;
          default: x=random_value(rng); y=random_value(rng); break;
          }
      if(!a.insert(i,x) || !b.insert(i,y)) return false;
      mpz_addmul(ref.get_mpz_t(),x.get_mpz_t(),y.get_mpz_t());
      mpz_addmul(square.get_mpz_t(),x.get_mpz_t(),x.get_mpz_t());
    }
  if((mode==4 && k>1 && ref!=-1) || (mode==5 && ref!=0)) return false;
  const auto sa=sdpx_q::column_sum(a.data(),groups);
  const auto sb=sdpx_q::column_sum(b.data(),groups);
  if(groups<=255 && (sa!=a.expected || sb!=b.expected)) return false;
  auto agrees=[](const Sum &s,const Column &col)
  {
    mpz_class v=0;
    for(int d=9;d>=0;--d) v=(v<<52)+s[d];
    return mpz_congruent_2exp_p(v.get_mpz_t(),col.exact_sum.get_mpz_t(),521)!=0;
  };
  if(!agrees(sa,a) || !agrees(sb,b)) return false;
  for(int bits : {512,1088})
    {
      mpf_class got(17,bits), expected(0,bits);
      mpf_set_z(expected.get_mpf_t(),ref.get_mpz_t());
      sdpx_q::dot(a.data(),b.data(),groups,sa,sb,got.get_mpf_t());
      if(got!=expected) return false;
      sdpx_q::dot<true>(a.data(),b.data(),groups,sa,sb,got.get_mpf_t());
      if(mpf_cmp(got.get_mpf_t(),expected.get_mpf_t())) return false;
      // A diagonal product must also work with aliased input pointers.
      mpf_set_z(expected.get_mpf_t(),square.get_mpz_t());
      sdpx_q::dot(a.data(),a.data(),groups,sa,sa,got.get_mpf_t());
      if(mpf_cmp(got.get_mpf_t(),expected.get_mpf_t())) return false;
    }
  return true;
}
}
#endif

int main(int argc,char **argv)
{
  El::Environment env(argc,argv);
  El::gmp::SetPrecision(512);
  const int rank=El::mpi::Rank();
  int errors=0, cases=0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  const int ready=sdpx_dot::ifma::available() && rejected();
  if(!El::mpi::AllReduce(ready,El::mpi::MIN,El::mpi::COMM_WORLD)) ++errors;
  else
    {
      errors+=shared_reciprocals();
      errors+=reciprocal_edges();
      errors+=compact_width<6>()+compact_width<7>()+compact_width<8>()+compact_width<9>();
      std::mt19937_64 rng(19950816u+rank);
      for(int k : {1,7,8,9,63,64,65,1023,1024,1025,1493,2039,2040,2041,2048,4095,4096,4097,4468,7373,8191,8192})
        for(int mode=0; mode<10; ++mode)
          {
            ++cases;
            if(!check(k,mode,rng) && errors++<3)
              std::cerr<<"Schur Q mismatch rank="<<rank<<" k="<<k
                       <<" mode="<<mode<<'\n';
          }
    }
#else
  ++errors;
#endif
  errors=El::mpi::AllReduce(errors,El::mpi::SUM,El::mpi::COMM_WORLD);
  cases=El::mpi::AllReduce(cases,El::mpi::SUM,El::mpi::COMM_WORLD);
  if(!rank) std::cout<<"schur_q checks "<<(errors?"failed":"passed")
                     <<" cases="<<cases<<" errors="<<errors<<'\n';
  return errors?1:0;
}
