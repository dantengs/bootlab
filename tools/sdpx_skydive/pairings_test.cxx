// Cross-check both distributed output layouts with the original dense
// formulas. Include the empty odd-parity normalization block and grids
// with fewer columns than ranks.
#include "pairings.hxx"
#include <iostream>
#include <random>

namespace
{
using namespace sdpx_pair;
struct Info
{
  std::vector<size_t> block_indices{1,0,2,3}, dimensions{2,1,2,1}, num_points{29,45,1,17};
};
struct Diagonal { std::vector<D> blocks; };
using Output=std::array<std::vector<Blocks>,2>;

template<class Fn>
void fill(D &a,Fn value)
{
  for(I j=0;j<a.LocalWidth();++j)
    for(I i=0;i<a.LocalHeight();++i)
      a.Matrix()(i,j)=value(a.GlobalRow(i),a.GlobalCol(j));
}

F noise(I i,I j)
{
  std::mt19937_64 rng(401+113*i+17*j);
  mpz_class z=0;
  for(int k=0;k<7;++k) z=(z<<64)+static_cast<unsigned long>(rng());
  F v;
  v.gmp_float=z;
  v.gmp_float>>=448;
  if(rng()&1) v.gmp_float=-v.gmp_float;
  return v;
}
}

int main(int argc,char **argv)
{
  using namespace sdpx_pair;
  El::Environment env(argc,argv);
  El::gmp::SetPrecision(512);
  const auto comm=El::mpi::COMM_WORLD;
  const El::Grid grid(comm);
  Info info;
  Diagonal L,Y;
  std::vector<D> bases;
  Output ax,ay;
  int expected=0;
  for(auto id:info.block_indices)
    for(int p=0;p<2;++p)
      {
        const I d=info.dimensions[id],q=info.num_points[id],h=(q+1-p)/2,n=h*d;
        L.blocks.emplace_back(n,n,grid);
        Y.blocks.emplace_back(n,n,grid);
        bases.emplace_back(n,d*q,grid);
        fill(L.blocks.back(),[](I i,I j)
          {
            if(i<j) return F(-500);
            if(i==j) return F(25+i%3);
            return noise(i,j);
          });
        fill(Y.blocks.back(),[](I i,I j)
          {
            if(i==j) return F(30+i%5);
            return noise(std::max(i,j),std::min(i,j));
          });
        fill(bases.back(),[=](I i,I j)
          {
            if(i/h!=j/q) return F(0);
            F v=noise(i%h,j%q);
            if(id==3 && i%2) v.gmp_float>>=1400;
            return v;
          });
        expected+=d*d*q*q;
      }
  int errors=0;
  if(run(info,L,Y,bases,ax,ay)) ++errors;
  enabled=true;
  verify=true;
  const int ready=El::mpi::AllReduce(int(sdpx_dot::ifma::available()),El::mpi::MIN,comm);
  if(!ready)
    {
      if(run(info,L,Y,bases,ax,ay)) ++errors;
      if(!grid.Rank()) std::cout<<"pairings IFMA unavailable, fallback checked\n";
      return errors?1:0;
    }
  if(!run(info,L,Y,bases,ax,ay)) ++errors;
  if(El::mpi::AllReduce(int(stats.checked),El::mpi::SUM,comm)!=expected ||
     !El::mpi::AllReduce(int(stats.vector_terms),El::mpi::SUM,comm) ||
     !El::mpi::AllReduce(int(solves.vector_terms),El::mpi::SUM,comm) ||
     stats.vector_terms>stats.terms || solves.vector_terms>solves.terms) ++errors;
  for(int p=0;p<2;++p)
    if(ax[p].size()!=bases.size() || ay[p].size()!=bases.size()/2) ++errors;
  report();

  // One rank corrupts just one input. The entire grid must reject it.
  auto &b=bases[2];
  b.Set(0,29,F(1));
  if(run(info,L,Y,bases,ax,ay)) ++errors;
  b.Set(0,29,F(0));
  if(!run(info,L,Y,bases,ax,ay)) ++errors;
  // A bad value on a single output owner must fail verification everywhere.
  ax[0][0][0][0].Set(0,0,F(-1));
  bool caught=false;
  try { check_native(L.blocks[0],Y.blocks[0],bases[0],1,45,ax[0][0],ay[0][0]); }
  catch(const std::runtime_error &) { caught=true; }
  if(!caught) ++errors;
  errors=El::mpi::AllReduce(errors,El::mpi::SUM,comm);
  if(!grid.Rank()) std::cout<<"pairings "<<(errors?"failed":"passed")
                            <<" entries="<<expected<<" errors="<<errors<<"\n";
  return errors?1:0;
}
