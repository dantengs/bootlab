// Exercise the actual predictor/corrector Frame on one world grid and on
// two disjoint grids. Build the two RHSs from independent integer solutions.
#include "pc_solve.hxx"
#include <iostream>

namespace
{
using namespace sdpx_pc;
int errors=0;
void require(bool ok,const char *what)
{
  if(!ok && errors++<4)
    std::cerr<<"pc_solve rank="<<El::mpi::Rank()<<" failed: "<<what<<'\n';
}

template<class Fn> void fill(D &d,Fn value)
{
  for(I j=0;j<d.LocalWidth();++j)
    for(I i=0;i<d.LocalHeight();++i)
      d.SetLocal(i,j,F(value(d.GlobalRow(i),d.GlobalCol(j))));
}

bool same(const Block_Vector &a,const Block_Vector &b)
{
  if(a.blocks.size()!=b.blocks.size()) return false;
  for(size_t k=0;k<a.blocks.size();++k)
    {
      const auto &v=a.blocks[k],&w=b.blocks[k];
      if(v.Height()!=w.Height() || v.Width()!=w.Width()) return false;
      for(I j=0;j<v.LocalWidth();++j)
        for(I i=0;i<v.LocalHeight();++i)
          if(v.LockedMatrix()(i,j)!=w.LockedMatrix()(i,j)) return false;
    }
  return true;
}

std::vector<size_t> ids(int color,int groups)
{
  std::vector<size_t> result;
  for(int i=color;i<3;i+=groups) result.push_back(i);
  return result;
}

// U is upper triangular. Each P_b is a signed row permutation of U with
// extra zero rows, scaled by 2, 3 or 6. Thus sum P_b^T P_b = (7U)^T(7U).
struct Case
{
  int n,epoch;
  std::vector<size_t> sizes,indices;
  Block_Diagonal_Matrix L;
  Block_Matrix P;
  Block_Vector dx,dy,expected_x,expected_y;

  Case(const El::Grid &g,int color,int groups,int width,int version)
    : n(width),epoch(version),sizes{size_t(n+2),size_t(n+7),size_t(n+11)},
      indices(ids(color,groups)),L(sizes,indices,3,g),P(sizes,n,indices,3,g),
      dx(sizes,indices,3,g),dy(std::vector<size_t>(3,n),indices,3,g),
      expected_x(dx),expected_y(dy)
  {
    for(size_t t=0;t<indices.size();++t)
      {
        const int b=indices[t];
        fill(L.blocks[t],[&](int i,int j){return i<j ? -999L : lower(b,i,j);});
        fill(P.blocks[t],[&](int i,int j){return off(b,i,j);});
      }
  }
  long upper(int i,int j) const
  {
    if(i>j) return 0;
    return i==j ? 32+epoch : (5*i+9*j+epoch)%7-3;
  }
  long lower(int b,int i,int j) const
  {
    if(i<j) return 0;
    return i==j ? 16+epoch+b : (11*i+7*j+b+epoch)%5-2;
  }
  long off(int b,int i,int j) const
  {
    const int row=(i+3*b+1)%sizes[b];
    const long scale=b==0 ? 2 : b==1 ? 3 : 6;
    return (i%2 ? -scale : scale)*upper(row,j);
  }

  void capture(D &q)
  {
    fill(q,[&](int i,int j){return i<=j ? 7*upper(i,j) : -711L;});
    auto *dest=Frame::destination(q);
    require((dest!=nullptr)==(El::mpi::Rank()==0),"factor capture owner");
    if(dest)
      {
        dest->Resize(n,n);
        for(int j=0;j<n;++j)
          for(int i=0;i<n;++i) (*dest)(i,j)=F(i<=j ? 7*upper(i,j) : -517L);
      }
  }

  // Given target (x_b,y), set w_b=L_b^T x_b, r_x=L_b(w_b-P_b y),
  // r_y,b=P_b^T w_b. The reduced system then has exact RHS R^T R y.
  // Each block contributes a distinct nonzero r_y,b once, not once per rank.
  void rhs(int pass)
  {
    const auto Y=[&](int i) -> long {return (3*i+13*pass+2*epoch)%23-9;};
    for(size_t t=0;t<indices.size();++t)
      {
        const int b=indices[t],k=sizes[b];
        const auto X=[&](int i) -> long {return (7*i+5*b+3*pass+epoch)%17-7;};
        std::vector<long> w(k),u(k),rx(k),ry(n);
        for(int i=0;i<k;++i)
          {
            for(int j=i;j<k;++j) w[i]+=lower(b,j,i)*X(j);
            u[i]=w[i];
            for(int j=0;j<n;++j)
              {
                ry[j]+=off(b,i,j)*w[i];
                u[i]-=off(b,i,j)*Y(j);
              }
            for(int j=0;j<=i;++j) rx[i]+=lower(b,i,j)*u[j];
          }
        fill(dx.blocks[t],[&](int i,int){return rx[i];});
        fill(dy.blocks[t],[&](int i,int){return ry[i];});
        fill(expected_x.blocks[t],[&](int i,int){return X(i);});
        fill(expected_y.blocks[t],[&](int i,int){return Y(i);});
      }
  }

  void rejected(const D &q)
  {
    Block_Vector x(dx),y(dy);
    const auto before=stats;
    bool called=false;
    const bool handled=dispatch(L,P,q,dx,dy,[&](auto &&...){called=true;});
    require(!handled && !called,"unexpected solve on rejected input");
    require(same(dx,x) && same(dy,y),"fallback changed RHS");
    require(stats.solves==before.solves && stats.preparations==before.preparations,
            "fallback counted as solve/preparation");
  }
};

void run(const El::Grid &grid,int color,int groups,int n)
{
  D q(n,n),foreign(n,n);
  for(int epoch=0;epoch<2;++epoch)
    {
      Case p(grid,color,groups,n,epoch);
      p.rhs(0);
      const auto before=stats;
      {
        Frame frame(q,true);
        require(current==&frame && !frame.prepared && !frame.factored,
                "frame reuse at same Q address");
        p.rejected(q);
        p.capture(q);
        frame.factored=true;
        require(!Frame::destination(foreign),"foreign Q capture");
        p.rejected(foreign);
        for(int pass=0;pass<2;++pass)
          {
            p.rhs(pass);
            verify=pass==1;
            Block_Vector x(p.dx),y(p.dy);
            int calls=0;
            auto oracle=[&](const auto &,const auto &,const D &which,
                            Block_Vector &a,Block_Vector &b)
              {
                ++calls;
                require(&which==&q && same(a,x) && same(b,y),"verification RHS");
                a=p.expected_x;
                b=p.expected_y;
              };
            require(dispatch(p.L,p.P,q,p.dx,p.dy,oracle),"dispatch");
            require(same(p.dx,p.expected_x) && same(p.dy,p.expected_y),
                    "independent integer solution");
            require(frame.prepared && calls==pass &&
                    stats.preparations==before.preparations+1 &&
                    stats.solves==before.solves+1+pass && stats.checked==before.checked+pass,
                    "preparation or verification count");
          }
        frame.close();
        require(!current && !Frame::destination(q),"close");
        p.rejected(q);
      }
      require(current==nullptr,"destructor restored previous frame");
    }
}

void fallback(const El::Grid &grid,int color,int groups)
{
  Case p(grid,color,groups,37,0);
  p.rhs(1);
  D q(37,37),empty(0,0);
  { Frame f(q,false); require(!current,"multinode bypass"); p.rejected(q); }
  { Frame f(empty,true); f.factored=true; p.rejected(empty); }
  // Only one group is invalid. The valid grid must also decline collectively.
  if(color==0) p.L.blocks[0].Resize(0,0);
  { Frame f(q,true); f.factored=true; p.rejected(q); }
}
}

int main(int argc,char **argv)
{
  El::Environment env(argc,argv);
  El::gmp::SetPrecision(512);
  const auto world=El::mpi::COMM_WORLD;
  const int rank=El::mpi::Rank(),size=El::mpi::Size(world);
  sdpx_pc::enabled=true;
  for(int groups=1;groups<=std::min(2,size);++groups)
    {
      const int color=rank%groups;
      El::mpi::Comm comm;
      El::mpi::Split(world,color,rank,comm);
      {
        El::Grid grid(comm);
        sdpx_pc::vectorize=false;
        run(grid,color,groups,3); // fewer columns than ranks in the 4-rank grid
        run(grid,color,groups,37);
        if(sdpx_dot::ifma::available())
          {
            sdpx_pc::vectorize=true;
            run(grid,color,groups,37);
          }
        fallback(grid,color,groups);
      }
      El::mpi::Free(comm);
    }
  sdpx_pc::report();
  errors=El::mpi::AllReduce(errors,El::mpi::SUM,world);
  if(!rank) std::cout<<"pc_solve checks "<<(errors?"failed":"passed")
                    <<" ranks="<<size<<" errors="<<errors<<"\n";
  return errors?1:0;
}
