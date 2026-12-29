#pragma once
#include "xsolve.hxx"
#include <array>
#include <memory>
#include <stdexcept>

// Pairings for Q' = I_d (x) W as constructed by set_bases_blocks.cxx.
// The lower d-by-d block triangle is enough for both symmetric products.
// A column owner computes all d copies of its node. The solved columns
// and both final triangles each need only one replication on a block grid.
namespace sdpx_pair
{
using sdpx_dot::M;
using sdpx_dot::D;
using sdpx_dot::F;
using sdpx_dot::I;
using Blocks = std::vector<std::vector<D>>;
using Columns = El::DistMatrix<F,El::STAR,El::VR>;
using Replica = El::DistMatrix<F,El::STAR,El::STAR>;
using Count = unsigned long long;
inline bool enabled=false, verify=false;
inline sdpx_schur::Stats solves;
struct Stats
{
  Count blocks=0, distributed=0, checked=0, terms=0, vector_terms=0;
  double max_x=0, max_y=0;
};
inline Stats stats;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
namespace detail
{
namespace simd=sdpx_dot::ifma;
using sdpx_schur::detail::Window;
struct Product
{
  const M &a,&b;
  M &c;
  bool transpose,lower;
  I first,stride;
  const F &left(I i,I t) const { return transpose ? a(t,i) : a(i,t); }
  I begin(I j) const { return lower ? first+j*stride : 0; }

  void scalar(I start,I end,I j) const
  {
    thread_local sdpx_dot::Accumulator acc;
    const I k=b.Height();
    for(I i=std::max(start,begin(j));i<end;++i)
      {
        auto &v=c(i,j);
        if(!acc.dot(&left(i,0),transpose?1:a.LDim(),b.LockedBuffer(0,j),1,
                    k,false,0,false,v))
          {
            v=0;
            for(I t=0;t<k;++t) v+=left(i,t)*b(t,j);
          }
      }
  }

  template<int N>
  void packed(const Window *x,const Window *y) const
  {
    thread_local simd::Scratch buf;
    const I k=b.Height(),m=c.Height(),n=b.Width();
    const size_t pitch=(k+1)*N;
    if(buf.ax.size()<pitch) buf.ax.resize(pitch);
    if(buf.by.size()<pitch*n) buf.by.resize(pitch*n);
    for(I j=0;j<n;++j)
      if(y[j].span())
        {
          auto p=buf.by.data()+pitch*j;
          std::fill_n(p+k*N,N,simd::Word{});
          for(I t=0;t<k;++t) simd::pack<N>(b(t,j),y[j].lo,p+t*N,p+k*N);
        }
    for(I i=0;i<m;i+=8)
      {
        const I end=std::min<I>(m,i+8);
        const auto &range=x[i/8];
        auto p=buf.ax.data();
        if(range.span())
          {
            std::fill_n(p+k*N,N,simd::Lane{});
            for(I t=0;t<k;++t)
              for(I r=i;r<end;++r)
                simd::pack<N>(left(r,t),range.lo,p+t*N,p+k*N,r-i);
          }
        for(I j=0;j<n && begin(j)<end;++j)
          {
            const long scale=64*(range.lo+y[j].lo);
            if(!range.span() || !y[j].span() || scale<mpfr_get_emin()
               || 64*(range.hi+y[j].hi)+8>=mpfr_get_emax())
              scalar(i,end,j);
            else
              {
                // Upper lanes in the diagonal tile are discarded at unpack.
                simd::block<N>(p,buf.by.data()+j*pitch,k,c.Buffer(i,j),end-i,
                               scale,false,buf.rounded);
                stats.vector_terms+=k*(end-std::max(i,begin(j)));
              }
          }
      }
  }

  void run() const
  {
    const I k=b.Height(),m=c.Height(),n=b.Width();
    for(I j=0;j<n;++j) stats.terms+=k*(m-begin(j));
    if(!n) return;
    if(m<4 || k<4)
      {
        for(I j=0;j<n;++j) scalar(0,m,j);
        return;
      }
    std::array<Window,8> x;
    std::array<Window,64> y;
    int span=0;
    for(I i=0;i<m;i+=8)
      {
        auto &range=x[i/8];
        bool ok=true;
        for(I t=0;ok && t<k;++t)
          for(I r=i;r<std::min<I>(i+8,m);++r)
            if(!range.add(left(r,t))) {ok=false; break;}
        if(!ok) range=Window{};
        span=std::max(span,range.span());
      }
    for(I j=0;j<n;++j)
      {
        for(I t=0;t<k;++t)
          if(!y[j].add(b(t,j))) {y[j]=Window{}; break;}
        span=std::max(span,y[j].span());
      }
    if(sdpx_tune::mixed && span<=7) packed<9>(x.data(),y.data());
  else if(sdpx_tune::mixed && span<=8) packed<11>(x.data(),y.data());
  else if(span<=10) packed<13>(x.data(),y.data());
    else if(span==11) packed<14>(x.data(),y.data());
    else packed<15>(x.data(),y.data());
  }
};

// Avoid allocating or copying a replicated matrix on a one-rank grid.
struct Read
{
  std::unique_ptr<Replica> copy;
  const M &get(const D &a)
  {
    if(a.Grid().Size()==1) return a.LockedMatrix();
    copy=std::make_unique<Replica>(a);
    return copy->LockedMatrix();
  }
};

inline I offset(I i,I j,I q) { return (i*(i+1)+2*j)*q; }

inline void unpack(const M &tri,I d,I q,const El::Grid &grid,Blocks &x,Blocks &y)
{
  x.resize(d); y.resize(d);
  for(I i=0;i<d;++i)
    {
      x[i].clear(); x[i].reserve(d);
      y[i].clear(); y[i].reserve(d);
      for(I j=0;j<d;++j)
        {
          x[i].emplace_back(q,q,grid);
          y[i].emplace_back(q,q,grid);
          auto &a=x[i].back(),&b=y[i].back();
          const I base=offset(std::max(i,j),std::min(i,j),q);
          for(I c=0;c<a.LocalWidth();++c)
            for(I r=0;r<a.LocalHeight();++r)
              {
                const I row=a.GlobalRow(r),col=a.GlobalCol(c);
                const bool mirror=i<j || (i==j && row<col);
                const bool flip=i<j || (i==j && col<row);
                a.Matrix()(r,c)=tri(base+(mirror?col:row),mirror?row:col);
                // The stock Y routine transposes each individual tile.
                b.Matrix()(r,c)=tri(base+q+(flip?row:col),flip?col:row);
              }
        }
    }
}
} // namespace detail
#endif

inline bool try_pair(const D &L,const D &Y,const D &basis,I d,I q,Blocks &x,Blocks &y)
{
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  const I n=basis.Height();
  if(d<1 || d>2 || q<1 || q>64 || n>64 || n%d || basis.Width()!=d*q ||
     L.Height()!=n || L.Width()!=n || Y.Height()!=n || Y.Width()!=n) return false;
  const auto &grid=basis.Grid();
  const I h=n/d;
  if(!h)
    {
      M zero;
      El::Zeros(zero,d*(d+1)*q,q);
      detail::unpack(zero,d,q,grid,x,y);
      return true;
    }
  detail::Read rb,rl,ry;
  const M &b=rb.get(basis),&l=rl.get(L),&a=ry.get(Y);
  for(I i=0;i<n;++i) if(l(i,i).gmp_float<=0) return false;
  if(d==2)
    for(I j=0;j<q;++j)
      for(I i=0;i<h;++i)
        if(b(i,j)!=b(h+i,q+j) || b(i,q+j).gmp_float!=0 || b(h+i,j).gmp_float!=0)
          return false;
  Columns u(n*d,q,grid), result(d*(d+1)*q,q,grid);
  const I width=u.LocalWidth(),first=width?u.GlobalCol(0):0;
  auto &local=u.Matrix();
  const auto w=El::LockedView(b,0,0,h,q);
  M nodes(h,width);
  for(I j=0;j<width;++j)
    for(I i=0;i<h;++i) nodes(i,j)=w(i,u.GlobalCol(j));
  // Column block j of L^{-1}B starts at j*h. The preceding rows
  // vanish identically because B is block diagonal and L is lower.
  El::Zero(local);
  for(I j=0;j<d && width;++j)
    {
      const I s=j*h;
      auto rhs=El::View(local,j*n+s,0,n-s,width);
      for(I c=0;c<width;++c)
        for(I r=0;r<h;++r) rhs(r,c)=nodes(r,c);
      const auto lower=El::LockedView(l,s,s,n-s,n-s);
      sdpx_xsolve::lower(lower,rhs,solves);
    }
  std::unique_ptr<Replica> gathered;
  if(grid.Size()>1) gathered=std::make_unique<Replica>(u);
  const M &all=gathered ? gathered->LockedMatrix() : local;
  M work(h,width);
  for(I i=0;i<d && width;++i)
    for(I j=0;j<=i;++j)
      {
        const I start=i*h,base=detail::offset(i,j,q);
        const auto ui=El::LockedView(all,i*n+start,0,n-start,q);
        const auto uj=El::LockedView(local,j*n+start,0,n-start,width);
        const auto yij=El::LockedView(a,i*h,j*h,h,h);
        auto ax=El::View(result.Matrix(),base,0,q,width);
        auto ay=El::View(result.Matrix(),base+q,0,q,width);
        detail::Product{ui,uj,ax,true,i==j,first,grid.Size()}.run();
        detail::Product{yij,nodes,work,false,false,first,grid.Size()}.run();
        detail::Product{w,work,ay,true,i==j,first,grid.Size()}.run();
      }
  if(grid.Size()>1)
    {
      Replica replicated(result);
      detail::unpack(replicated.LockedMatrix(),d,q,grid,x,y);
    }
  else detail::unpack(result.LockedMatrix(),d,q,grid,x,y);
  if(grid.Rank()==0)
    {
      ++stats.blocks;
      if(grid.Size()>1) ++stats.distributed;
    }
  return true;
#else
  (void)L;(void)Y;(void)basis;(void)d;(void)q;(void)x;(void)y;
  return false;
#endif
}

// Recompute both original dense formulas on the same input. This checks
// the final distributed, transposed tiles, including their index layout.
inline void check_native(const D &L,const D &Y,const D &basis,I d,I q,
                         const Blocks &x,const Blocks &y)
{
  const auto &grid=basis.Grid();
  D u(basis),tmp(basis),xx(d*q,d*q,grid),yy(d*q,d*q,grid);
  El::Zero(xx); El::Zero(yy);
  if(basis.Height())
    {
      El::Trsm(El::LEFT,El::LOWER,El::NORMAL,El::NON_UNIT,F(1),L,u);
      El::Syrk(El::LOWER,El::TRANSPOSE,F(1),u,F(0),xx);
      El::Gemm(El::NORMAL,El::NORMAL,F(1),Y,basis,F(0),tmp);
      El::Gemm(El::TRANSPOSE,El::NORMAL,F(1),basis,tmp,F(0),yy);
      El::MakeSymmetric(El::LOWER,xx);
      El::MakeSymmetric(El::LOWER,yy);
    }
  Replica rx(xx),ry(yy);
  auto measure=[](const F &value,const F &ref,double &worst)
  {
    mpf_class norm=abs(ref.gmp_float);
    if(norm<1) norm=1;
    mpf_class err=abs(value.gmp_float-ref.gmp_float)/norm;
    worst=std::max(worst,err.get_d());
  };
  for(I i=0;i<d;++i)
    for(I j=0;j<d;++j)
      {
        const auto &ax=x[i][j],&ay=y[i][j];
        for(I c=0;c<ax.LocalWidth();++c)
          for(I r=0;r<ax.LocalHeight();++r)
            {
              const I u=ax.GlobalRow(r),v=ax.GlobalCol(c);
              measure(ax.LockedMatrix()(r,c),rx.LockedMatrix()(i*q+u,j*q+v),stats.max_x);
              measure(ay.LockedMatrix()(r,c),ry.LockedMatrix()(i*q+v,j*q+u),stats.max_y);
              ++stats.checked;
            }
      }
  const double worst=El::mpi::AllReduce(std::max(stats.max_x,stats.max_y),
                                        El::mpi::MAX,basis.DistComm());
  if(!(worst<1e-55))
    throw std::runtime_error("bilinear pairing differs from native calculation");
}

template<class Info,class Diagonal,class Output>
inline bool run(const Info &info,const Diagonal &L,const Diagonal &Y,
                const std::vector<D> &bases,Output &ax,Output &ay)
{
  if(!enabled || bases.empty() || bases.size()%2) return false;
  const int ready=sdpx_tune::supported() && sdpx_dot::ifma::available();
  if(!El::mpi::AllReduce(ready,El::mpi::MIN,bases.front().DistComm()))
    return false;
  // Match the stock dimensions. Both stock routines clear and refill
  // every output tile, so a rejected late block can safely fall back.
  for(I p=0;p<2;++p)
    {
      ax[p].resize(bases.size());
      ay[p].resize(bases.size()/2);
    }
  for(size_t t=0;t<bases.size();++t)
    {
      const size_t id=info.block_indices.at(t/2);
      const I d=info.dimensions.at(id),q=info.num_points.at(id);
      auto &a=ax[t%2][t/2],&b=ay[t%2][t/2];
      const auto &l=L.blocks.at(t),&y=Y.blocks.at(t);
      if(!try_pair(l,y,bases[t],d,q,a,b)) return false;
      if(verify) check_native(l,y,bases[t],d,q,a,b);
    }
  return true;
}

inline void report()
{
  if(!enabled) return;
  Count local[]={stats.blocks,stats.distributed,solves.vector_terms,solves.terms,
                 stats.vector_terms,stats.terms,stats.checked}, total[7]={};
  double err[]={stats.max_x,stats.max_y}, worst[2]={};
  MPI_Reduce(local,total,7,MPI_UNSIGNED_LONG_LONG,MPI_SUM,0,MPI_COMM_WORLD);
  MPI_Reduce(err,worst,2,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
  if(!El::mpi::Rank())
    std::cerr<<"BOOTLAB_PAIR blocks="<<total[0]<<" distributed="<<total[1]
             <<" solve_vector_terms="<<total[2]<<" solve_terms="<<total[3]
             <<" vector_terms="<<total[4]<<" terms="<<total[5]
             <<" checked="<<total[6]<<" max_x="<<worst[0]<<" max_y="<<worst[1]<<'\n';
}
} // namespace sdpx_pair
