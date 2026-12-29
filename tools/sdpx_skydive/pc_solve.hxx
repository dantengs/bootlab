#pragma once

#include "pc_local.hxx"
#include "stage_timer.hxx"
#include "sdp_solve/Block_Diagonal_Matrix.hxx"
#include "sdp_solve/Block_Matrix.hxx"
#include "sdp_solve/Block_Vector.hxx"
#include <memory>
#include <fstream>
#include <filesystem>

// Predictor and corrector share one immutable Schur factorization. Each
// right-hand side is new, including the per-block portions of r_y.
namespace sdpx_pc
{
using sdpx_dot::D;
using Replica = El::DistMatrix<F,El::STAR,El::STAR>;
using bootlab_stage::Detail;
using bootlab_stage::DetailScope;
inline bool enabled=false, vectorize=false, verify=false;

struct Stats
{
  unsigned long long solves=0, preparations=0, checked=0;
  double max_dx=0, max_dy=0;
};
inline Stats stats;

// Start the exchange from the already column-distributed P. Use fixed
// padded records so no send counts or displacements outlive the request.
// The exchange can progress during Q assembly and its factorization.
struct Pending
{
  MPI_Request req=MPI_REQUEST_NULL;
  std::vector<El::byte> send,receive;
  int chunk;
  Pending(const El::DistMatrix<F,El::STAR,El::VR> &cols)
  {
    const auto comm=cols.DistComm();
    const int n=cols.Width(),ranks=comm.Size();
    const int record=sizeof(int)+cols.Height()*F(0).SerializedSize();
    chunk=record*((n+ranks-1)/ranks);
    send.resize(chunk);
    receive.resize(chunk*ranks);
    for(int j=0;j<chunk/record;++j)
      {
        auto p=send.data()+record*j;
        const int col=j<cols.LocalWidth() ? int(cols.GlobalCol(j)) : -1;
        std::memcpy(p,&col,sizeof(int));
        if(col<0) continue;
        p+=sizeof(int);
        for(I i=0;i<cols.Height();++i) p=cols.LockedMatrix()(i,j).Serialize(p);
      }
    MPI_Iallgather(send.data(),chunk,MPI_BYTE,receive.data(),chunk,MPI_BYTE,comm.comm,&req);
    ++sdpx_tune::hits[sdpx_tune::async];
  }
  void wait(){if(req!=MPI_REQUEST_NULL) MPI_Wait(&req,MPI_STATUS_IGNORE);}
  ~Pending(){wait();}
  Pending(const Pending &)=delete;
  void finish(Replica &p)
  {
    wait();
    const int record=sizeof(int)+p.Height()*F(0).SerializedSize();
    for(size_t offset=0;offset<receive.size();offset+=record)
      {
        int col;
        auto buf=receive.data()+offset;
        std::memcpy(&col,buf,sizeof(int));
        if(col<0) continue;
        buf+=sizeof(int);
        for(I i=0;i<p.Height();++i) buf=p.Matrix()(i,col).Deserialize(buf);
      }
  }
};

struct Factors
{
  std::unique_ptr<Pending> pending;
  std::unique_ptr<Replica> l,p;
  const M *lower=nullptr, *off=nullptr;
  M u;
};

struct Frame;
inline thread_local Frame *current=nullptr;

// Lifetime is bounded by one dynamical_step, ending before read_sdp_grid.
// The pointer only routes existing solver callbacks to their stack owner.
struct Frame
{
  const D &q;
  M r;
  std::vector<Factors> blocks;
  bool factored=false, prepared=false, kept=false;
  size_t stored=0;
  bool captured=false;
  static void record(const M &values,bool upper)
  {
    const char *name=std::getenv("BOOTLAB_Q_DATA");
    if(!name || !*name) throw std::runtime_error("capture requires a fresh BOOTLAB_Q_DATA file");
    static bool fresh=true;
    if(fresh && std::filesystem::exists(name)) throw std::runtime_error("capture file exists");
    std::ofstream stream(name,std::ios::binary|std::ios::app);
    if(fresh)
      {
        int header[]={int(El::gmp::Precision()),int(values.Width()),int(F(0).SerializedSize())};
        stream.write(reinterpret_cast<const char*>(header),sizeof(header));
        fresh=false;
      }
    std::vector<El::byte> column(values.Height()*F(0).SerializedSize());
    for(I j=0;j<values.Width();++j)
      {
        auto p=column.data();
        for(I i=0;i<(upper ? j+1 : values.Height());++i) p=values(i,j).Serialize(p);
        stream.write(reinterpret_cast<const char*>(column.data()),p-column.data());
      }
    stream.close();
    if(!stream) throw std::runtime_error("capture failed");
  }
  void snapshot()
  {
    if(sdpx_tune::qcols || El::gmp::Precision()!=512 || sdpx_tune::skip)
      throw std::invalid_argument("capture requires default Q layout and two 512-bit directions");
    Replica sys(q);
    if(!El::mpi::Rank()) record(sys.LockedMatrix(),true);
  }
  Factors *reserve(size_t block,const D &p)
  {
    const size_t size=size_t(p.Height())*(p.Height()+p.Width());
    if(!sdpx_tune::shared || prepared || p.Grid().Size()==1 || stored+size>131072)
      return nullptr;
    stored+=size;
    if(blocks.size()<=block) blocks.resize(block+1);
    return &blocks[block];
  }
  Frame *previous=current;

  explicit Frame(const D &Q,bool single_node): q(Q)
  {
    current=enabled && single_node ? this : nullptr;
  }
  Frame(const Frame &)=delete;
  Frame &operator=(const Frame &)=delete;
  ~Frame() { current=previous; }
  void close() { if(current==this) current=nullptr; }

  // Capture already replicated tiles of the upper factor during Cholesky.
  // Root alone needs them. A failed factorization never publishes a tile set.
  static M *destination(const D &Q)
  {
    if(!current || &current->q!=&Q || El::mpi::Rank()!=0) return nullptr;
    return &current->r;
  }

  bool prepare(const Block_Diagonal_Matrix &L,const Block_Matrix &P,
               const Block_Vector &dx,const Block_Vector &dy)
  {
    if(prepared) return true;
    const auto n=q.Height();
    const auto size=L.blocks.size();
    int ok=n>0 && n<=192 && size==P.blocks.size() && size==dx.blocks.size()
           && size==dy.blocks.size() && sdpx_tune::supported()
           && (!vectorize || sdpx_dot::ifma::available());
    size_t copied=0;
    for(size_t b=0;ok && b<size;++b)
      {
        const auto &l=L.blocks[b], &p=P.blocks[b];
        const I k=l.Height();
        ok=k>0 && k<=192 && l.Width()==k && p.Height()==k && p.Width()==n
           && dx.blocks[b].Height()==k && dy.blocks[b].Height()==n
           && dx.blocks[b].Width()==1 && dy.blocks[b].Width()==1;
        if(l.Grid().Size()>1) copied+=size_t(k)*(k+n);
      }
    // Bound additional replicated storage per rank. Keep the fallback
    // collective across all grids, including those without local blocks.
    ok=ok && copied<=131072;
    if(!El::mpi::AllReduce(ok,El::mpi::MIN,El::mpi::COMM_WORLD)) return false;
    blocks.resize(size);
    for(size_t b=0;b<size;++b)
      {
        auto &f=blocks[b];
        const auto &l=L.blocks[b], &p=P.blocks[b];
        if(l.Grid().Size()==1)
          {
            f.lower=&l.LockedMatrix();
            f.off=&p.LockedMatrix();
          }
        else
          {
            if(!f.l) f.l=std::make_unique<Replica>(l);
            if(!kept || !f.p) f.p=std::make_unique<Replica>(p);
            else
              {
                if(f.pending) f.pending->finish(*f.p);
                ++sdpx_tune::hits[sdpx_tune::pstored];
                if(sdpx_tune::verify)
                  {
                    Replica ref(p);
                    for(I j=0;j<p.Width();++j)
                      for(I i=0;i<p.Height();++i)
                        if(f.p->LockedMatrix()(i,j)!=ref.LockedMatrix()(i,j))
                          throw std::runtime_error("stored P mismatch");
                  }
              }
            f.pending.reset();
            f.lower=&f.l->LockedMatrix();
            f.off=&f.p->LockedMatrix();
          }
      }
    ++stats.preparations;
    return prepared=true;
  }

  static void scatter(const M &v,D &distributed)
  {
    if(distributed.LocalWidth())
      for(I i=0;i<distributed.LocalHeight();++i)
        distributed.Matrix()(i,0)=v(distributed.GlobalRow(i),0);
  }

  bool solve(const Block_Diagonal_Matrix &L,const Block_Matrix &P,
             Block_Vector &dx,Block_Vector &dy)
  {
    DetailScope timer(Detail::preparation);
    sdpx_tune::Timer stamp(sdpx_tune::pc_prep);
    if(!prepare(L,P,dx,dy)) return false;
    const I n=q.Height();
    const auto world=El::mpi::COMM_WORLD;
    M sum;
    El::Zeros(sum,n,1);
    stamp.next(sdpx_tune::stages);
    timer.set(Detail::forward);
    for(size_t b=0;b<blocks.size();++b)
      {
        auto &f=blocks[b];
        if(f.l) f.u=Replica(dx.blocks[b]).LockedMatrix();
        else f.u=dx.blocks[b].LockedMatrix();
        trsv(*f.lower,f.u,false,false,vectorize);
      }
    timer.set(Detail::transpose_mv);
    for(size_t b=0;b<blocks.size();++b)
      {
        const auto &f=blocks[b];
        const auto &rhs=dy.blocks[b];
        // Count each distributed r_y entry once. Divide the columns of P
        // across the block grid so that each full dot also enters once.
        if(rhs.LocalWidth())
          for(I i=0;i<rhs.LocalHeight();++i)
            sum(rhs.GlobalRow(i),0)+=rhs.LockedMatrix()(i,0);
        const I rank=rhs.DistComm().Rank(), size=rhs.DistComm().Size();
        const I begin=n*rank/size, len=n*(rank+1)/size-begin;
        if(!len) continue;
        auto part=El::LockedView(*f.off,0,begin,f.off->Height(),len);
        auto out=El::View(sum,begin,0,len,1);
        gemv(part,f.u,out,true,true,vectorize);
      }

    sdpx_tune::Timer communications(sdpx_tune::pc_reduce);
    timer.set(Detail::reduce);
    El::mpi::Reduce(sum.Buffer(),n,El::mpi::SUM,0,world);
    communications.next(sdpx_tune::pc_root);
    timer.set(Detail::q_solve);
    if(El::mpi::Rank()==0)
      {
        if(sdpx_tune::capture)
          {
            if(!captured) {record(r,true); captured=true;}
            record(sum,false);
          }
        trsv(r,sum,true,true,vectorize);
        trsv(r,sum,true,false,vectorize);
        if(sdpx_tune::capture) record(sum,false);
      }
    communications.next(sdpx_tune::pc_bcast);
    timer.set(Detail::broadcast);
    El::mpi::Broadcast(sum.Buffer(),n,0,world);
    communications.next(sdpx_tune::stages);
    for(auto &v:dy.blocks) scatter(sum,v);

    timer.set(Detail::normal_mv);
    for(auto &f:blocks) gemv(*f.off,sum,f.u,false,false,vectorize);
    timer.set(Detail::backward);
    for(size_t b=0;b<blocks.size();++b)
      {
        auto &f=blocks[b];
        trsv(*f.lower,f.u,false,true,vectorize);
        scatter(f.u,dx.blocks[b]);
      }
    ++stats.solves;
    return true;
  }
};

// Diagnostic only: compare both solvers on the same RHS, before the
// directions are consumed. Scale each component by max(1,|reference|).
inline double difference(const Block_Vector &candidate,const Block_Vector &ref)
{
  double worst=0;
  for(size_t b=0;b<ref.blocks.size();++b)
    {
      const auto &a=candidate.blocks[b].LockedMatrix(), &r=ref.blocks[b].LockedMatrix();
      if(!r.Width()) continue;
      for(I i=0;i<r.Height();++i)
        {
          mpf_class denom=abs(r(i,0).gmp_float);
          if(denom<1) denom=1;
          mpf_class err=abs(a(i,0).gmp_float-r(i,0).gmp_float)/denom;
          worst=std::max(worst,err.get_d());
        }
    }
  return worst;
}

template<class Native>
inline bool dispatch(const Block_Diagonal_Matrix &L,const Block_Matrix &P,
                     const D &q,Block_Vector &dx,Block_Vector &dy,Native native)
{
  if(!current || &current->q!=&q || !current->factored) return false;
  if(!verify) return current->solve(L,P,dx,dy);
  Block_Vector x(dx),y(dy);
  if(!current->solve(L,P,dx,dy)) return false;
  native(L,P,q,x,y);
  double errs[]={difference(dx,x),difference(dy,y)};
  MPI_Allreduce(MPI_IN_PLACE,errs,2,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  stats.max_dx=std::max(stats.max_dx,errs[0]);
  stats.max_dy=std::max(stats.max_dy,errs[1]);
  if(!(stats.max_dx<1e-55 && stats.max_dy<1e-55))
    throw std::runtime_error("predictor/corrector Schur direction outside verification tolerance");
  ++stats.checked;
  return true;
}

inline void report()
{
  if(!enabled) return;
  const auto &s=pc_local_stats();
  unsigned long long a[]={s.tri_terms,s.tri_vector_terms,s.mv_terms,s.mv_vector_terms}, b[4]={};
  MPI_Reduce(a,b,4,MPI_UNSIGNED_LONG_LONG,MPI_SUM,0,MPI_COMM_WORLD);
  unsigned long long v[]={stats.solves,stats.preparations,stats.checked},lo[3],hi[3];
  MPI_Allreduce(v,lo,3,MPI_UNSIGNED_LONG_LONG,MPI_MIN,MPI_COMM_WORLD);
  MPI_Allreduce(v,hi,3,MPI_UNSIGNED_LONG_LONG,MPI_MAX,MPI_COMM_WORLD);
  if(!std::equal(lo,lo+3,hi)) throw std::runtime_error("inconsistent Schur solve counts");
  if(El::mpi::Rank()==0)
    std::cerr<<"BOOTLAB_PC solves="<<stats.solves<<" preparations="<<stats.preparations
             <<" checked="<<stats.checked<<" tri_terms="<<b[0]<<" tri_vector_terms="<<b[1]
             <<" mv_terms="<<b[2]<<" mv_vector_terms="<<b[3]
             <<" max_dx="<<stats.max_dx<<" max_dy="<<stats.max_dy<<'\n';
}
} // namespace sdpx_pc
