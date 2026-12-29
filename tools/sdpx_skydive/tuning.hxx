#pragma once
#include <El.hpp>
#include <array>
#include <chrono>
#include <cstring>
#include <iostream>

// New switches are independent and collective, defaulting to the previous
// implementation. No timing collectives are performed inside an iteration.
namespace sdpx_tune
{
inline bool reuse=false, keep=false, by=false, btx=false, sum=false, maxima=false;
inline bool mixed=false, tileout=false, roundout=false;
inline int guard=0, lift=0, ridge=0;
inline bool capture=false;
inline bool bases=false, projected=false, xfactors=false, xinverse=false;
inline bool srow=false, qrows=false, qshort=false;
inline bool lshare=false, pcopy=false, bcols=false;
inline bool xychol=false, qstream=false, duplicates=false;
inline bool supported()
{
  const auto bits=El::gmp::Precision();
  return bits==512 || (mixed && (bits==256 || bits==320 || bits==384 || bits==448));
}
inline bool rhs=false;
inline int skip=0;
inline bool assembly=false, sf=false, sd=false, pf=false, shared=false, overlap=false;
inline int sc=16;
inline bool br=false, bp=false;
inline bool qwide=false, qwindow=false;
inline bool qnorm=false, qfuse=false, qrec=false, qloop=false, qcols=false, qinv=false;
inline int qt=1, qc=16;
inline bool verify=false, profile=false;
using Count=unsigned long long;
enum Counter { xy, py, accum, long_mv, trans_mv, summed, merged, checked, fused, boundary, column, gathers, packs, svec, sterms, sdist, ssolve, pstored, async, assembled, skipped, rhs_dots, lreused, bloaded, xycholesky, streamed, saved, raw, nearest, basis_loads, weights, traces, xstored, xapplied, panels, guarded, compact, quotients, window_columns, counters };
inline Count hits[counters]{};
enum Stage { dual, matrix, vector, reduce, center, maximum, q_norm, q_pack, q_mult,
             q_restore, q_move, s_factor, p_solve, pc_prep, pc_reduce, pc_root, pc_bcast, stages };
inline double seconds[stages]{};

struct Timer
{
  using Clock=std::chrono::steady_clock;
  Stage slot;
  Clock::time_point origin{};
  explicit Timer(Stage s): slot(s) { if(profile) origin=Clock::now(); }
  void next(Stage s)
  {
    if(profile && slot!=stages)
      {
        auto t=Clock::now();
        seconds[slot]+=std::chrono::duration<double>(t-origin).count();
        origin=t;
      }
    slot=s;
  }
  ~Timer(){ if(slot!=stages) next(stages); }
  Timer(const Timer &)=delete;
};

inline int number(const char *name,int fallback,int low,int high)
{
  auto s=std::getenv(name);
  char *end=nullptr;
  long x=s ? std::strtol(s,&end,10) : fallback;
  int v=(s && (!*s || *end)) || x<low || x>high ? -1 : int(x);
  int limits[2]={v,-v};
  MPI_Allreduce(MPI_IN_PLACE,limits,2,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
  if(limits[0]<0 || limits[0]!=-limits[1])
    throw std::invalid_argument(std::string("invalid or inconsistent ")+name);
  return v;
}

inline void validate(bool (*flag)(const char *),bool ifma)
{
  mixed=flag("BOOTLAB_OPT_MIXED");
  tileout=flag("BOOTLAB_OPT_TILEOUT");
  roundout=flag("BOOTLAB_OPT_ROUNDOUT");
  guard=number("BOOTLAB_OPT_GUARD",0,0,192);
  lift=number("BOOTLAB_OPT_LIFT",0,0,64);
  ridge=number("BOOTLAB_OPT_RIDGE",0,0,64);
  if(lift && ridge) throw std::invalid_argument("choose only one warm-start shift");
  capture=flag("BOOTLAB_OPT_CAPTURE");
  if(guard && !mixed) throw std::invalid_argument("condition guard requires a mixed precision stage");
  skip=number("BOOTLAB_OPT_SKIP",0,0,10000);
  rhs=flag("BOOTLAB_OPT_RHS");
  assembly=flag("BOOTLAB_OPT_ASSEMBLY");
  sf=flag("BOOTLAB_OPT_SF");
  sd=flag("BOOTLAB_OPT_SD");
  pf=flag("BOOTLAB_OPT_PF");
  shared=flag("BOOTLAB_OPT_SHARED");
  overlap=flag("BOOTLAB_OPT_OVERLAP");
  bases=flag("BOOTLAB_OPT_BASES");
  xfactors=flag("BOOTLAB_OPT_XFACTORS");
  xinverse=flag("BOOTLAB_OPT_XINVERSE");
  projected=flag("BOOTLAB_OPT_PROJECTED");
  srow=flag("BOOTLAB_OPT_SROW");
  qrows=flag("BOOTLAB_OPT_QROWS");
  qshort=flag("BOOTLAB_OPT_QSHORT");
  lshare=flag("BOOTLAB_OPT_LSHARE");
  pcopy=flag("BOOTLAB_OPT_PCOPY");
  bcols=flag("BOOTLAB_OPT_BCOLS");
  xychol=flag("BOOTLAB_OPT_XYCHOL");
  qstream=flag("BOOTLAB_OPT_QSTREAM");
  duplicates=flag("BOOTLAB_OPT_DUPLICATES");
  sc=number("BOOTLAB_OPT_SC",16,4,48);
  if(srow && (!sf || sd)) throw std::invalid_argument("srow requires sf without sd");
  if((overlap && !shared) || (shared && !pf) || (sd && !sf))
    throw std::invalid_argument("overlap requires shared P, shared P requires PF, SD requires SF");
  br=flag("BOOTLAB_OPT_BR");
  bp=flag("BOOTLAB_OPT_BP");
  qwide=flag("BOOTLAB_OPT_QWIDE");
  qwindow=flag("BOOTLAB_OPT_QWINDOW");
  qnorm=flag("BOOTLAB_OPT_QNORM");
  qfuse=flag("BOOTLAB_OPT_QFUSE");
  qrec=flag("BOOTLAB_OPT_QREC");
  qloop=flag("BOOTLAB_OPT_QLOOP");
  qcols=flag("BOOTLAB_OPT_QCOLS");
  qinv=flag("BOOTLAB_OPT_QINV");
  qt=number("BOOTLAB_OPT_QT",1,1,16);
  qc=number("BOOTLAB_OPT_QC",16,4,48);
  if(qrows && (!qstream || !qfuse || capture || El::gmp::Precision()!=512))
    throw std::invalid_argument("row output requires 512-bit fused stream without capture");
  if(qstream && qcols) throw std::invalid_argument("column stream requires the native Q layout");
  if(qwindow && !qrec) throw std::invalid_argument("shared Q reciprocals require QREC");
  if(qrec && !qfuse) throw std::invalid_argument("Q reciprocal requires fused packing");
  reuse=flag("BOOTLAB_OPT_REUSE");
  keep=flag("BOOTLAB_OPT_KEEP");
  by=flag("BOOTLAB_OPT_BY");
  btx=flag("BOOTLAB_OPT_BTX");
  sum=flag("BOOTLAB_OPT_SUM");
  maxima=flag("BOOTLAB_OPT_MAX");
  verify=flag("BOOTLAB_OPT_VERIFY");
  profile=flag("BOOTLAB_OPT_PROFILE");
  if(skip && !reuse) throw std::invalid_argument("adaptive corrector requires cached XY");
  if(!ifma && (keep || by || btx))
    throw std::invalid_argument("vector residuals and accumulation require IFMA");
}

// Sum actual block-local wall times for scheduling. Keep raw work (sum
// over participating ranks) separate from the critical-path estimate.
constexpr size_t limit=256;
inline double block_seconds[limit]{},occupancy[limit]{};
inline int iteration=0;
struct Sample
{
  using Clock=std::chrono::steady_clock;
  size_t id;
  Clock::time_point start{};
  explicit Sample(size_t b):id(profile && iteration>1 ? b : limit)
  { if(id<limit) start=Clock::now(); }
  ~Sample()
  {
    if(id<limit) block_seconds[id]+=std::chrono::duration<double>(Clock::now()-start).count();
  }
};

inline void report()
{
  Count total[counters]{};
  MPI_Reduce(hits,total,counters,MPI_UNSIGNED_LONG_LONG,MPI_SUM,0,MPI_COMM_WORLD);
  if(!El::mpi::Rank())
    {
      const char *names[]={"xy","py","keep","by","btx","sum","max","checked","fused","boundary","column","gathers","packs","svec","sterms","sdist","ssolve","pstored","async","assembled","skipped","rhs_dots","lreused","bloaded","xycholesky","streamed","saved","raw","nearest","basis_loads","weights","traces","xstored","xapplied","panels","guarded","compact","quotients","window_columns"};
      static_assert(sizeof(names)/sizeof(names[0])==counters);
      std::cerr<<"BOOTLAB_OPT";
      for(int i=0;i<counters;++i) std::cerr<<" "<<names[i]<<"="<<total[i];
      std::cerr<<"\n";
    }
  if(!profile) return;
  double all[limit]{},worst[limit]{},sizes[limit]{};
  MPI_Reduce(block_seconds,all,limit,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD);
  MPI_Reduce(block_seconds,worst,limit,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
  MPI_Reduce(occupancy,sizes,limit,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD);
  if(!El::mpi::Rank())
    for(size_t i=0;i<limit;++i)
      if(sizes[i])
        std::cerr<<"BOOTLAB_BLOCK "<<i<<" ranks="<<sizes[i]<<" total="<<all[i]
                 <<" max="<<worst[i]<<"\n";
  double s[stages]{},lo[stages]{},hi[stages]{};
  MPI_Reduce(seconds,s,stages,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD);
  MPI_Reduce(seconds,lo,stages,MPI_DOUBLE,MPI_MIN,0,MPI_COMM_WORLD);
  MPI_Reduce(seconds,hi,stages,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
  if(!El::mpi::Rank())
    {
      const char *names[]={"dual","matrix","vector","reduce","center","maximum",
                           "q_norm","q_pack","q_mult","q_restore","q_move","s_factor",
                           "p_solve","pc_prep","pc_reduce","pc_root","pc_bcast"};
      static_assert(sizeof(names)/sizeof(names[0])==stages);
      for(int i=0;i<stages;++i)
        std::cerr<<"BOOTLAB_PROFILE "<<names[i]<<" min="<<lo[i]<<" mean="<<s[i]/El::mpi::Size()
                 <<" max="<<hi[i]<<" root="<<seconds[i]<<"\n";
    }
}
}
