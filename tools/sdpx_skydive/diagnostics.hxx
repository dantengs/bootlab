#pragma once
#include "exact_dot.hxx"
#include "fast_step.hxx"
#include "step_congruence.hxx"
#include "pairings.hxx"
#include "schur_q.hxx"
#include "schur_chol.hxx"
#include "pc_solve.hxx"

// Invoke these collectively, even on ranks with no local PSD blocks.
namespace bootlab_sdpx
{
  inline bool use_q=false, use_trsm=false, use_chol=false, verify_q=false;
  inline bool uniform(const char *name)
  {
    const char *s=std::getenv(name);
    int v=!s || !std::strcmp(s,"0") ? 0 : !std::strcmp(s,"1") ? 1 : -1;
    int check[]={v,-v};
    MPI_Allreduce(MPI_IN_PLACE,check,2,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if(check[0]<0 || check[0]!=-check[1])
      throw std::invalid_argument(std::string(name)+" must be 0 or 1 on every rank");
    return v==1;
  }

  inline void validate()
  {
    bootlab_sdpx_step::refine=uniform("BOOTLAB_STEP_REFINE");
    sdpx_xsolve::enabled=uniform("BOOTLAB_X_IFMA");
    sdpx_pair::enabled=uniform("BOOTLAB_PAIR_IFMA");
    const bool check=uniform("BOOTLAB_XY_VERIFY");
    bootlab_sdpx_step::verify=check && bootlab_sdpx_step::refine;
    sdpx_pair::verify=check && sdpx_pair::enabled;
    sdpx_xsolve::verify=check && sdpx_xsolve::enabled;
    if(!bootlab_sdpx_step::enabled() && bootlab_sdpx_step::refine)
      throw std::invalid_argument("step refinement requires BOOTLAB_SDPX_STEP");
    if(check && !(bootlab_sdpx_step::verify || sdpx_pair::verify || sdpx_xsolve::verify))
      throw std::invalid_argument("no step, pairing or X kernel selected for verification");
    const char *v = std::getenv("BOOTLAB_SDPX_DOT");
    const int mode = sdpx_dot::enabled() ? 1 : (!v || std::strcmp(v, "0") == 0 ? 0 : -1);
    const auto comm = El::mpi::COMM_WORLD;
    const int lo = El::mpi::AllReduce(mode, El::mpi::MIN, comm);
    const int hi = El::mpi::AllReduce(mode, El::mpi::MAX, comm);
    if(lo < 0 || lo != hi)
      throw std::invalid_argument("BOOTLAB_SDPX_DOT must be 0 or 1 on every rank");
    const char *u = std::getenv("BOOTLAB_SDPX_IFMA");
    const int use = sdpx_dot::ifma::requested() ? 1 : (!u || std::strcmp(u,"0")==0 ? 0 : -1);
    const int lower = El::mpi::AllReduce(use, El::mpi::MIN, comm);
    const int upper = El::mpi::AllReduce(use, El::mpi::MAX, comm);
    if(lower<0 || lower!=upper || (use && !mode))
      throw std::invalid_argument("IFMA requires uniform flags and BOOTLAB_SDPX_DOT=1");
    if((sdpx_pair::enabled || sdpx_xsolve::enabled) && !use)
      throw std::invalid_argument("pairing and X kernels require BOOTLAB_SDPX_IFMA");
    sdpx_tune::validate(uniform,use);
    use_q=uniform("BOOTLAB_SCHUR_Q");
    use_trsm=uniform("BOOTLAB_SCHUR_TRSM");
    verify_q=uniform("BOOTLAB_SCHUR_VERIFY");
    use_chol=uniform("BOOTLAB_SCHUR_CHOL");
    sdpx_pc::enabled=uniform("BOOTLAB_PC_MPI");
    sdpx_pc::vectorize=uniform("BOOTLAB_PC_IFMA");
    sdpx_pc::verify=uniform("BOOTLAB_PC_VERIFY");
    if((sdpx_pc::enabled && !use_chol) ||
       (!sdpx_pc::enabled && (sdpx_pc::vectorize || sdpx_pc::verify)))
      throw std::invalid_argument("PC requires Schur Cholesky, PC IFMA and verification require PC MPI");
    if(((use_q || use_trsm || use_chol) && !use) || (verify_q && !use_q))
      throw std::invalid_argument("Schur requires IFMA, verification requires Schur Q");
  }

  // Counters and verification budgets belong to one solve, even when
  // process-local allocation workspaces survive across requests.
  inline void reset()
  {
    sdpx_dot::stats() = {};
    sdpx_schur::stats() = {};
    sdpx_q::entries = sdpx_q::verified = 0;
    sdpx_chol::counts = {};
    sdpx_pc::stats = {};
    sdpx_pc::pc_local_stats() = {};
    sdpx_pair::stats = {};
    sdpx_pair::solves = {};
    sdpx_xsolve::counts = {};
    sdpx_xsolve::checked = sdpx_xsolve::distributed = 0;
    sdpx_xsolve::max_error = 0;
    bootlab_sdpx_step::stats() = {};
    bootlab_sdpx_step::work = {};
    bootlab_sdpx_step::congruences = {};
    bootlab_sdpx_step::transform_error = 0;
    bootlab_sdpx_step::checked_transforms = 0;
    using namespace sdpx_tune;
    iteration = 0;
    std::fill_n(hits, counters, 0);
    std::fill_n(seconds, stages, 0);
    std::fill_n(block_seconds, limit, 0);
    std::fill_n(occupancy, limit, 0);
  }

  inline void report()
  {
    sdpx_tune::report();
    bootlab_sdpx_step::report();
    bootlab_sdpx_step::report_transforms();
    sdpx_pc::report();
    sdpx_pair::report();
    sdpx_xsolve::report();
    if(use_q || use_trsm || use_chol)
      {
        const auto &t=sdpx_schur::stats();
        unsigned long long local[]={t.solves,t.vectorized,t.scalar,t.vector_terms,t.terms,
                                    sdpx_q::entries,sdpx_q::verified,sdpx_chol::counts.solves,
                                    sdpx_chol::counts.vector_terms,sdpx_chol::counts.terms}, sums[10]={};
        MPI_Reduce(local,sums,10,MPI_UNSIGNED_LONG_LONG,MPI_SUM,0,MPI_COMM_WORLD);
        if(El::mpi::Rank()==0)
          std::cerr << "BOOTLAB_SCHUR solves=" << sums[0] << " vectorized=" << sums[1]
                    << " scalar=" << sums[2] << " vector_terms=" << sums[3]
                    << " terms=" << sums[4] << " q_entries=" << sums[5]
                    << " q_verified=" << sums[6] << " chol=" << sums[7]
                    << " chol_vector_terms=" << sums[8] << " chol_terms=" << sums[9] << '\n';
      }
    if(!sdpx_dot::enabled())
      return;
    const auto &s = sdpx_dot::stats();
    unsigned long long a[] = {s.hits, s.fallbacks, s.terms}, totals[3] = {};
    MPI_Reduce(a, totals, 3, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    if(El::mpi::Rank() == 0)
      std::cerr << "BOOTLAB_SDPX_DOT hits=" << totals[0]
                << " fallback=" << totals[1] << " terms=" << totals[2] << '\n';
    if(sdpx_dot::ifma::requested())
      {
        unsigned long long v[] = {s.batches, s.vectorized, s.vector_terms,
                                  sdpx_dot::ifma::available() ? 1ULL : 0ULL}, all[4]={};
        MPI_Reduce(v,all,4,MPI_UNSIGNED_LONG_LONG,MPI_SUM,0,MPI_COMM_WORLD);
        if(El::mpi::Rank()==0)
          std::cerr << "BOOTLAB_SDPX_IFMA batches=" << all[0] << " outputs=" << all[1]
                    << " terms=" << all[2] << " capable_ranks=" << all[3] << '\n';
      }
  }
}
