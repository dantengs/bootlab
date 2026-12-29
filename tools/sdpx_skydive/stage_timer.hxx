#pragma once

// Single-threaded per MPI rank. Only the innermost active stage accrues
// time. The application can call solve twice to calibrate its block layout,
// so the main solve alone calls start(), after that optional calibration.
#include <El.hpp>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace bootlab_stage
{
  enum Stage {
    total, objectives, xy_cholesky, pairings, residuals, s_assembly,
    s_cholesky, p_trsm, q_syrk, q_cholesky, predictor, corrector,
    recovery, step_length, update, grid, external, other, count
  };
  enum class Detail {
    preparation, forward, transpose_mv, reduce, q_solve, broadcast, normal_mv,
    backward, schur_rhs, x_solve, remainder, count
  };
  constexpr int details = static_cast<int>(Detail::count);
  constexpr int slots = count + 2*details;
  using Clock = std::chrono::steady_clock;
  using Times = std::array<Clock::duration, slots>;

  struct State
  {
    bool enabled = false, active = false;
    Stage current = other;
    Detail detail = Detail::remainder;
    int iterations = 0;
    Times elapsed{}, pending{};
    // Input construction is nested in solve(), sometimes within an update.
    // Keep these diagnostics separate from the disjoint per-update stages.
    Clock::duration input{}, nested_input{}, termination{};
    int panels = 0;
    Clock::time_point begin{}, last{};
    long long work_begin = 0, work_end = 0;
  };

  inline State &state()
  {
    static State s;
    return s;
  }

  struct InputScope
  {
    Clock::time_point begin;
    InputScope()
    {
      if(state().enabled) begin = Clock::now();
    }
    ~InputScope()
    {
      auto &s = state();
      if(!s.enabled) return;
      const auto delta = Clock::now() - begin;
      s.input += delta;
      if(s.active) s.nested_input += delta;
      ++s.panels;
    }
    InputScope(const InputScope &) = delete;
    InputScope &operator=(const InputScope &) = delete;
  };

  inline void start()
  {
    const char *v = std::getenv("BOOTLAB_STAGE_TIMING");
    const int flag = !v || !std::strcmp(v, "0") ? 0
                     : !std::strcmp(v, "1") ? 1 : -1;
    // Validate once before solving. No collectives in the timed regions.
    int flags[2] = {flag,-flag};
    MPI_Allreduce(MPI_IN_PLACE, flags, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(flags[0]<0 || flags[0]!=-flags[1])
      throw std::invalid_argument("BOOTLAB_STAGE_TIMING must be 0 or 1 on every rank");
    state() = State{};
    state().enabled = flag == 1;
  }

  // One clock sample at each boundary. Every interval belongs to exactly
  // one top-level stage and, within a direction, exactly one detail.
  inline void charge(State &s, Clock::time_point t)
  {
    const auto dt = t-s.last;
    s.pending[s.current] += dt;
    if(s.current==predictor || s.current==corrector)
      s.pending[count + (s.current==corrector ? details : 0) + int(s.detail)] += dt;
    s.last = t;
  }

  inline void enter(Stage next)
  {
    auto &s = state();
    if(!s.active) return;
    charge(s,Clock::now());
    s.current = next;
  }

  struct Scope
  {
    Stage previous;
    explicit Scope(Stage next) : previous(state().current) { enter(next); }
    ~Scope() { enter(previous); }
    Scope(const Scope &) = delete;
    Scope &operator=(const Scope &) = delete;
  };

  // Schur solves from other contexts (e.g. grid derivatives) do not enter
  // these counters. Nested calls restore the enclosing substage on return.
  struct DetailScope
  {
    Detail previous;
    explicit DetailScope(Detail next) : previous(state().detail) { set(next); }
    void set(Detail next)
    {
      auto &s = state();
      if(!s.active || (s.current!=predictor && s.current!=corrector)) return;
      charge(s,Clock::now());
      s.detail = next;
    }
    ~DetailScope() { set(previous); }
    DetailScope(const DetailScope &) = delete;
    DetailScope &operator=(const DetailScope &) = delete;
  };

  struct Iteration
  {
    bool completed = false;
    Iteration()
    {
      auto &s = state();
      if(!s.enabled) return;
      s.pending = Times{};
      s.current = other;
      s.detail = Detail::remainder;
      s.active = true;
      s.begin = s.last = Clock::now();
    }
    ~Iteration()
    {
      auto &s = state();
      if(!s.active) return;
      s.active = false;
      const auto t = Clock::now();
      if(!completed)
        {
          s.termination += t-s.begin;
          return;
        }
      charge(s,t);
      s.pending[total] = t-s.begin;
      for(int i=0; i<slots; ++i) s.elapsed[i] += s.pending[i];
      ++s.iterations;
    }
    Iteration(const Iteration &) = delete;
    Iteration &operator=(const Iteration &) = delete;
  };

  inline void report()
  {
    const auto &s = state();
    if(!s.enabled) return;
    const char *names[] = {
      "total","objectives","xy_cholesky","pairings","residuals","s_assembly",
      "s_cholesky","p_trsm","q_syrk","q_cholesky","predictor","corrector",
      "recovery","step_length","update","grid","external","other"
    };
    static_assert(sizeof(names)/sizeof(names[0])==count,"stage name mismatch");
    const char *subnames[] = {
      "preparation","forward","transpose_mv","reduce","q_solve","broadcast",
      "normal_mv","backward","schur_rhs","x_solve","remainder"
    };
    static_assert(sizeof(subnames)/sizeof(subnames[0])==details,"detail name mismatch");
    int it[2] = {s.iterations,-s.iterations};
    MPI_Allreduce(MPI_IN_PLACE,it,2,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if(it[0]!=-it[1]) throw std::runtime_error("stage iteration count differs by rank");
    double local[slots+3], sums[slots+3]={};
    for(int i=0; i<slots; ++i)
      local[i] = std::chrono::duration<double>(s.elapsed[i]).count();
    local[slots] = std::chrono::duration<double>(s.input).count();
    local[slots+1] = std::chrono::duration<double>(s.nested_input).count();
    local[slots+2] = s.panels;
    MPI_Reduce(local,sums,slots+3,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD);
    // Compare the last entrant and last finisher, only on a single
    // node sharing one monotonic clock. Do not insert a timed barrier.
    const long long bounds[]{s.work_begin, s.work_end};
    long long latest[2]{};
    MPI_Reduce(bounds,latest,2,MPI_LONG_LONG_INT,MPI_MAX,0,MPI_COMM_WORLD);
    if(El::mpi::Rank()!=0) return;
    const int ranks = El::mpi::Size();
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << "BOOTLAB_STAGE_TIMING {\"iterations\":"
        << s.iterations << ",\"ranks\":" << ranks
        << ",\"input_mean_s\":" << sums[slots]/ranks
        << ",\"nested_input_mean_s\":" << sums[slots+1]/ranks
        << ",\"panels_mean\":" << sums[slots+2]/ranks
        << ",\"last_workspace_s\":" << (latest[1]-latest[0])*1e-9
        << ",\"root_to_last_workspace_s\":" << (latest[0]-s.work_begin)*1e-9
        << ",\"root_updates_s\":" << local[total]
        << ",\"root_termination_s\":" << std::chrono::duration<double>(s.termination).count()
        << ",\"root_input_outside_s\":" << local[slots]-local[slots+1];
    for(int pass=0; pass<2; ++pass)
      {
        out << (pass ? ",\"mean_s\":{" : ",\"sum_s\":{");
        for(int i=0; i<count; ++i)
          out << (i ? ",\"" : "\"") << names[i] << "\":" << sums[i]/(pass ? ranks : 1);
        out << '}';
        out << (pass ? ",\"detail_mean_s\":{" : ",\"detail_sum_s\":{");
        for(int p=0; p<2; ++p)
          {
            out << (p ? ",\"corrector\":{" : "\"predictor\":{");
            for(int j=0; j<details; ++j)
              out << (j ? ",\"" : "\"") << subnames[j] << "\":"
                  << sums[count+p*details+j]/(pass ? ranks : 1);
            out << '}';
          }
        out << '}';
      }
    out << "}\n";
    std::cerr << out.str();
  }
}
