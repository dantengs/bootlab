#pragma once

// Adapted from SDPX.rs, Copyright 2026 SDPX contributors, Apache-2.0,
// 7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563, psdtrianglecone.rs,
// eigval_min_f64 and min_eigenvalue_f64. The guarded exclusion test
// follows BootLab's Screen_Probe.hxx. Here a binary64 result can only
// schedule work. The value returned to Skydive uses GMP refinement
// with numerical checks or the original Elemental BigFloat eigensolver.
#include "step_refine.hxx"
#include "sdp_solve/Block_Diagonal_Matrix.hxx"
#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace bootlab_sdpx_step
{
  using Real = El::BigFloat;
  using Matrix = El::DistMatrix<Real>;

  inline bool enabled()
  {
    static const bool on = [] {
      const char *s = std::getenv("BOOTLAB_SDPX_STEP");
      const int mode = !s || std::string(s) == "0" ? 0
                       : std::string(s) == "1" ? 1 : -1;
      const auto comm = El::mpi::COMM_WORLD;
      const int lo = El::mpi::AllReduce(mode, El::mpi::MIN, comm);
      const int hi = El::mpi::AllReduce(mode, El::mpi::MAX, comm);
      if(lo < 0 || lo != hi)
        throw std::invalid_argument("BOOTLAB_SDPX_STEP must be 0 or 1 on every rank");
      return lo == 1;
    }();
    return on;
  }

  struct Stats
  {
    int calls = 0, blocks = 0, estimated = 0, first = 0, skipped = 0, fallback = 0;
    double seconds = 0;
  };

  inline Stats &stats()
  {
    static Stats s;
    return s;
  }

  // All ranks call this once before MPI finalization. Count each distributed
  // block only on its grid root. Time includes reductions and rank imbalance.
  inline void report()
  {
    if(!enabled())
      return;
    if(refine)
      {
        int counts[]={work.accepted,work.native,work.cleared,work.checked,work.sweeps};
        El::mpi::Reduce(counts,5,El::mpi::SUM,0,El::mpi::COMM_WORLD);
        if(El::mpi::Rank()==0)
          std::cerr << "BOOTLAB_STEP_REFINE accepted=" << counts[0]
                    << " native=" << counts[1] << " cleared=" << counts[2]
                    << " checked=" << counts[3] << " sweeps=" << counts[4]
                    << " max_error=" << work.max_error << '\n';
      }
    const auto &s = stats();
    int a[] = {s.blocks, s.estimated, s.first, s.skipped, s.fallback};
    El::mpi::Reduce(a, 5, El::mpi::SUM, 0, El::mpi::COMM_WORLD);
    const double secs = El::mpi::Reduce(s.seconds, El::mpi::MAX, 0, El::mpi::COMM_WORLD);
    if(El::mpi::Rank() == 0)
      std::cerr << "BOOTLAB_SDPX_STEP calls=" << s.calls << " blocks=" << a[0]
                << " estimated=" << a[1] << " first=" << a[2] << " skipped=" << a[3]
                << " fallback=" << a[4] << " full=" << a[2]+a[4]
                << " seconds=" << secs << '\n';
  }

  // Householder reduction using the lower triangle, then Sturm bisection.
  // The original scaled data remain available for independent verification.
  inline double smallest(std::vector<double> a, int n)
  {
    if(n == 1)
      return a[0];
    std::vector<double> d(n), e(n);
    for(int i=n-1; i>0; --i)
      {
        double *x = a.data()+i*n;
        e[i] = x[i-1];
        if(i == 1)
          continue;
        double scale = 0;
        for(int j=0; j<i; ++j)
          scale += std::abs(x[j]);
        if(scale == 0)
          continue;
        double h = 0;
        for(int j=0; j<i; ++j)
          {
            x[j] /= scale;
            h += x[j]*x[j];
          }
        const double g = x[i-1] >= 0 ? -std::sqrt(h) : std::sqrt(h);
        e[i] = scale*g;
        h -= x[i-1]*g;
        x[i-1] -= g;
        double f = 0;
        for(int j=0; j<i; ++j)
          {
            double u = 0;
            for(int k=0; k<=j; ++k)
              u += a[j*n+k]*x[k];
            for(int k=j+1; k<i; ++k)
              u += a[k*n+j]*x[k];
            e[j] = u/h;
            f += e[j]*x[j];
          }
        for(int j=0; j<i; ++j)
          e[j] -= f*x[j]/(2*h);
        for(int j=0; j<i; ++j)
          for(int k=0; k<=j; ++k)
            a[j*n+k] -= x[j]*e[k] + e[j]*x[k];
      }
    const double eps = std::numeric_limits<double>::epsilon();
    const double tiny = std::numeric_limits<double>::min()/eps;
    double lo = std::numeric_limits<double>::infinity(), hi = -lo;
    e[0] = 0;
    for(int i=0; i<n; ++i)
      {
        d[i] = a[i*n+i];
        const double r = std::abs(e[i]) + (i+1<n ? std::abs(e[i+1]) : 0.);
        if(!std::isfinite(d[i]) || !std::isfinite(r))
          return std::numeric_limits<double>::quiet_NaN();
        lo = std::min(lo,d[i]-r);
        hi = std::max(hi,d[i]+r);
      }
    const double pad = eps*std::max(hi-lo,eps*std::max(std::abs(lo),std::abs(hi)));
    lo -= pad;
    hi += pad;
    for(int iter=0; iter<128; ++iter)
      {
        const double mid = (lo+hi)*.5;
        if(mid <= lo || mid >= hi)
          break;
        // The first nonpositive pivot already implies a nonempty lower tail.
        double q = d[0]-mid;
        for(int i=1; i<n && q>0; ++i)
          q = d[i]-mid - e[i]*e[i]/std::max(q,tiny);
        if(q <= 0)
          hi = mid;
        else
          lo = mid;
      }
    return (lo+hi)*.5;
  }

  struct Probe
  {
    int n = 0;
    Real scale = 0, lower = 0, upper = 0, guess = 0;
    std::vector<double> a;
    bool valid = false, done = false;

    explicit Probe(const Matrix &block)
    {
      // MC,MR has exactly one owner per entry. Respect the same LOWER
      // triangle as the production solver, even if the upper one is stale.
      if(block.Height() < 1 || block.Height() > 128 || block.Width()!=block.Height())
        return;
      n = int(block.Height());
      const auto &m = block.LockedMatrix();
      for(El::Int j=0; j<m.Width(); ++j)
        for(El::Int i=0; i<m.Height(); ++i)
          if(block.GlobalRow(i) >= block.GlobalCol(j))
            scale = std::max(scale,El::Abs(m(i,j)));
      if(block.Grid().Size()>1)
        scale = El::mpi::AllReduce(scale,El::mpi::MAX,block.DistComm());
      if(scale == Real(0))
        {
          valid = true;
          return;
        }
      const Real inv = 1/scale;
      a.assign(n*n,0.);
      for(El::Int j=0; j<m.Width(); ++j)
        for(El::Int i=0; i<m.Height(); ++i)
          {
            const auto r = block.GlobalRow(i), c = block.GlobalCol(j);
            if(r >= c)
              a[r*n+c] = static_cast<double>(m(i,j)*inv);
          }
      if(block.Grid().Size()>1)
        El::mpi::Reduce(a.data(),n*n,El::mpi::SUM,0,block.DistComm());
      if(block.DistComm().Rank()!=0 || std::fegetround()!=FE_TONEAREST
         || !std::numeric_limits<double>::is_iec559 || El::gmp::Precision()<128)
        return;
#ifdef __FAST_MATH__
      return;
#endif
      double sum = 0;
      for(int i=0; i<n; ++i)
        for(int j=0; j<=i; ++j)
          {
            const double v = a[i*n+j];
            if(!std::isfinite(v))
              return;
            sum += (i==j ? 1. : 2.)*v*v;
          }
      if(!(sum >= .5 && sum <= 2.*n*n))
        return;
      const double lambda = smallest(a,n);
      const double bound = 2.*(n+1)*(n+1)*std::numeric_limits<double>::epsilon()*std::sqrt(sum);
      if(!std::isfinite(lambda))
        return;
      const double margin = std::max(bound,1.e-10*std::abs(lambda));
      if(refine) guess=Real(lambda)*scale;
      lower = Real(lambda-margin)*scale;
      upper = Real(lambda+margin)*scale;
      valid = true;
    }

    bool excludes(const Real &winner) const
    {
      if(!valid || lower <= winner)
        return false;
      if(scale == Real(0))
        return winner < Real(0);
      // Even a poor spectral estimate must not discard a limiting block.
      // In normalized coordinates factor A-uI-margin*I and verify LL^T.
      // n<=128, |Lij|<=2 and unit-scaled entries leave ample headroom
      // for conversion and dot-product errors inside half of this margin.
      // If the diagonal reconstruction passes, the squared row norms
      // are <=3 (target <=2 and binary64 dot error <=gamma_{2n}).
      // Cauchy-Schwarz then bounds each dot error by 3*gamma_{2n}.
      // After a factor n for the spectral norm, 32*n^2 eps still
      // covers conversion, shift and dot errors on the small blocks.
      const double guard=refine && sdpx_tune::supported() && n<=48 ?
        64.*n*n*std::numeric_limits<double>::epsilon() : 1.e-7;
      const Real d = std::max(scale,El::Abs(winner));
      const double r = static_cast<double>(scale/d);
      const double shift = static_cast<double>(winner/d)+guard;
      std::vector<double> l(n*n);
      for(int i=0; i<n; ++i)
        for(int j=0; j<=i; ++j)
          {
            double v = r*a[i*n+j] - (i==j ? shift : 0.);
            for(int k=0; k<j; ++k)
              v -= l[i*n+k]*l[j*n+k];
            if(i==j && !(v>0))
              return false;
            const double z = i==j ? std::sqrt(v) : v/l[j*n+j];
            if(!(std::abs(z)<=2))
              return false;
            l[i*n+j] = z;
          }
      for(int i=0; i<n; ++i)
        for(int j=0; j<=i; ++j)
          {
            double gram = 0;
            for(int k=0; k<=j; ++k)
              gram += l[i*n+k]*l[j*n+k];
            const double target = r*a[i*n+j] - (i==j ? shift : 0.);
            if(!(n*std::abs(target-gram) < guard*.5))
              return false;
          }
      return true;
    }
  };

  template<class Full>
  Real candidate(Matrix &block,const Probe &p,const Real *limit,Full full)
  {
    const bool root=block.DistComm().Rank()==0;
    int ok=0;
    Real answer=0;
    if(block.Height()<=48 && block.Height()==block.Width() && sdpx_tune::supported())
      {
        El::DistMatrix<Real,El::STAR,El::STAR> copy(block.Grid());
        if(block.Grid().Size()>1) copy=block;
        if(root && p.valid)
          {
            bool cleared=false;
            ok=spectral::smallest_bounded(block.Grid().Size()==1 ? block.LockedMatrix()
                                                                 : copy.LockedMatrix(),
                                         p.scale,p.guess,limit,answer,cleared);
            if(ok)
              {
                if(cleared) ++work.cleared;
                else ++work.accepted;
              }
          }
        if(block.Grid().Size()>1)
          {
            El::mpi::Broadcast(ok,0,block.DistComm());
            if(ok) El::mpi::Broadcast(answer,0,block.DistComm());
          }
      }
    if(ok) return answer;
    if(root) ++work.native;
    return full(block);
  }

  template<class Full>
  Real minimum(Block_Diagonal_Matrix &A, Full full,const Real *cap=nullptr)
  {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    auto &s = stats();
    ++s.calls;
    const Real huge = El::limits::Max<Real>();
    const bool clipped=refine && cap && *cap<Real(0) && sdpx_tune::supported();
    const Real ceiling=clipped ? *cap : huge;
    Real reference=ceiling;
    if(verify)
      {
        for(auto &b:A.blocks)
          if(b.Height())
            {
              Matrix copy(b);
              reference=El::Min(reference,full(copy));
            }
        reference=El::mpi::AllReduce(reference,El::mpi::MIN,El::mpi::COMM_WORLD);
      }
    Real best = ceiling;
    std::vector<Probe> probes;
    probes.reserve(A.blocks.size());
    for(const auto &block : A.blocks)
      {
        probes.emplace_back(block);
        const auto &p = probes.back();
        if(block.Height() && block.DistComm().Rank()==0)
          {
            ++s.blocks;
            if(p.valid)
              {
                ++s.estimated;
                best = std::min(best,p.upper);
              }
          }
      }
    best = El::mpi::AllReduce(best,El::mpi::MIN,El::mpi::COMM_WORLD);

    // First evaluate potential minimizers. The second pass verifies
    // exclusions independently using the current working-precision bound.
    Real value = ceiling;
    for(int pass=0; pass<2; ++pass)
      {
        for(std::size_t i=0; i<A.blocks.size(); ++i)
          {
            auto &block = A.blocks[i];
            auto &p = probes[i];
            if(!block.Height() || p.done)
              continue;
            const bool root = block.DistComm().Rank()==0;
            int solve = 0;
            if(root)
              {
                solve = pass==0 ? (!p.valid || p.lower<=best) : !p.excludes(value);
                if(solve)
                  {
                    if(pass==0 && p.valid)
                      ++s.first;
                    else
                      ++s.fallback;
                  }
                else if(pass==1)
                  ++s.skipped;
              }
            if(block.Grid().Size()>1)
              El::mpi::Broadcast(solve,0,block.DistComm());
            if(solve)
              {
                p.done = true;
                const Real *limit=pass==1 || value<huge ? &value : nullptr;
                const Real result=clipped ? candidate(block,p,limit,full) : full(block);
                if(refine && !clipped && root) ++work.native;
                value=El::Min(value,result);
              }
          }
        value = El::mpi::AllReduce(value,El::mpi::MIN,El::mpi::COMM_WORLD);
      }
    if(verify)
      {
        const Real error=El::Abs(value-reference)/std::max(Real(1),El::Abs(reference));
        if(error>Real("1e-115"))
          throw std::runtime_error("refined minimum disagrees with full spectra");
        if(El::mpi::Rank()==0)
          {
            ++work.checked;
            work.max_error=std::max(work.max_error,static_cast<double>(error));
          }
      }
    s.seconds += std::chrono::duration<double>(Clock::now()-start).count();
    return value;
  }
}
