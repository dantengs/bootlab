// Build with the solver's Elemental SDK and -I<kernel>/src.
// Run with BOOTLAB_SDPX_STEP=1 under one and four MPI ranks.
#include "fast_step.hxx"
#include <iostream>
#include <stdexcept>

namespace
{
  using namespace bootlab_sdpx_step;

  void check(bool ok, const char *test)
  {
    if(!El::mpi::AllReduce(int(ok), El::mpi::MIN, El::mpi::COMM_WORLD))
      throw std::runtime_error(std::string("fast_step failed: ") + test);
  }

  // Same full-precision solver and cutoff as the unpatched SDPB.
  Real full(Matrix &a)
  {
    El::DistMatrix<Real, El::VR, El::STAR> w(a.Grid());
    El::HermitianEigCtrl<Real> ctrl;
    ctrl.tridiagEigCtrl.dcCtrl.cutoff = a.Height()/2 + 1;
    ctrl.tridiagEigCtrl.dcCtrl.secularCtrl.maxIterations = 16384;
    El::HermitianEig(El::LOWER, a, w, ctrl);
    return El::Min(w);
  }

  void cases(const El::Grid &grid)
  {
    Block_Diagonal_Matrix a({}, {}, 0, grid);
    auto diagonal = [&](int n, const Real &x) {
      a.add_block(n, grid);
      auto &b = a.blocks.back();
      El::Zero(b);
      El::ShiftDiagonal(b,x);
    };
    auto compare = [&](const char *name, const Real &expected, int first,
                       int skipped, int fallback) {
      auto original = a;
      Real exact = El::limits::Max<Real>();
      for(auto &b : original.blocks)
        if(b.Height())
          exact = El::Min(exact,full(b));
      // Leave room for the 60 digits lost in the cancellation case.
      check(El::Abs(exact-expected) <= Real("1e-75")*El::Abs(expected),name);
      const auto before = stats();
      const bool root = a.blocks.front().DistComm().Rank()==0;
      const Real got = minimum(a,full);
      const auto &s = stats();
      check(got==exact && s.calls==before.calls+1 &&
            s.blocks-before.blocks==root*(first+skipped+fallback) &&
            s.first-before.first==root*first && s.skipped-before.skipped==root*skipped &&
            s.fallback-before.fallback==root*fallback,name);
      a.blocks.clear();
    };

    diagonal(1,Real(-1));
    diagonal(2,Real(2));
    a.blocks.back().Set(1,0,Real(6));  // eigenvalues -4 and 8
    a.blocks.back().Set(0,1,Real("1e120")); // unused upper triangle
    diagonal(5,Real(0));
    a.add_block(0,grid);
    compare("LOWER and zero",-4,1,2,0);

    const Real one(-1), tiny("1e-60");
    diagonal(3,one);
    diagonal(2,one-tiny);
    compare("adjacent minima indistinguishable in binary64",one-tiny,2,0,0);
    diagonal(3,one);
    diagonal(2,one+Real("1e-8"));
    compare("overlap with Cholesky guard",one,1,0,1);

    // The negative eigenvalue is lost in binary64 by cancellation.
    diagonal(2,Real(1));
    a.blocks.back().Set(1,0,Real(1)+tiny);
    diagonal(3,Real(0));
    compare("ill conditioned",-tiny,2,0,0);
    for(int shift : {-1800,1800})
      {
        Real v(1);
        if(shift<0) v.gmp_float >>= -shift;
        else v.gmp_float <<= shift;
        diagonal(2,-v);
        diagonal(3,v);
        compare("scale beyond double range",-v,1,1,0);
      }
    diagonal(3,Real(0));
    diagonal(4,Real(1));
    compare("zero minimum",0,1,1,0);
    diagonal(2,Real(-3));
    diagonal(128,Real(1));
    diagonal(129,Real(-4));
    compare("128 eligible, 129 fallback wins",-4,1,1,1);
  }

  void split_grid()
  {
    if(El::mpi::Size()<2) return;
    El::mpi::Comm comm;
    const int color = El::mpi::Rank()%2;
    El::mpi::Split(El::mpi::COMM_WORLD,color,El::mpi::Rank(),comm);
    {
      const El::Grid grid(comm);
      Block_Diagonal_Matrix a({}, {}, 0, grid);
      a.add_block(4,grid);
      El::Zero(a.blocks.back());
      El::ShiftDiagonal(a.blocks.back(),Real(color ? -2 : -7));
      const bool root = a.blocks.front().DistComm().Rank()==0;
      const auto before = stats();
      auto original = a;
      const Real ref = El::mpi::AllReduce(full(original.blocks.front()),El::mpi::MIN,El::mpi::COMM_WORLD);
      const Real got = minimum(a,full);
      if(root)
        std::cout << "grid=" << color << " err=" << got-Real(-7) << " diff=" << got-ref
                  << " skipped=" << stats().skipped-before.skipped << std::endl;
      check(got==ref && El::Abs(got-Real(-7)) < Real("1e-140") &&
            stats().skipped-before.skipped==root*color,
            "global winner on a different grid");
    }
    El::mpi::Free(comm);
  }
}

int main(int argc, char **argv)
{
  El::Environment env(argc,argv);
  El::gmp::SetPrecision(512);
  check(bootlab_sdpx_step::enabled(),"BOOTLAB_SDPX_STEP=1");
  cases(El::Grid(El::mpi::COMM_WORLD));
  split_grid();
  bootlab_sdpx_step::report();
  if(El::mpi::Rank()==0) std::cout << "fast_step checks passed\n";
  return 0;
}
