// Build with the same Elemental/GMP/MPFR headers and libraries as the solver.
// Run with BOOTLAB_SDPX_DOT=1 under one and multiple MPI ranks.
#include "exact_dot.hxx"
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace
{
using namespace sdpx_dot;

void check(bool valid)
{
  if(!valid) throw std::runtime_error("exact_dot self-test failed");
}

mpq_class rational(const F &v)
{
  mpq_class q;
  mpq_set_f(q.get_mpq_t(), v.gmp_float.get_mpf_t());
  return q;
}

void compare(const F &v, const mpq_class &q)
{
  mpfr_t reference;
  mpfr_init2(reference, v.gmp_float.get_prec());
  mpfr_set_q(reference, q.get_mpq_t(), MPFR_RNDN);
  bool equal = mpfr_cmp_f(reference, v.gmp_float.get_mpf_t()) == 0;
  mpfr_clear(reference);
  check(equal);
}

void scalar_checks()
{
  Accumulator acc;
  std::mt19937_64 random(732441);
  std::vector<F> x(34), y(51);
  auto draw = [&](F &v) {
    mpz_class z = 0;
    for(unsigned i=0; i<11; ++i) z = (z << 64) + static_cast<unsigned long>(random());
    v.gmp_float = z;
    v.gmp_float >>= random() % 1450;
    if(random() % 2) v.gmp_float = -v.gmp_float;
    if(random() % 7 == 0) v.gmp_float = 0;
  };
  for(unsigned rep = 0; rep < 180; ++rep)
    {
      const bool keep = rep % 3 == 0, minus = rep % 2 == 0;
      const int shift = !keep && !minus ? -1 : 0;
      F c(0);
      draw(c);
      mpq_class q = 0;
      for(I i = 0; i < 17; ++i)
        {
          draw(x[2*i]);
          draw(y[3*i]);
          q += rational(x[2*i])*rational(y[3*i]);
        }
      if(minus) q = -q;
      if(shift) q /= 2;
      if(keep) q += rational(c);
      check(acc.dot(x.data(),2,y.data(),3,17,minus,shift,keep,c));
      compare(c,q);
    }
  F c(0);
  for(int i=0; i<3; ++i) x[i] = y[i] = 1;
  x[0].gmp_float <<= 800;
  x[2].gmp_float = -x[0].gmp_float;
  check(acc.dot(x.data(),1,y.data(),1,3,false,0,false,c));
  compare(c,1);
  x[1] = 0;
  check(acc.dot(x.data(),1,y.data(),1,3,false,0,false,c));
  compare(c,0);
  x[0] = 1;
  for(int z : {1,3})
    {
      x[1] = z;
      x[1].gmp_float >>= c.gmp_float.get_prec();
      check(acc.dot(x.data(),1,y.data(),1,2,false,0,false,c));
      compare(c,1+rational(x[1]));
    }
  x[1].gmp_float >>= 40000;
  const auto before = rational(c);
  check(!acc.dot(x.data(),1,y.data(),1,2,false,0,false,c));
  check(rational(c) == before);
}

void matrix_checks()
{
  for(bool ta : {false,true})
    for(bool tb : {false,true})
      for(int mode : {0,1,2})
        {
          D a(ta ? 9 : 5, ta ? 5 : 9), b(tb ? 7 : 9, tb ? 9 : 7);
          D output(7,10);
          D c(El::View(output,1,2,5,7));
          auto fill = [](D &d) {
            for(I j=0; j<d.LocalWidth(); ++j)
              for(I i=0; i<d.LocalHeight(); ++i)
                d.SetLocal(i,j,F(int(3*d.GlobalRow(i)-5*d.GlobalCol(j)+7)));
          };
          fill(a); fill(b); fill(c);
          gemm(ta ? El::TRANSPOSE : El::NORMAL, tb ? El::TRANSPOSE : El::NORMAL,
               F(mode==0 ? 1.0 : mode==1 ? -1.0 : 0.5),a,b,F(mode==1 ? 1 : 0),c);
          for(I j=0; j<c.LocalWidth(); ++j)
            for(I i=0; i<c.LocalHeight(); ++i)
              {
                const int r = c.GlobalRow(i), s = c.GlobalCol(j);
                int sum = 0;
                for(int t=0; t<9; ++t)
                  sum += (ta ? 3*t-5*r+7 : 3*r-5*t+7)
                         * (tb ? 3*s-5*t+7 : 3*t-5*s+7);
                mpq_class q = sum;
                if(mode==1) q = 3*r-5*s+7-q;
                if(mode==2) q /= 2;
                compare(c.GetLocal(i,j),q);
              }
        }
  check(stats().fallbacks == 0);
  size_t owned = 0;
  D output(7,10);
  D view(El::View(output,1,2,5,7));
  owned = view.LocalHeight()*view.LocalWidth();
  check(stats().hits == 12*owned && stats().terms == 9*stats().hits);
}
}

int main(int argc, char **argv)
{
  El::Environment env(argc,argv);
  El::gmp::SetPrecision(512);
  check(sdpx_dot::enabled());
  scalar_checks();
  matrix_checks();
  if(El::mpi::Rank()==0) std::cout << "exact_dot checks passed\n";
  return 0;
}
