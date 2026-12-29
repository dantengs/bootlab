#pragma once

// Independent C++ implementation of the SDPX exactdot arithmetic contract
// (crates/arithmetic/src/exactdot.rs, SDPX contributors, Apache-2.0).
// GMP mpf stores whole limbs, including guard limbs.  Accumulate those actual
// values, then round once to the destination's declared precision, ties to even.
#include <El.hpp>
#include <gmpxx.h>
#include <mpfr.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace sdpx_dot
{
using F = El::BigFloat;
using D = El::DistMatrix<F>;
using M = El::Matrix<F>;
using I = El::Int;

inline bool enabled()
{
  static const bool on = [] {
    const char *v = std::getenv("BOOTLAB_SDPX_DOT");
    return v && std::strcmp(v, "1") == 0;
  }();
  return on;
}

// One solver thread per MPI process. Count owned entries, never replicas.
struct Stats
{
  unsigned long long hits = 0, fallbacks = 0, terms = 0;
  unsigned long long batches = 0, vectorized = 0, vector_terms = 0;
};
inline Stats &stats()
{
  static Stats counters;
  return counters;
}

} // namespace sdpx_dot
#include "ifma_dot.hxx"

namespace sdpx_dot
{
class Accumulator
{
  static constexpr int capacity = 512, max_input = 64;
  mp_limb_t pos[capacity], neg[capacity], product[2 * max_input];
  mpfr_t rounded;

  static void add(mp_limb_t *out, const mp_limb_t *p, int n)
  {
    if(mpn_add_n(out, out, p, n))
      {
        out += n;
        while(++*out == 0) ++out;
      }
  }

public:
  Accumulator() { mpfr_init2(rounded, 64); }
  ~Accumulator() { mpfr_clear(rounded); }
  Accumulator(const Accumulator &) = delete;
  Accumulator &operator=(const Accumulator &) = delete;

  // c <- (subtract ? -1 : 1) * dot(a,b) * 2^shift + (keep ? c : 0)
  // shift = -1 occurs only with keep=false, for off-diagonal constraints.
  bool dot(const F *a, I da, const F *b, I db, I k, bool subtract,
           int shift, bool keep, F &c)
  {
    static_assert(GMP_NAIL_BITS == 0, "GMP limbs must have no nails");
    static_assert(GMP_NUMB_BITS == 64, "expected 64-bit GMP");
    auto out = c.gmp_float.get_mpf_t();
    // Bound before arithmetic on exponents. This range is well within
    // MPFR's default exponent limits and the native signed integer range.
    constexpr long limit = 1000000;
    long lo = 3*limit, hi = -3*limit;
    if(keep && out->_mp_size)
      {
        if(out->_mp_exp < -limit || out->_mp_exp > limit) return false;
        hi = out->_mp_exp;
        lo = hi - std::abs(out->_mp_size);
      }
    for(I t = 0; t < k; ++t)
      {
        const auto x = a[t*da].gmp_float.get_mpf_t();
        const auto y = b[t*db].gmp_float.get_mpf_t();
        if(!x->_mp_size || !y->_mp_size) continue;
        const int nx = std::abs(x->_mp_size), ny = std::abs(y->_mp_size);
        if(nx > max_input || ny > max_input || x->_mp_exp < -limit
           || x->_mp_exp > limit || y->_mp_exp < -limit || y->_mp_exp > limit)
          return false;
        const long e = x->_mp_exp + y->_mp_exp;
        lo = std::min(lo, e - nx - ny);
        hi = std::max(hi, e);
      }
    if(hi < lo) { c.gmp_float = 0; return true; }
    // Each term has magnitude < base^hi. One extra limb suffices for
    // k+1 terms because k is a signed El::Int and base = 2^64.
    if(hi - lo >= capacity) return false;
    int n = int(hi - lo) + 1;
    std::fill_n(pos, n, 0);
    std::fill_n(neg, n, 0);
    if(keep && out->_mp_size)
      {
        int m = std::abs(out->_mp_size);
        auto p = (out->_mp_size < 0 ? neg : pos) + (out->_mp_exp - m - lo);
        std::copy_n(out->_mp_d, m, p);
      }
    for(I t = 0; t < k; ++t)
      {
        auto x = a[t*da].gmp_float.get_mpf_t();
        auto y = b[t*db].gmp_float.get_mpf_t();
        if(!x->_mp_size || !y->_mp_size) continue;
        int nx = std::abs(x->_mp_size), ny = std::abs(y->_mp_size);
        const bool negative = ((x->_mp_size < 0) != (y->_mp_size < 0)) != subtract;
        const long off = x->_mp_exp + y->_mp_exp - nx - ny - lo;
        if(nx == ny) mpn_mul_n(product, x->_mp_d, y->_mp_d, nx);
        else if(nx > ny) mpn_mul(product, x->_mp_d, nx, y->_mp_d, ny);
        else mpn_mul(product, y->_mp_d, ny, x->_mp_d, nx);
        add((negative ? neg : pos) + off, product, nx+ny);
      }
    const int sign = mpn_cmp(pos, neg, n);
    if(!sign) { c.gmp_float = 0; return true; }
    if(sign > 0) mpn_sub_n(pos, pos, neg, n);
    else mpn_sub_n(pos, neg, pos, n);
    while(!pos[n-1]) --n;
    mpz_t z;
    mpz_roinit_n(z, pos, sign > 0 ? n : -n);
    const auto bits = static_cast<mpfr_prec_t>(c.gmp_float.get_prec());
    if(mpfr_get_prec(rounded) != bits) mpfr_set_prec(rounded, bits);
    const long scale = lo * GMP_NUMB_BITS + shift;
    if(scale < mpfr_get_emin() || scale + n * GMP_NUMB_BITS >= mpfr_get_emax())
      return false;
    mpfr_set_z_2exp(rounded, z, scale, MPFR_RNDN);
    // mpf has space for at least 'bits' significant bits, so this is exact.
    mpfr_get_f(out, rounded, MPFR_RNDN);
    return true;
  }
};

template<class Output>
inline void local_product(bool ta, bool tb, const F &alpha, const M &a,
                          const M &b, const F &beta, Output &c)
{
  thread_local Accumulator acc;
  const bool subtract = alpha.gmp_float < 0;
  const int shift = (alpha.gmp_float == 0.5 ? -1 : 0);
  const bool keep = beta.gmp_float != 0;
  const I k = ta ? a.Height() : a.Width();
  const I da = ta ? 1 : a.LDim(), db = tb ? b.LDim() : 1;
  if(sdpx_tune::verify && (keep || c.Width()==1))
    {
      M ref(c.LockedMatrix());
      if(ifma::try_product(a,b,c,ta,tb,k,subtract,shift,keep))
        {
          for(I j=0;j<ref.Width();++j)
            for(I i=0;i<ref.Height();++i)
              {
                const I r=c.GlobalRow(i), col=c.GlobalCol(j);
                const F *p=ta ? a.LockedBuffer(0,r) : a.LockedBuffer(r,0);
                const F *q=tb ? b.LockedBuffer(col,0) : b.LockedBuffer(0,col);
                if(!acc.dot(p,da,q,db,k,subtract,shift,keep,ref(i,j)) ||
                   ref(i,j).gmp_float!=c.LockedMatrix()(i,j).gmp_float)
                  throw std::runtime_error("IFMA full-precision sum differs from GMP");
                ++sdpx_tune::hits[sdpx_tune::checked];
              }
          return;
        }
    }
  else if(ifma::try_product(a,b,c,ta,tb,k,subtract,shift,keep)) return;
  auto &counts = stats();
  for(I j = 0; j < c.LocalWidth(); ++j)
    {
      const I col = c.GlobalCol(j);
      const F *y = tb ? b.LockedBuffer(col,0) : b.LockedBuffer(0,col);
      for(I i = 0; i < c.LocalHeight(); ++i)
        {
          const I row = c.GlobalRow(i);
          const F *x = ta ? a.LockedBuffer(0,row) : a.LockedBuffer(row,0);
          F &v = c.Matrix()(i,j);
          if(acc.dot(x,da,y,db,k,subtract,shift,keep,v))
            {
              ++counts.hits;
              counts.terms += k;
            }
          else
            {
              // This rank already holds every input. A local fallback
              // must not enter a collective while peers finish their dots.
              F sum(0);
              for(I t = 0; t < k; ++t) sum += x[t*da] * y[t*db];
              if(keep) v += alpha * sum;
              else v = alpha * sum;
              ++counts.fallbacks;
            }
        }
    }
}

inline void gemm(El::Orientation ta, El::Orientation tb, const F &alpha,
                 const D &a, const D &b, const F &beta, D &c)
{
  // Work on small PSD blocks only. Never gather the global Schur matrix.
  // Branch conditions are global shapes/scalars identical on the block grid.
  const bool at = ta == El::TRANSPOSE, bt = tb == El::TRANSPOSE;
  const I k = at ? a.Height() : a.Width();
  const bool local = c.Grid().Size() == 1;
  if(!enabled() || !k || !c.Height() || !c.Width()
     || (ta != El::NORMAL && !at) || (tb != El::NORMAL && !bt)
     || (at ? a.Width() : a.Height()) != c.Height()
     || (bt ? b.Height() : b.Width()) != c.Width()
     || (bt ? b.Width() : b.Height()) != k
     || (beta.gmp_float != 0 && beta.gmp_float != 1)
     || (alpha.gmp_float != 1 && alpha.gmp_float != -1
         && !(alpha.gmp_float == 0.5 && beta.gmp_float == 0))
     || (!local && (k > 256 || c.Height() > 256 || c.Width() > 256)))
    {
      if(enabled()) stats().fallbacks +=
        static_cast<unsigned long long>(c.LocalHeight()) * c.LocalWidth();
      El::Gemm(ta,tb,alpha,a,b,beta,c);
      return;
    }
  if(local)
    local_product(at,bt,alpha,a.LockedMatrix(),b.LockedMatrix(),beta,c);
  else
    {
      // Do not reduce rounded partial sums. Each owned output is rounded
      // once after the complete inner dimension, even for cyclic views.
      El::DistMatrix<F,El::STAR,El::STAR> aa(a), bb(b);
      local_product(at,bt,alpha,aa.LockedMatrix(),bb.LockedMatrix(),beta,c);
    }
}
} // namespace sdpx_dot
