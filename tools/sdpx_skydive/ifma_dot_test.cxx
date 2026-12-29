// Run with BOOTLAB_SDPX_DOT=1 BOOTLAB_SDPX_IFMA=1 on one and four ranks.
// Compare every owned output against the scalar GMP accumulator AND an
// independent rational evaluation, with one final nearest-even rounding.
#include "exact_dot.hxx"
#include <iostream>
#include <random>
#include <vector>

namespace
{
using namespace sdpx_dot;
using Count = unsigned long long;
enum class Pattern { dense, mixed, cancel, wide, tie, carry, span11, span12, span13 };

mpq_class rational(const F &x)
{
  mpq_class q;
  mpq_set_f(q.get_mpq_t(),x.gmp_float.get_mpf_t());
  return q;
}

// Each rank constructs the same logical rows of op(A) and columns of op(B).
// This reference never reads back a redistributed matrix.
void fill(std::vector<F> &v, I k, bool left, Pattern p, std::mt19937_64 &rng)
{
  const mpz_class top = mpz_class(1) << 512;
  for(size_t i = 0; i < v.size(); ++i)
    {
      auto &f = v[i].gmp_float;
      const int r = static_cast<int>(i / k), t = static_cast<int>(i % k);
      if(p == Pattern::cancel)
        {
          // (L+1)(L-1)-L^2 = -1. The two products have ~1024 bits.
          // The third term changes the result to -1, 0 or +1.
          const mpz_class L = top - 93;
          f = 0;
          if(t == 0) f = L + (left ? 1 : -1);
          if(t == 1) f = L;
          if(t == 1 && !left) f = -f;
          if(t == 2) f = left ? r % 3 : 1;
          if(r % 2) f = -f;
        }
      else if(p == Pattern::wide)
        {
          // More than 200 limbs separate cancelling products and the
          // residual. A narrow SIMD window must defer safely to GMP.
          f = t < 3 ? 1 : 0;
          if(t == 1) f >>= 4097 + (r % 41);
          else f <<= 4096 + (r % 53);
          if((!left && t == 2) != (r % 2 != 0)) f = -f;
        }
      else if(p == Pattern::tie)
        {
          f = t < 2 ? 1 : 0;
          if(left && t == 1)
            {
              f = 1 + 2*(r % 2);
              f >>= 512;
            }
          if(!left && r % 2) f = -f;
        }
      else if(p == Pattern::span11 || p == Pattern::span12 || p == Pattern::span13)
        {
          // Exactly 8 full GMP limbs, offset by 0 or 3/4/5 words.
          // This exercises the last accepted window and the first rejected one.
          f = top - (1+2*(r%7));
          if(t%2) f <<= 64*(p==Pattern::span11 ? 3 : p==Pattern::span12 ? 4 : 5);
          if((r+t+int(left))%3==0) f=-f;
        }
      else if(p == Pattern::carry)
        {
          f = top - 1;
          if(r % 2) f = -f;
        }
      else
        {
          // Force a full significand, varying signs and the low digits.
          // Mixed cases also exercise GMP guard limbs and zero products.
          mpz_class z = 0;
          const int words = p == Pattern::dense ? 8 : 8 + (r+t)%3;
          for(int w = 0; w < words; ++w)
            z = (z << 64) + static_cast<unsigned long>(rng());
          mpz_setbit(z.get_mpz_t(),64*words-1);
          f = z;
          f >>= (p == Pattern::dense ? 512 : 64*words + int(rng()%251) - 125);
          if(rng() & 1) f = -f;
          if(p == Pattern::mixed && (r == 0 || (r+t)%9 == 1)) f = 0;
        }
    }
}

// Exhaust every possible bit offset for a nearest-even tie as well as
// its two neighbors. Include all-one cases which carry into a new limb.
int rounding()
{
  int errors=0,count=0;
  for(int bits:{256,320,384,448,512,1600})
    {
      mpfr_t want;
      mpfr_init2(want,bits);
      mpf_class got(0,bits);
      for(int shift=1;shift<=130;++shift)
        for(int tail:{1,2,3,34})
          for(int delta:{-1,0,1})
            for(int sign:{-1,1})
              {
                mpz_class z=((mpz_class(1)<<bits)-tail)<<shift;
                z+=(mpz_class(1)<<(shift-1))+delta;
                int n=mpz_size(z.get_mpz_t());
                std::vector<mp_limb_t> words(n);
                for(int i=0;i<n;++i) words[i]=mpz_getlimbn(z.get_mpz_t(),i);
                const long scale=64L*(shift-80);
                ifma::rounded_integer(got.get_mpf_t(),words.data(),n,sign<0,scale,bits);
                if(sign<0) z=-z;
                mpfr_set_z_2exp(want,z.get_mpz_t(),scale,MPFR_RNDN);
                if(mpfr_cmp_f(want,got.get_mpf_t())) ++errors;
                ++count;
              }
      mpfr_clear(want);
    }
  if(!El::mpi::Rank()) std::cout<<"rounding tests="<<count<<" errors="<<errors<<"\n";
  return errors;
}

struct Audit
{
  Count checked = 0, errors = 0, expected = 0;
  Accumulator gmp;
  void run(Pattern p, I m, I n, I k, bool ta, bool tb,
           double alpha, bool keep, bool padded = true)
  {
    std::mt19937_64 rng(830033u + static_cast<unsigned>(p));
    std::vector<F> x(m*k), y(n*k), z(m*n);
    fill(x,k,true,p,rng);
    fill(y,k,false,p,rng);
    fill(z,n,true,Pattern::dense,rng);
    const I ah = ta ? k : m, aw = ta ? m : k;
    const I bh = tb ? n : k, bw = tb ? k : n;
    const I di = padded ? 1 : 0, dj = padded ? 3 : 0;
    D as(ah+2*di,aw+2*dj), bs(bh+2*dj,bw+2*di), cs(m+2*di,n+2*dj);
    El::Fill(as,F(-17)); El::Fill(bs,F(13)); El::Fill(cs,F(91));
    D av(El::View(as,di,dj,ah,aw)), bv(El::View(bs,dj,di,bh,bw));
    D cv(El::View(cs,di,dj,m,n));
    D &a = padded ? av : as, &b = padded ? bv : bs, &c = padded ? cv : cs;
    auto assign = [](D &d, auto value) {
      for(I j=0; j<d.LocalWidth(); ++j)
        for(I i=0; i<d.LocalHeight(); ++i)
          d.SetLocal(i,j,value(d.GlobalRow(i),d.GlobalCol(j)));
    };
    assign(a,[&](I i,I j) -> const F & {return x[ta ? j*k+i : i*k+j];});
    assign(b,[&](I i,I j) -> const F & {return y[tb ? i*k+j : j*k+i];});
    assign(c,[&](I i,I j) -> const F & {return z[i*n+j];});

    const Count before = stats().vectorized;
    gemm(ta ? El::TRANSPOSE : El::NORMAL, tb ? El::TRANSPOSE : El::NORMAL,
         F(alpha),a,b,F(keep ? 1 : 0),c);
    const Count owned = static_cast<Count>(c.LocalHeight()) * c.LocalWidth();
    const Count batch_outputs = stats().vectorized - before;
    if(batch_outputs > owned) ++errors;
    if((p==Pattern::span11 || p==Pattern::span12 || p==Pattern::dense ||
        p==Pattern::tie || p==Pattern::cancel || (p==Pattern::carry && k==64))
       && batch_outputs!=owned) ++errors;
    if((p==Pattern::span13 || p==Pattern::wide || (k>64 && n>1)) && batch_outputs) ++errors;
    expected += static_cast<Count>(m)*n;
    mpfr_t ref;
    mpfr_init2(ref,512);
    for(I j=0; j<cs.LocalWidth(); ++j)
      for(I i=0; i<cs.LocalHeight(); ++i)
        {
          const I r = cs.GlobalRow(i)-di, s = cs.GlobalCol(j)-dj;
          const auto &v = cs.LockedMatrix()(i,j).gmp_float;
          if(r < 0 || s < 0 || r >= m || s >= n)
            {
              if(v != 91) ++errors;
              continue;
            }
          const F *row = &x[r*k], *col = &y[s*k];
          F scalar(z[r*n+s]);
          mpq_class q = 0;
          for(I t=0; t<k; ++t) q += rational(row[t])*rational(col[t]);
          if(alpha < 0) q = -q;
          if(alpha == 0.5) q /= 2;
          if(keep) q += rational(scalar);
          mpfr_set_q(ref,q.get_mpq_t(),MPFR_RNDN);
          if(!gmp.dot(row,1,col,1,k,alpha<0,alpha==0.5 ? -1 : 0,keep,scalar)
             || v != scalar.gmp_float || mpfr_cmp_f(ref,v.get_mpf_t()) != 0)
            {
              if(errors++ < 3)
                std::cerr << "IFMA mismatch rank=" << El::mpi::Rank()
                          << " pattern=" << int(p) << " transpose=" << ta << tb
                          << " alpha=" << alpha << " beta=" << keep
                          << " row=" << r << " col=" << s << '\n';
            }
          ++checked;
        }
    mpfr_clear(ref);
  }
};
}

int main(int argc, char **argv)
{
  El::Environment env(argc,argv);
  El::gmp::SetPrecision(512);
  sdpx_tune::keep=sdpx_tune::by=sdpx_tune::btx=true;
  sdpx_tune::verify=true;
  sdpx_tune::tileout=sdpx_tune::roundout=true;
  Audit test;
  test.errors+=rounding();
  test.run(Pattern::dense,48,48,48,false,false,1,false,false);
  // Both output axes have partial groups of eight, including on a 2x2 grid.
  for(bool ta : {false,true})
    for(bool tb : {false,true})
      {
        test.run(Pattern::dense,35,37,33,ta,tb,-1,false);
        test.run(Pattern::mixed,35,37,33,ta,tb,ta ? 0.5 : -1,!ta);
      }
  test.run(Pattern::cancel,35,37,33,false,false,1,false);
  test.run(Pattern::wide,35,37,33,true,false,-1,false);
  test.run(Pattern::tie,35,37,33,false,true,1,false);
  test.run(Pattern::carry,35,37,97,false,false,1,false);
  test.run(Pattern::carry,19,21,64,false,false,1,false);
  test.run(Pattern::span11,19,21,64,false,true,0.5,false);
  test.run(Pattern::span12,19,21,64,true,true,-1,false);
  test.run(Pattern::span13,19,21,64,true,false,1,false);
  test.run(Pattern::dense,35,37,33,true,false,-1,true);
  test.run(Pattern::span12,19,21,64,false,true,-1,true);
  for(int k:{64,65,128,129,146,192,255,256})
    {
      test.run(Pattern::dense,35,1,k,false,false,-1,true);
      test.run(Pattern::span12,35,1,k,true,false,1,false);
      test.run(Pattern::carry,35,1,k,false,false,-1,true);
      test.run(Pattern::cancel,35,1,k,false,false,1,true);
    }
  const auto &s = sdpx_dot::stats();
  Count local[] = {test.checked,test.errors,s.batches,s.vectorized,
                   (!s.batches || !s.vectorized) ? 1ULL : 0ULL};
  Count total[5] = {};
  MPI_Allreduce(local,total,5,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
  const bool ok = total[0] == test.expected && total[1] == 0 && total[4] == 0;
  if(El::mpi::Rank() == 0)
    std::cout << "ifma_dot checks " << (ok ? "passed" : "failed")
              << " outputs=" << total[0] << " errors=" << total[1]
              << " batches=" << total[2] << " vectorized=" << total[3]
              << " ranks_without_IFMA=" << total[4] << '\n';
  return ok ? 0 : 1;
}
