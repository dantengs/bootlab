#pragma once
// Included by exact_dot.hxx after the GMP types are declared.
// Adapted from SDPX.rs exactdot.rs (7dc05f9, SDPX contributors, Apache 2.0):
// radix 2^52 conversion, eight independent streams of VPMADD52LUQ/HUQ,
// exact carry resolution and one nearest-even rounding. Here the streams
// span output rows. A shared scale permits delaying carries across k terms.
#include "tuning.hxx"
#include <cstdint>
#include <vector>
#include <type_traits>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define BL_IFMA_TARGET __attribute__((target("avx512f,avx512ifma")))
#endif

namespace sdpx_dot::ifma
{
inline bool requested()
{
  static const bool on = [] {
    const char *s = std::getenv("BOOTLAB_SDPX_IFMA");
    return s && std::strcmp(s,"1")==0;
  }();
  return on;
}

inline bool available()
{
#ifdef BL_IFMA_TARGET
  static const bool ok = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512ifma");
  return ok;
#else
  return false;
#endif
}

#ifdef BL_IFMA_TARGET
using Word = std::uint64_t;
constexpr Word mask = (Word(1)<<52)-1;
constexpr Word half = Word(1)<<51;
struct alignas(64) Lane { Word v[8]; };

struct Range
{
  long lo = 2000000, hi = -2000000;
  long count = 0;

  bool scan(const M &a)
  {
    for(I j=0; j<a.Width(); ++j)
      for(I i=0; i<a.Height(); ++i)
        {
          const auto v = a(i,j).gmp_float.get_mpf_t();
          if(!v->_mp_size) continue;
          if(v->_mp_exp < -1000000 || v->_mp_exp > 1000000) return false;
          ++count;
          lo = std::min(lo, v->_mp_exp - std::abs(v->_mp_size));
          hi = std::max(hi, v->_mp_exp);
        }
    return count && hi-lo <= 12;
  }
};

// Each packed matrix uses an exact, whole-GMP-word scale. Add H=2^(52L-1)
// to each signed integer, including zeros. No GMP guard word is truncated.
template<int L, class T>
inline void pack(const F &f, long lo, T *dst, T *sum, int lane=0)
{
  const auto x = f.gmp_float.get_mpf_t();
  const int n = std::abs(x->_mp_size);
  mp_limb_t w[13] = {};
  if(n)
    {
      const int off = int(x->_mp_exp - n - lo);
      if(x->_mp_size < 0)
        {
          mpn_neg(w+off,x->_mp_d,n);
          std::fill(w+off+n,w+13,~mp_limb_t(0));
        }
      else
        std::memcpy(w+off,x->_mp_d,n*sizeof(mp_limb_t));
    }
#pragma GCC unroll 16
  for(int d=0; d<L; ++d)
    {
      Word u;
      std::memcpy(&u,reinterpret_cast<const unsigned char *>(w)+(52*d)/8,8);
      u = (u >> ((52*d)%8)) & mask;
      if(d==L-1) u ^= half;
      if constexpr(std::is_same_v<T,Lane>)
        {
          dst[d].v[lane]=u;
          sum[d].v[lane]+=u;
        }
      else
        {
          dst[d]=u;
          sum[d]+=u;
        }
    }
}

struct Scratch
{
  std::vector<Lane> ax;
  std::vector<Word> by;
  mpfr_t rounded;
  Scratch() { mpfr_init2(rounded,El::gmp::Precision()); }
  ~Scratch() { mpfr_clear(rounded); }
  Scratch(const Scratch &) = delete;
  Scratch &operator=(const Scratch &) = delete;
};

// For C +/- AB keep the entire signed dot in an exact MPFR temporary.
// C can contain the two GMP guard limbs. MPFR adds the two exact operands
// and rounds only their sum, including cancellation and disjoint exponents.
struct Addend
{
  mpfr_t dot, old;
  Addend(){mpfr_init2(dot,1600); mpfr_init2(old,704);}
  ~Addend(){mpfr_clear(old); mpfr_clear(dot);}
  Addend(const Addend &)=delete;
};

// The IFMA result is an integer times a power of 2. For a whole-limb
// scale, round the integer by inspecting the guard bit, sticky bits and
// least retained bit before importing it. Wide Schur scratch values fit
// entirely. Only GMP outputs with enough precision enter this path.
inline void rounded_integer(mpf_ptr dst,mp_limb_t *words,int n,bool negative,
                            long scale,mpfr_prec_t bits)
{
  const long drop=64L*n-__builtin_clzll(words[n-1])-bits;
  if(drop>0)
    {
      const int offset=drop/64, bit=drop%64;
      const int last=(drop-1)/64;
      const mp_limb_t guard=mp_limb_t(1)<<((drop-1)%64);
      const mp_limb_t kept=mp_limb_t(1)<<bit;
      bool up=false;
      if(words[last]&guard)
        {
          up=(words[offset]&kept) || (words[last]&(guard-1));
          for(int i=0;!up && i<last;++i) up=words[i]!=0;
        }
      words+=offset;
      n-=offset;
      scale+=64L*offset;
      words[0]&=~(kept-1);
      if(up && mpn_add_1(words,words,n,kept))
        {
          words[0]=1;
          scale+=64L*n;
          n=1;
        }
    }
  mpz_t z;
  mpz_roinit_n(z,words,negative ? -n : n);
  mpf_set_z(dst,z);
  if(scale>0) mpf_mul_2exp(dst,dst,scale);
  else if(scale<0) mpf_div_2exp(dst,dst,-scale);
}

// Base B=2^52. At most (2L-1)*64 < 2^11 unsigned summands per digit.
// Signed carry propagation also has room for the bias corrections.
template<int L, bool extend=false>
BL_IFMA_TARGET inline void block(const Lane *x, const Word *y, int k,
                                 F *c, int rows, long scale, bool subtract, mpfr_ptr rounded, Addend *add=nullptr)
{
  constexpr int N = (104*L+63)/64;
  __m512i acc[2*L] = {};
  for(int t=0; t<k; ++t,x+=L,y+=L)
    {
      if constexpr(extend)
        {
          // Bound each signed lane to at most (2L-1)*64 summands between
          // carries. Discard multiples of B^(2L), as for the final bias.
          if(t && !(t%64))
            {
              const auto mask52=_mm512_set1_epi64(mask);
              for(int d=0;d<2*L-1;++d)
                {
                  acc[d+1]=_mm512_add_epi64(acc[d+1],_mm512_srli_epi64(acc[d],52));
                  acc[d]=_mm512_and_si512(acc[d],mask52);
                }
              acc[2*L-1]=_mm512_and_si512(acc[2*L-1],mask52);
            }
        }
      // Slide a window over the convolution diagonals. Each step retires
      // one low digit and introduces one high digit.
      __m512i v[L+1];
#pragma GCC unroll 16
      for(int d=0; d<L; ++d) v[d]=acc[d];
#pragma GCC unroll 1
      for(int j=0; j<L; ++j)
        {
          const auto b = _mm512_set1_epi64(y[j]);
          v[L]=acc[j+L];
#pragma GCC unroll 16
          for(int i=0; i<L; ++i)
            {
              const auto a = _mm512_load_si512(x[i].v);
              v[i] = _mm512_madd52lo_epu64(v[i],a,b);
              v[i+1] = _mm512_madd52hi_epu64(v[i+1],a,b);
            }
          acc[j]=v[0];
#pragma GCC unroll 16
          for(int i=0; i<L; ++i) v[i]=v[i+1];
        }
#pragma GCC unroll 16
      for(int d=0; d<L; ++d) acc[L+d]=v[d];
    }

  // dot(X,Y) = dot(X+H,Y+H) - H*(sum(X+H)+sum(Y+H)) + kH^2.
  // Sum records immediately follow the packed inputs. Work modulo B^(2L).
  // At L=9/11/13/14/15, inputs occupy <=448/512/640/704/768 bits, leaving >=12
  // high bits per operand, so even k=256 cannot wrap the signed result.
  const auto limb_mask = _mm512_set1_epi64(mask);
  for(int d=0; d<L; ++d)
    {
      const auto s = _mm512_add_epi64(_mm512_load_si512(x[d].v),_mm512_set1_epi64(y[d]));
      const auto low = _mm512_and_si512(_mm512_slli_epi64(s,51),limb_mask);
      acc[L-1+d] = _mm512_sub_epi64(acc[L-1+d],low);
      acc[L+d] = _mm512_sub_epi64(acc[L+d],_mm512_srli_epi64(s,1));
    }
  acc[2*L-1]=_mm512_add_epi64(acc[2*L-1],_mm512_set1_epi64(Word(k)<<50));
  for(int i=0; i<2*L-1; ++i)
    {
      acc[i+1] = _mm512_add_epi64(acc[i+1],_mm512_srai_epi64(acc[i],52));
      acc[i] = _mm512_and_si512(acc[i],limb_mask);
    }
  // Sign-extend the last base-2^52 digit, including any modular wrap.
  acc[2*L-1]=_mm512_srai_epi64(_mm512_slli_epi64(acc[2*L-1],12),12);
  Lane binary[N];
#pragma GCC unroll 32
  for(int i=0; i<N; ++i)
    {
      const int pos = (64*i)/52, shift=(64*i)%52;
      auto u = _mm512_srli_epi64(acc[pos],shift);
      if(pos+1 < 2*L) u = _mm512_or_si512(u,_mm512_slli_epi64(acc[pos+1],52-shift));
      if(shift>40 && pos+2<2*L)
        u = _mm512_or_si512(u,_mm512_slli_epi64(acc[pos+2],104-shift));
      if(i==N-1 && 104*L!=64*N)
        {
          constexpr int pad=64*N-104*L;
          u = _mm512_srai_epi64(_mm512_slli_epi64(u,pad),pad);
        }
      _mm512_store_si512(binary[i].v,u);
    }
  for(int i=0; i<rows; ++i)
    {
      mp_limb_t words[N];
      for(int j=0; j<N; ++j) words[j]=binary[j].v[i];
      const bool neg = (words[N-1]>>63)!=0;
      if(neg) mpn_neg(words,words,N);
      int n=N;
      while(n && !words[n-1]) --n;
      if(!n && !add) { c[i].gmp_float=0; continue; }
      if(!add && !(scale%64) && (sdpx_tune::tileout || sdpx_tune::roundout))
        {
          const auto bits=mpfr_get_prec(rounded);
          auto dst=c[i].gmp_float.get_mpf_t();
          if((bits==1600 ? sdpx_tune::tileout : sdpx_tune::roundout) &&
             bits>=64 && !(bits%64) && mpfr_prec_t(mpf_get_prec(dst))>=bits)
            {
              if(sdpx_tune::verify)
                {
                  mpz_t check;
                  mpz_roinit_n(check,words,(neg!=subtract) ? -n : n);
                  mpfr_set_z_2exp(rounded,check,scale,MPFR_RNDN);
                }
              rounded_integer(dst,words,n,neg!=subtract,scale,bits);
              if(sdpx_tune::verify && mpfr_cmp_f(rounded,dst)!=0)
                throw std::runtime_error("incorrect IFMA output rounding");
              ++sdpx_tune::hits[bits==1600 ? sdpx_tune::raw : sdpx_tune::nearest];
              continue;
            }
        }
      mpz_t z;
      mpz_roinit_n(z,words,(neg!=subtract) ? -n : n);
      if(add)
        {
          mpfr_set_z_2exp(add->dot,z,scale,MPFR_RNDN);
          mpfr_set_f(add->old,c[i].gmp_float.get_mpf_t(),MPFR_RNDN);
          mpfr_add(rounded,add->dot,add->old,MPFR_RNDN);
        }
      else mpfr_set_z_2exp(rounded,z,scale,MPFR_RNDN);
      mpfr_get_f(c[i].gmp_float.get_mpf_t(),rounded,MPFR_RNDN);
    }
}

template<int L,class Output>
inline void product(const M &a, const M &b, Output &c, bool ta, bool tb,
                    int k, bool subtract, int shift, long xa, long yb, bool keep)
{
  thread_local Scratch s;
  Addend *add=nullptr;
  if(keep) { thread_local Addend wide; add=&wide; }
  const int m=c.LocalHeight(), n=c.LocalWidth(), size=(k+1)*L;
  s.ax.resize(size);
  s.by.resize(n*size);
  for(int j=0; j<n; ++j)
    {
      Word *y = s.by.data()+j*size;
      std::fill_n(y+k*L,L,0);
      const I col=c.GlobalCol(j);
      for(int t=0; t<k; ++t)
        pack<L>(tb ? b(col,t) : b(t,col),yb,y+t*L,y+k*L);
    }
  for(int ib=0; ib<m; ib+=8)
    {
      const int rows=std::min(8,m-ib);
      Lane *x=s.ax.data();
      std::fill_n(x+k*L,L,Lane{});
      for(int i=0; i<rows; ++i)
        {
          const I row=c.GlobalRow(ib+i);
          for(int t=0; t<k; ++t)
            pack<L>(ta ? a(t,row) : a(row,t),xa,x+t*L,x+k*L,i);
        }
      for(int j=0; j<n; ++j)
        {
          auto y=s.by.data()+j*size;
          auto dst=c.Matrix().Buffer(ib,j);
          const auto scale=64*(xa+yb)+shift;
          if(k>64) block<L,true>(x,y,k,dst,rows,scale,subtract,s.rounded,add);
          else block<L>(x,y,k,dst,rows,scale,subtract,s.rounded,add);
        }
    }
  auto &st=stats();
  st.batches += ((m+7)/8)*n;
  st.vectorized += m*n;
  st.vector_terms += m*n*k;
  st.hits += m*n;
  st.terms += m*n*k;
}
#endif

template<class Output>
inline bool try_product(const M &a, const M &b, Output &c, bool ta, bool tb,
                        I k, bool subtract, int shift, bool keep)
{
#ifdef BL_IFMA_TARGET
  const bool vector=c.Width()==1 && (keep ? sdpx_tune::by : sdpx_tune::btx && ta);
  if(!requested() || !available() || k<8 || k>(vector ? 256 : 64) ||
     c.LocalHeight()<(vector ? 4 : 8) || c.LocalWidth()<(vector ? 1 : 6) ||
     (keep && !vector && !sdpx_tune::keep) || c.Height()>256 || c.Width()>256 ||
     !sdpx_tune::supported()) return false;
  if(keep)
    for(I j=0;j<c.LocalWidth();++j)
      for(I i=0;i<c.LocalHeight();++i)
        {
          const auto f=c.LockedMatrix()(i,j).gmp_float.get_mpf_t();
          if(std::abs(f->_mp_size)>11 || (f->_mp_size &&
             (f->_mp_exp < -1000000 || f->_mp_exp>1000000 ||
              64*(f->_mp_exp-11)<mpfr_get_emin() || 64*(f->_mp_exp+1)>=mpfr_get_emax())))
            return false;
        }
  Range x,y;
  if(!x.scan(a) || !y.scan(b)) return false;
  if(64*(x.lo+y.lo)+shift < mpfr_get_emin() ||
     64*(x.hi+y.hi)+10 >= mpfr_get_emax()) return false;
  const auto span = std::max(x.hi-x.lo,y.hi-y.lo);
  if(sdpx_tune::mixed && span<=7) product<9>(a,b,c,ta,tb,k,subtract,shift,x.lo,y.lo,keep);
  else if(sdpx_tune::mixed && span<=8) product<11>(a,b,c,ta,tb,k,subtract,shift,x.lo,y.lo,keep);
  else if(span<=10) product<13>(a,b,c,ta,tb,k,subtract,shift,x.lo,y.lo,keep);
  else if(span==11) product<14>(a,b,c,ta,tb,k,subtract,shift,x.lo,y.lo,keep);
  else product<15>(a,b,c,ta,tb,k,subtract,shift,x.lo,y.lo,keep);
  if(keep || vector)
    sdpx_tune::hits[vector ? (keep ? sdpx_tune::long_mv : sdpx_tune::trans_mv) :
                            sdpx_tune::accum]+=sdpx_tune::Count(c.LocalWidth())*c.LocalHeight()*k;
  return true;
#else
  return false;
#endif
}
} // namespace sdpx_dot::ifma
#undef BL_IFMA_TARGET
