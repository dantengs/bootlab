#pragma once
#include "exact_dot.hxx"
#include "sdp_solve/Block_Info.hxx"
#include <array>
#include <numeric>
#include <memory>

// Integer P^T P on the normalized, shifted P. SDPX-style radix-52 IFMA,
// here striping the long reduction across lanes rather than output rows.
namespace sdpx_q
{
using sdpx_dot::D;
using sdpx_dot::F;
using sdpx_dot::I;
inline unsigned long long entries = 0, verified = 0;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define SKY_Q_TARGET __attribute__((target("avx512f,avx512ifma")))
using namespace sdpx_dot::ifma;
using Sum = std::array<Word,10>;
static_assert(sizeof(double)==8 && GMP_NUMB_BITS==64);

// Reuse the existing residue input window, accessing its storage via memcpy
// and unaligned loads. Eight consecutive rows share one record. The
// 256,320,384,448,512-bit modes use 6,7,8,9,10 radix-52 digits respectively.
template<int Digits=10>
inline bool put(double *col, int row, mpz_srcptr z)
{
  const int n = mpz_size(z);
  static_assert(Digits>=6 && Digits<=10);
  if(n>Digits-1 || (n==Digits-1 && mpz_getlimbn(z,Digits-2)>1)) return false;
  mp_limb_t w[10]={};
  if(mpz_sgn(z)<0)
    {
      mpn_neg(w,mpz_limbs_read(z),n);
      std::fill(w+n,w+10,~mp_limb_t(0));
    }
  else if(n)
    std::memcpy(w,mpz_limbs_read(z),n*sizeof(mp_limb_t));
  col += (row/8)*(8*Digits) + row%8;
#pragma GCC unroll 16
  for(int d=0; d<Digits; ++d)
    {
      Word v;
      std::memcpy(&v,reinterpret_cast<const unsigned char *>(w)+(52*d)/8,8);
      v = (v >> ((52*d)%8)) & mask;
      if(d==Digits-1) v ^= half; // H=2^(52 Digits-1), including padding
      std::memcpy(col+8*d,&v,8);
    }
  return true;
}

template<int Digits=10>
SKY_Q_TARGET inline Sum column_sum(const double *col, int groups)
{
  __m512i s[Digits]={};
  for(int i=0; i<groups; ++i,col+=8*Digits)
    for(int d=0; d<Digits; ++d)
      s[d]=_mm512_add_epi64(s[d],_mm512_loadu_si512(col+8*d));
  Sum result{};
  if(groups<=255)
    for(int d=0; d<Digits; ++d) result[d]=_mm512_reduce_add_epi64(s[d]);
  else
    {
      // Each lane has at most 1024 radix-52 digits (<2^62). The full
      // sum can need 65 bits. Reduce the low and high parts separately.
      // For D digits, H=2^(52D-1). Preserve 52D+1 bits modulo H*4.
      Word carry=0;
      const auto low=_mm512_set1_epi64(mask);
      for(int d=0;d<Digits;++d)
        {
          const Word v=carry+_mm512_reduce_add_epi64(_mm512_and_si512(s[d],low));
          result[d]=v&mask;
          carry=(v>>52)+_mm512_reduce_add_epi64(_mm512_srli_epi64(s[d],52));
        }
      result[Digits-1]|=(carry&1)<<52;
    }
  return result;
}

// With 10 digits at 512-bit precision, k<=8192 and |x|,|y|<2^513. The absolute
// dot product is strictly below 2^1039, inside the signed 1040-bit range.
// Compact modes keep their old bounds.
template<bool direct=false,int Digits=10>
SKY_Q_TARGET inline void dot(const double *x, const double *y, int groups,
                             const Sum &sx, const Sum &sy, mpf_ptr out)
{
  constexpr int limbs=(104*Digits+63)/64;
  constexpr int high=104*Digits-64*(limbs-1);
  __m512i acc[2*Digits]={};
  while(groups)
    {
      const int chunk = std::min(128,groups);
      groups -= chunk;
      // Each digit receives at most 19*128 < 4096 unsigned 52-bit
      // summands plus a previous digit and carry. Propagate before wrap.
      for(int t=0; t<chunk; ++t,x+=8*Digits,y+=8*Digits)
        {
          // Twenty accumulators, ten common factors and one multiplier
          // fit the 32 architectural ZMM registers of AVX-512.
          if constexpr(direct)
            {
              __m512i a[Digits];
#pragma GCC unroll 10
              for(int i=0;i<Digits;++i) a[i]=_mm512_loadu_si512(x+8*i);
#pragma GCC unroll 10
              for(int j=0;j<Digits;++j)
                {
                  auto b=_mm512_loadu_si512(y+8*j);
#pragma GCC unroll 10
                  for(int i=0;i<Digits;++i)
                    {
                      acc[i+j]=_mm512_madd52lo_epu64(acc[i+j],a[i],b);
                      acc[i+j+1]=_mm512_madd52hi_epu64(acc[i+j+1],a[i],b);
                    }
                }
              continue;
            }
          __m512i v[Digits+1];
#pragma GCC unroll 16
          for(int i=0; i<Digits; ++i) v[i]=acc[i];
#pragma GCC unroll 1
          for(int j=0; j<Digits; ++j)
            {
              auto b=_mm512_loadu_si512(y+8*j);
              v[Digits]=acc[Digits+j];
#pragma GCC unroll 16
              for(int i=0; i<Digits; ++i)
                {
                  auto a=_mm512_loadu_si512(x+8*i);
                  v[i]=_mm512_madd52lo_epu64(v[i],a,b);
                  v[i+1]=_mm512_madd52hi_epu64(v[i+1],a,b);
                }
              acc[j]=v[0];
#pragma GCC unroll 16
              for(int i=0; i<Digits; ++i) v[i]=v[i+1];
            }
#pragma GCC unroll 16
          for(int i=0; i<Digits; ++i) acc[i+Digits]=v[i];
        }
      const auto m=_mm512_set1_epi64(mask);
      for(int i=0; i<2*Digits-1; ++i)
        {
          acc[i+1]=_mm512_add_epi64(acc[i+1],_mm512_srli_epi64(acc[i],52));
          acc[i]=_mm512_and_si512(acc[i],m);
        }
      acc[2*Digits-1]=_mm512_and_si512(acc[2*Digits-1],m);
    }
  Word a[2*Digits];
  for(int i=0; i<2*Digits; ++i) a[i]=_mm512_reduce_add_epi64(acc[i]);
  // Remove H times the sum of both biased columns. k*H^2 vanishes
  // modulo 2^(104 Digits) because the padded reduction length is a multiple of 8.
  for(int i=0; i<Digits; ++i)
    {
      Word s=sx[i]+sy[i];
      a[Digits-1+i]-=(s&1)<<51;
      a[Digits+i]-=s>>1;
    }
  mp_limb_t w[limbs]={};
  for(int i=0; i<2*Digits; ++i)
    {
      if(i<2*Digits-1) a[i+1]+=static_cast<std::int64_t>(a[i])>>52;
      const Word d=a[i]&mask;
      const int pos=(52*i)/64, shift=(52*i)%64;
      w[pos]|=d<<shift;
      if(shift>12) w[pos+1]|=d>>(64-shift);
    }
  const bool neg=w[limbs-1]>>(high-1);
  if(neg)
    {
      if constexpr(high<64) w[limbs-1]|=~mp_limb_t(0)<<high;
      mpn_neg(w,w,limbs);
    }
  int n=limbs;
  while(n && !w[n-1]) --n;
  mpz_t z;
  mpz_roinit_n(z,w,neg ? -n : n);
  mpf_set_z(out,z); // match native integer -> GMP, including guard limbs
}
#undef SKY_Q_TARGET
#endif

using Columns=El::DistMatrix<F,El::STAR,El::VR>;
// Intermediate columns belong only to the initialize -> Cholesky call.
struct Layout;
inline thread_local Layout *current=nullptr;
struct Layout
{
  Layout *previous=current;
  D &target;
  std::unique_ptr<Columns> columns;
  std::unique_ptr<El::DistMatrix<F,El::VR,El::STAR>> rows;
  explicit Layout(D &q,bool enabled):target(q) {current=enabled ? this : nullptr;}
  ~Layout(){current=previous;}
  Layout(const Layout &)=delete;
};

// No entry of P is overwritten during fused packing. A quotient is needed
// only through the integer part of 2^512 P_ij / norm_j. Use 832-bit
// reciprocals and products, returning to native division on integer edges.
struct Scale
{
  mpf_class reciprocal{0,832}, product{0,832};
  F native;
  mpf_srcptr norm=nullptr;
  void prepare(const F &v)
  {
    norm=v.gmp_float.get_mpf_t();
    if(sdpx_tune::qrec && mpf_sgn(norm))
      {
        auto p=reciprocal.get_mpf_t();
        ++sdpx_tune::hits[sdpx_tune::quotients];
        mpf_ui_div(p,1,norm);
        mpf_mul_2exp(p,p,El::gmp::Precision());
      }
  }
  mpf_srcptr apply(mpf_srcptr x)
  {
    if(!norm || !mpf_sgn(norm) || !mpf_sgn(x)) return x;
    if(sdpx_tune::qrec)
      {
        auto p=product.get_mpf_t();
        mpf_mul(p,x,reciprocal.get_mpf_t());
        // Bound |quotient|<2^513. Even allowing one lost GMP limb
        // per operation, the absolute error is well below 2^-64.
        const long f=std::abs(p->_mp_size)-p->_mp_exp;
        if(p->_mp_exp<=9 && f>0 && f<=std::abs(p->_mp_size) &&
           p->_mp_d[f-1] && p->_mp_d[f-1]!=~mp_limb_t(0)) return p;
        if(p->_mp_exp<0) return p;
        ++sdpx_tune::hits[sdpx_tune::boundary];
      }
    auto p=native.gmp_float.get_mpf_t();
    mpf_div(p,x,norm);
    mpf_mul_2exp(p,p,El::gmp::Precision());
    return p;
  }
};

// Share the full 832-bit reciprocal and its guard limbs only within
// one homogeneous MPI shared-memory window. No process-local pointers
// enter the packet. The packed matrix occupies the preceding words.
struct ReciprocalPacket
{
  mp_exp_t exponent;
  int size;
  mp_limb_t limbs[16];
};
static_assert(sizeof(ReciprocalPacket)%sizeof(double)==0);
constexpr size_t packet_words=sizeof(ReciprocalPacket)/sizeof(double);

// Select the least demanding path that every rank can support. Check
// capacity before subtracting so a small window cannot wrap size_t.
enum class Packing { native, per_block, shared };
inline Packing packing_path(bool eligible,bool share,size_t capacity,size_t packed,size_t n)
{
  Packing local=Packing::native;
  if(eligible && capacity>=packed)
    local=share && (capacity-packed)/packet_words>=n ? Packing::shared : Packing::per_block;
  return Packing(El::mpi::AllReduce(int(local),El::mpi::MIN,El::mpi::COMM_WORLD));
}

template<class Window>
inline bool share_scales(Window &win,double *tail,const std::vector<F> &norms,
                         std::vector<Scale> &scales)
{
  const int n=static_cast<int>(norms.size());
  const auto world=El::mpi::COMM_WORLD;
  const int width=(n+world.Size()-1)/world.Size();
  scales.resize(n);
  for(int j=world.Rank()*width;j<std::min(n,(world.Rank()+1)*width);++j)
    {
      scales[j].prepare(norms[j]);
      ReciprocalPacket packet{};
      if(mpf_sgn(scales[j].norm))
        {
          const auto src=scales[j].reciprocal.get_mpf_t();
          packet.exponent=src->_mp_exp;
          packet.size=src->_mp_size;
          if(packet.size>0 && packet.size<=16)
            std::copy_n(src->_mp_d,packet.size,packet.limbs);
          else packet.size=-1;
        }
      std::memcpy(tail+j*packet_words,&packet,sizeof(packet));
    }
  win.Fence();
  for(int j=0;j<n;++j)
    {
      ReciprocalPacket packet;
      std::memcpy(&packet,tail+j*packet_words,sizeof(packet));
      auto dest=scales[j].reciprocal.get_mpf_t();
      if(packet.size<0 || packet.size>16 || packet.size>dest->_mp_prec+1)
        return false;
      dest->_mp_exp=packet.exponent;
      dest->_mp_size=packet.size;
      std::copy_n(packet.limbs,packet.size,dest->_mp_d);
      scales[j].norm=norms[j].gmp_float.get_mpf_t();
    }
  return true;
}

template<int Digits,class Window,class Out>
inline bool try_width(const Environment &env, const Block_Info &info, Window &win,
                  const std::vector<D> &blocks, Out &q,
                  const std::vector<F> *norms=nullptr)
{
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if(env.num_nodes()!=1) return false;
  sdpx_tune::Timer timer(sdpx_tune::q_pack);
  auto sizes=info.schur_block_sizes();
  std::vector<size_t> offsets(sizes.size()+1);
  std::partial_sum(sizes.begin(),sizes.end(),offsets.begin()+1);
  const auto k=offsets.back();
  const auto n=q.Width();
  const bool wide=sdpx_tune::qwide && Digits==10 && El::gmp::Precision()==512;
  if(k==0 || k>(wide?8192:2040) || n<=0 || n>(wide?1024:256) || q.Height()!=n) return false;
  const int groups=(k+7)/8, stride=groups*8*Digits;
  const auto world=El::mpi::COMM_WORLD;
  const size_t capacity=win.num_primes*win.prime_stride;
  const size_t packed=size_t(stride)*n;
  int ok=available() && sdpx_tune::supported() && blocks.size()==info.block_indices.size()
         && (!norms || norms->size()==size_t(n));
  for(size_t b=0; ok && b<blocks.size(); ++b)
    ok=blocks[b].Width()==n && size_t(blocks[b].Height())==sizes.at(info.block_indices[b]);
  const bool share=norms && sdpx_tune::qwindow && sdpx_tune::qrec && El::gmp::Precision()==512;
  const auto path=packing_path(ok,share,capacity,packed,n);
  if(path==Packing::native) return false;
  double *p=win.residues.front().Buffer();
  mpz_class z;
  Scale local;
  std::vector<Scale> scales;
  ok=1;
  if(path==Packing::shared)
    {
      ok=share_scales(win,p+packed,*norms,scales);
      if(!world.Rank()) sdpx_tune::hits[sdpx_tune::window_columns]+=n;
    }
  if(El::mpi::Rank()==0)
    for(I j=0; j<n; ++j)
      for(int t=int(k); t<8*groups; ++t) put<Digits>(p+j*stride,t,z.get_mpz_t());
  for(size_t b=0; ok && b<blocks.size(); ++b)
    {
      const auto &m=blocks[b];
      const size_t offset=offsets[info.block_indices[b]];
      for(I j=0; j<m.LocalWidth(); ++j)
        {
          auto &scale=path==Packing::shared ? scales[m.GlobalCol(j)] : local;
          if(norms && path!=Packing::shared) scale.prepare(norms->at(m.GlobalCol(j)));
          for(I i=0; i<m.LocalHeight(); ++i)
          {
            auto f=scale.apply(m.LockedMatrix()(i,j).gmp_float.get_mpf_t());
            if(f->_mp_exp>9 && f->_mp_size) { ok=0; continue; }
            mpz_set_f(z.get_mpz_t(),f); // truncate toward zero like fmpz_set_mpf
            if(!put<Digits>(p+m.GlobalCol(j)*stride,offset+m.GlobalRow(i),z.get_mpz_t())) ok=0;
          }
        }
    }
  win.Fence();
  if(!El::mpi::AllReduce(ok,El::mpi::MIN,world)) return false;
  timer.next(sdpx_tune::q_mult);
  std::vector<Sum> sums(n);
  for(I i=0; i<n; ++i)
    if(q.IsLocalRow(i) || q.IsLocalCol(i)) sums[i]=column_sum<Digits>(p+i*stride,groups);
  const I tile=sdpx_tune::qt;
  auto kernel=sdpx_tune::qloop ? dot<true,Digits> : dot<false,Digits>;
  for(I jj=0;jj<q.LocalWidth();jj+=tile)
    for(I ii=0;ii<q.LocalHeight();ii+=tile)
      for(I j=jj;j<std::min(jj+tile,q.LocalWidth());++j)
        for(I i=ii;i<std::min(ii+tile,q.LocalHeight());++i)
          {
            auto a=q.GlobalRow(i), b=q.GlobalCol(j);
            if(a>b) break;
            kernel(p+a*stride,p+b*stride,groups,sums[a],sums[b],q.Matrix()(i,j).gmp_float.get_mpf_t());
            ++entries;
          }
  if constexpr(Digits<10) ++sdpx_tune::hits[sdpx_tune::compact];
  win.Fence(); // release the window for the next multiply or verification
  return true;
#else
  return false;
#endif
}

template<class Window,class Out>
inline bool try_q(const Environment &env,const Block_Info &info,Window &win,
                  const std::vector<D> &blocks,Out &q,const std::vector<F> *norms=nullptr)
{
  if(sdpx_tune::qshort && sdpx_tune::mixed)
    switch(El::gmp::Precision())
      {
      case 256: return try_width<6>(env,info,win,blocks,q,norms);
      case 320: return try_width<7>(env,info,win,blocks,q,norms);
      case 384: return try_width<8>(env,info,win,blocks,q,norms);
      case 448: return try_width<9>(env,info,win,blocks,q,norms);
      }
  return try_width<10>(env,info,win,blocks,q,norms);
}

inline void check(const D &q, const D &reference)
{
  int ok=1;
  for(I j=0; j<q.LocalWidth(); ++j)
    for(I i=0; i<q.LocalHeight(); ++i)
      if(q.GlobalRow(i)<=q.GlobalCol(j))
        {
          auto x=q.LockedMatrix()(i,j).gmp_float.get_mpf_t();
          auto y=reference.LockedMatrix()(i,j).gmp_float.get_mpf_t();
          if(mpf_cmp(x,y)!=0) ok=0;
          ++verified;
        }
  if(!El::mpi::AllReduce(ok,El::mpi::MIN,El::mpi::COMM_WORLD))
    throw std::runtime_error("IFMA Q differs from native integer SYRK");
}

// Single-use scratch columns can feed the factorization without a second
// redistribution. Restore only the upper triangle in exactly native order.
template<class Normalizer,class Window,class Check>
inline bool fused(const Environment &env,const Block_Info &info,Window &win,
                  std::vector<D> &p,D &q,Normalizer &normalizer,bool verify_q,Check reference)
{
  if(!sdpx_tune::qfuse || !sdpx_tune::supported()) return false;
  const bool direct=current && &current->target==&q && sdpx_tune::qcols &&
                    q.Width()>=64 && q.Width()<=192;
  const bool byrow=current && &current->target==&q && sdpx_tune::qrows &&
                   q.Width()>=64 && q.Width()<=192;
  const auto &s=normalizer.column_norms;
  if(byrow)
    {
      current->rows=std::make_unique<El::DistMatrix<F,El::VR,El::STAR>>(q.Height(),q.Width(),q.Grid());
      El::Zero(*current->rows);
      if(!try_q(env,info,win,p,*current->rows,&s))
        {current->rows.reset();return false;}
      ++sdpx_tune::hits[sdpx_tune::column];
    }
  else if(direct)
    {
      current->columns=std::make_unique<Columns>(q.Height(),q.Width(),q.Grid());
      El::Zero(*current->columns);
      if(!try_q(env,info,win,p,*current->columns,&s))
        {current->columns.reset();return false;}
      ++sdpx_tune::hits[sdpx_tune::column];
    }
  else if(!try_q(env,info,win,p,q,&s)) return false;
  if(verify_q)
    {
      if(byrow) q=*current->rows;
      else if(direct) q=*current->columns;
      auto normalized=p;
      normalizer.normalize_and_shift_P_blocks(normalized);
      reference(normalized);
    }
  sdpx_tune::Timer timing(sdpx_tune::q_restore);
  auto restore=[&](auto &out){
    for(I b=0;b<out.LocalWidth();++b)
      for(I a=0;a<out.LocalHeight();++a)
        {
          const I i=out.GlobalRow(a),j=out.GlobalCol(b);
          if(i>j) break;
          auto &v=out.Matrix()(a,b);
          F t=v >> (2*normalizer.precision);
          if(i==j && El::Abs(t-F(1))>=(F(1) >> (normalizer.precision/2)))
            throw std::runtime_error("normalized Q diagonal failed");
          v=t*s[i]*s[j];
        }
  };
  if(byrow) restore(*current->rows);
  else if(direct) restore(*current->columns);
  else restore(q);
  ++sdpx_tune::hits[sdpx_tune::fused];
  return true;
}
} // namespace sdpx_q
