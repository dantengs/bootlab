#pragma once
#include "schur_chol.hxx"

// Alternative column-wise Cholesky. Each pivot and its entire column
// live on one process. The column is broadcast once. No partial sums of
// inner products cross MPI boundaries. Write the upper factor in place
// of the columns only after copying out the unfactored lower triangle.
namespace sdpx_column
{
using namespace sdpx_chol;
inline bool factor(D &q,M *upper,int bits)
{
  const I n=q.Height();
  if(n<64 || n>192 || q.Width()!=n || bits<64 || bits>512 ||
     El::gmp::Precision()!=512) return false;
  Columns cols(q.Grid());
  const bool direct=sdpx_q::current && &sdpx_q::current->target==&q &&
                    sdpx_q::current->rows && bits==512;
  if(direct)
    {
      cols.Resize(n,n);
      El::Zero(cols);
      const auto &rows=*sdpx_q::current->rows;
      if(rows.ColAlign()!=cols.RowAlign() || rows.LocalHeight()!=cols.LocalWidth())
        throw std::logic_error("incompatible local Q transpose");
    }
  else El::Transpose(q,cols);
  const auto comm=cols.DistComm();
  const I width=cols.LocalWidth();
  M a(n,width);
  std::vector<F> v(n);
  std::vector<El::byte> wire(size_t(n)*v[0].SerializedSize());
  if(upper) upper->Resize(n,n);
  for(I j=0;j<width;++j)
    for(I i=cols.GlobalCol(j);i<n;++i)
      {
        auto &x=a(i,j).gmp_float;
        if(bits!=512) x.set_prec(bits);
        x=direct ? sdpx_q::current->rows->LockedMatrix()(j,i).gmp_float :
                   cols.LockedMatrix()(i,j).gmp_float;
      }
  mpf_class inv(0,bits),tmp(0,bits);
  I next=0;
  for(I k=0;k<n;++k)
    {
      const int owner=(k+cols.RowAlign())%comm.Size();
      if(comm.Rank()==owner)
        {
          auto d=a(k,next).gmp_float.get_mpf_t();
          if(mpf_sgn(d)<=0) v[k]=0;
          else
            {
              mpf_sqrt(d,d);
              v[k].gmp_float=a(k,next).gmp_float;
              mpf_ui_div(inv.get_mpf_t(),1,d);
              for(I i=k+1;i<n;++i)
                {
                  mpf_mul(tmp.get_mpf_t(),inv.get_mpf_t(),a(i,next).gmp_float.get_mpf_t());
                  v[i].gmp_float=tmp;
                }
            }
          auto p=wire.data();
          for(I i=k;i<n;++i) p=v[i].Serialize(p);
        }
      MPI_Bcast(wire.data(),(n-k)*v[0].SerializedSize(),MPI_BYTE,owner,comm.comm);
      if(comm.Rank()!=owner)
        {
          auto p=wire.data();
          for(I i=k;i<n;++i) p=v[i].Deserialize(p);
        }
      if(v[k]<=F(0))
        {
          if(direct) q=*sdpx_q::current->rows;
          return false;
        }
      if(upper) for(I i=k;i<n;++i) (*upper)(k,i)=v[i];
      for(I j=next;j<width;++j)
        {
          const auto col=cols.GlobalCol(j);
          cols.Matrix()(k,j)=v[col];
          if(col==k) continue;
          for(I i=col;i<n;++i)
            {
              auto dst=a(i,j).gmp_float.get_mpf_t();
              mpf_mul(tmp.get_mpf_t(),v[i].gmp_float.get_mpf_t(),v[col].gmp_float.get_mpf_t());
              mpf_sub(dst,dst,tmp.get_mpf_t());
            }
        }
      if(comm.Rank()==owner) ++next;
    }
  q=cols;
  return true;
}

// Keep the original Q untouched until the distributed factor succeeds.
inline bool factor_or_blocked(D &q,M *upper)
{
  if(sdpx_tune::qstream && factor(q,upper,512))
    {
      if(!q.DistComm().Rank())
        {
          ++counts.solves;
          ++sdpx_tune::hits[sdpx_tune::streamed];
        }
      return true;
    }
  return try_chol(q,upper);
}
}
