#include "fast_step.hxx"
#include "step_congruence.hxx"
#include <iostream>

using namespace bootlab_sdpx_step;

namespace
{
void check(bool ok,const char *msg)
{
  if(!El::mpi::AllReduce(int(ok),El::mpi::MIN,El::mpi::COMM_WORLD))
    throw std::runtime_error(msg);
}

Real full(Matrix &b)
{
  El::DistMatrix<Real,El::VR,El::STAR> w(b.Grid());
  El::HermitianEigCtrl<Real> ctrl;
  ctrl.tridiagEigCtrl.dcCtrl.cutoff=b.Height()/2+1;
  ctrl.tridiagEigCtrl.dcCtrl.secularCtrl.maxIterations=16384;
  El::HermitianEig(El::LOWER,b,w,ctrl);
  return El::Min(w);
}

void cases(const El::Grid &g)
{
  Block_Diagonal_Matrix a({}, {}, 0, g);
  const Real cap("-0.7"),one(1);
  auto diag=[&](int n,const Real &v) -> Matrix &{
    a.add_block(n,g);
    Matrix &b=a.blocks.back();
    El::Zero(b);
    El::ShiftDiagonal(b,v);
    return b;
  };
  auto test=[&](const Real &expect,const char *msg,const char *tol="1e-124") {
    const Real got=minimum(a,full,&cap);
    if(!El::mpi::Rank()) std::cout<<msg<<" relative_error="<<(got-expect)/El::Abs(expect)<<std::endl;
    check(El::Abs(got-expect)<=Real(tol)*El::Abs(expect),msg);
    a.blocks.clear();
  };
  const Real zero(0);
  diag(1,Real(1));
  check(minimum(a,full,&zero)==one,"gamma zero must not clip a positive minimum");
  a.blocks.clear();
  diag(1,Real(1));
  diag(7,Real(0));
  diag(0,Real(0));
  test(cap,"cap and empty block");
  const Real tiny("1e-60");
  diag(15,cap-tiny);
  diag(18,cap+tiny);
  test(cap-tiny,"below cap");
  diag(6,-one);
  diag(13,-one-tiny);
  diag(4,-one+Real("1e-9"));
  test(-one-tiny,"clustered minima and tight screen");
  for(int shift:{0,1600})
    {
      Real u(1);
      u.gmp_float<<=shift;
      auto &b=diag(32,u*Real(3));
      b.Set(5,2,u*Real(5));
      b.Set(2,5,Real("1e1000"));
      diag(29,-u);
      test(-u*Real(2),"lower triangle and scaling");
    }
  auto &cancel=diag(2,Real("1e60"));
  cancel.Set(1,0,Real("1e60")+Real(2));
  // This input loses 60 digits even in the reference eigensolver.
  // Check that the full spectrum is actually used and require 85 of
  // the ~94 remaining digits against the analytic eigenvalue.
  int before=work.native;
  test(Real(-2),"cancellation requires full spectrum","1e-85");
  check(El::mpi::AllReduce(work.native-before,El::mpi::SUM,El::mpi::COMM_WORLD)==1,
        "expected native fallback");
  diag(49,Real(-5));
  test(Real(-5),"unsupported dimensions");
  // Misleading estimate must never authorize the second eigenmode.
  Local wrong;
  El::Identity(wrong,4,4);
  wrong(0,0)=-2;
  Real result;
  bool cleared=false;
  check(!spectral::smallest_bounded(wrong,Real(2),one,nullptr,result,cleared),
        "overoptimistic shift");
  Matrix l(25,25,g),d(25,25,g);
  El::Zero(l); El::Zero(d);
  // d = L diag(1,...,25) L^T, L lower bidiagonal with diagonal 2.
  for(int i=0;i<25;++i)
    {
      l.Set(i,i,Real(2));
      d.Set(i,i,Real(4*(i+1)+i));
      if(i)
        {
          l.Set(i,i-1,one);
          d.Set(i,i-1,Real(2*i));
          d.Set(i-1,i,Real(2*i));
        }
    }
  check(transform(l,d),"transform dispatch");
  bool ok=true;
  for(int j=0;j<d.LocalWidth();++j)
    for(int i=0;i<d.LocalHeight();++i)
      ok=ok && d.GetLocal(i,j)==Real(d.GlobalRow(i)==d.GlobalCol(j) ? d.GlobalRow(i)+1 : 0);
  check(ok,"analytic congruence");
}
}

int main(int argc,char **argv)
{
  El::Environment env(argc,argv);
  El::gmp::SetPrecision(512);
  refine=verify=true;
  cases(El::Grid(El::mpi::COMM_WORLD));
  check(El::mpi::AllReduce(work.accepted,El::mpi::SUM,El::mpi::COMM_WORLD)>0 &&
        El::mpi::AllReduce(work.native,El::mpi::SUM,El::mpi::COMM_WORLD)>=3,"dispatch paths");
  report();
  report_transforms();
  if(!El::mpi::Rank()) std::cout<<"step_refine checks passed\n";
}
