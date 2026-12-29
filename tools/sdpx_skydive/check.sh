#!/usr/bin/env bash
# Compile or run the MPI kernel checks. Use one working directory for both.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
action=${1:?choose build or run}
root=$(cd "${2:?expected the patched SDPB checkout}" && pwd)
shift 2
python3 "$here/install.py" --check "$root"
if (( $# == 0 )); then
  set -- exact_dot fast_step ifma_dot schur_q schur_trsm schur_chol pc_local pc_solve step_refine pairings xsolve
fi
for name in "$@"; do
  [[ $name =~ ^[a-z_]+$ && -f "$here/${name}_test.cxx" ]]
  case $action in
    build)
      : "${PREFIX:?set PREFIX to the solver dependency prefix}"
      "${MPICXX:-mpicxx}" -O3 -std=c++17 -DOMPI_SKIP_MPICXX -I"$root/src" -I"$PREFIX/include" \
        "$here/${name}_test.cxx" -L"$PREFIX/lib" -L"$PREFIX/lib64" -lEl -lgmpxx -lgmp -lmpfr -o "${name}_test"
      ;;
    run)
      export BOOTLAB_SDPX_DOT=1 BOOTLAB_SDPX_STEP=1 BOOTLAB_SDPX_IFMA=1
      if [[ $name == exact_dot || $name == fast_step ]]; then export BOOTLAB_SDPX_IFMA=0; fi
      export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
      for ranks in ${RANKS:-1 4}; do
        echo "$name ranks=$ranks"
        "${MPIEXEC:-mpirun}" -n "$ranks" "$PWD/${name}_test"
      done
      ;;
    *) echo 'Choose build or run.' >&2; exit 1 ;;
  esac
done
