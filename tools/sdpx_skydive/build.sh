#!/usr/bin/env bash
# Build an installed or beta-only SDPB source tree. The caller supplies
# the same MPI, Elemental and FLINT toolchain used with this SDPB version.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "${1:?expected the patched SDPB checkout and an output file}" && pwd)
output=$(realpath -m -- "${2:?expected a new output path ending in _3.0sky}")
shift 2
: "${PREFIX:?set PREFIX to the solver dependency prefix}"
[[ $PREFIX = /* && $output == *_3.0sky && ! -e $output && ! -L $output ]] || {
  echo "Use an absolute PREFIX and a fresh output path ending in _3.0sky." >&2
  exit 1
}
cd "$root"
test "$(git rev-parse HEAD)" = cb3fa24a31987954c18109f755c3259eded296af
variant=()
if [[ ! -f src/diagnostics.hxx ]]; then variant=(--beta-only); fi
python3 "$here/install.py" --check "${variant[@]}" "$root"
export PATH="$PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$PREFIX/lib:$PREFIX/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CPATH="$PREFIX/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$PREFIX/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export CMAKE_PREFIX_PATH="$PREFIX${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
python3 waf configure --elemental-dir="$PREFIX" --flint-dir="$PREFIX" --prefix="$root/install" "$@"
python3 waf build -j"${JOBS:-1}" --targets=dynamical_sdp_RV1B
install -m 755 build/dynamical_sdp_RV1B "$output"
sha256sum "$output"
