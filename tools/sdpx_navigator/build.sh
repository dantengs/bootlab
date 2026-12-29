#!/usr/bin/env bash
# Build a separate O(2) executable from a Git object, without modifying the checkout.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "${1:?expected an SDPX.rs checkout}" && pwd)
dest=${2:?expected a new absolute output path}
base=7dc05f9fb4f3cd1e95ac3a685a994fe6be40b563
[[ "$dest" = /* && ! -e "$dest" && ! -L "$dest" && -d $(dirname "$dest") ]] || {
    echo "Choose an unused absolute path under an existing directory." >&2
    exit 1
}
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
git -C "$repo" archive "$base" | tar -xf - -C "$work"
cd "$work"
cmp LICENSE "$here/LICENSE-SDPX"
cmp NOTICE "$here/NOTICE-SDPX"
git init -q
git apply --whitespace=error "$here/o2.patch"
git apply --whitespace=error "$here/stream.patch"
cp "$here/skydive.rs" benchmarks/pmp_ising3d/ising3d_navigator_rs/src/
export CARGO_TARGET_DIR="$work/target" CARGO_INCREMENTAL=0
cargo build --release --locked --offline -p ising3d_navigator
# Exclusive creation avoids replacing a previous registration.
python3 - "target/release/ising3d_navigator" "$dest" <<'PY'
from pathlib import Path
import hashlib, shutil, sys
source, dest = map(Path, sys.argv[1:])
with source.open("rb") as src, dest.open("xb") as out:
    shutil.copyfileobj(src, out)
dest.chmod(0o755)
with dest.open("rb") as stream:
    print(hashlib.file_digest(stream, "sha256").hexdigest(), dest)
PY
