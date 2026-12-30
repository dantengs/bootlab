#!/usr/bin/env bash
# Build the general PMP adapter without changing the SDPX checkout.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "${1:?expected an SDPX.rs checkout}" && pwd)
dest=${2:?expected a new absolute output path}
bits=${3:-512}
[[ $bits =~ ^[1-9][0-9]{2,4}$ ]] && (( bits >= 128 && bits <= 2048 && bits % 64 == 0 )) || {
    echo "Use 128 to 2048 bits in multiples of 64." >&2
    exit 1
}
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
sed "s/^type T = MpFloat<8>;/type T = MpFloat<$((bits/64))>;/" \
    "$here/bootlab_model.rs" > crates/solver/examples/bootlab_model.rs
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$work/target}" CARGO_INCREMENTAL=0
cargo build --release --locked --offline -p sdpx-solver --example bootlab_model
# Exclusive creation avoids replacing a previous registration.
python3 - "$CARGO_TARGET_DIR/release/examples/bootlab_model" "$dest" <<'PY'
from pathlib import Path
import hashlib, shutil, sys
source, dest = map(Path, sys.argv[1:])
with source.open("rb") as src, dest.open("xb") as out:
    shutil.copyfileobj(src, out)
dest.chmod(0o755)
with dest.open("rb") as stream:
    print(hashlib.file_digest(stream, "sha256").hexdigest(), dest)
PY
