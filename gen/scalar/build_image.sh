#!/bin/bash
# Build a new local SIF. Never write into the input image or install a release.
# bash build_image.sh BASE.sif scalar_blocks scalars-3d-exec NEW_DIRECTORY
set -euo pipefail
[[ $# == 4 ]] || { echo "usage: $0 BASE.sif scalar_blocks scalars-3d-exec NEW_DIRECTORY" >&2; exit 2; }
base=$(realpath -e "$1")
blocks=$(realpath -e "$2")
gen=$(realpath -e "$3")
mkdir -- "$4"
cd "$4"
export APPTAINER_TMPDIR="$PWD/tmp"
mkdir tmp
# Only the tested gen5 ABI, runtime libraries and the matching pair are supported.
cat > inputs.sha256 <<EOF
edf3db58a5cdb22f785064aac93422c3fbdd1efcb0132a764443851b34c993e4  $base
095df5b79a4ea3a408dbf6a8306bb7147f945ef79b463fea46ceafd70fdf4514  $blocks
c1df83d03e6f0b9f1dcf859e6f8de7e597325c107b7498559d772aabaa8fc0df  $gen
EOF
sha256sum -c inputs.sha256
apptainer build --sandbox rootfs "$base"
cpp=opt/bt/bin/scalar_blocks
hs=opt/bootlab/gen/scalars-3d-exec
(
    cd rootfs
    sha256sum --check <<EOF
f90e5eda0a972ebc9480efc881db1ae0f1abb9fc12b6322abb6a67263406e8c2  $cpp
47ec23c1c6dae4c9a015a5120e2a2bd51ef7e53219579f2c96096f5b1553a3cb  $hs
EOF
    # Leave the generator wrapper, distributed generator and all solver paths intact.
    dirs=(opt/bt/bin opt/bootlab/gen opt/bootlab)
    mapfile -t modes < <(stat -c %a "${dirs[@]}")
    chmod u+w "${dirs[@]}"
    install -m755 "$blocks" "$cpp"
    install -m755 "$gen" "$hs"
    sha256sum "$cpp" "$hs" > opt/bootlab/MANIFEST-scalar.sha256
    for i in "${!dirs[@]}"; do chmod "${modes[i]}" "${dirs[i]}"; done
)
tail -n 2 inputs.sha256 | cut -c1-64 > expected
cut -c1-64 rootfs/opt/bootlab/MANIFEST-scalar.sha256 | cmp expected -
python3 -I - "$base" <<'PY'
import json
from pathlib import Path
import sys

base, cpp, hs = [line[:64] for line in Path("inputs.sha256").read_text().splitlines()]
path = Path("rootfs/.singularity.d/labels.json")
labels = json.loads(path.read_text())
labels.update({
    "org.bootlab.image": "bootlab-scalar",
    "org.bootlab.base": Path(sys.argv[1]).name,
    "org.bootlab.base.sha256": base,
    "org.bootlab.generator": "/opt/bootlab/bin/generator",
    "org.bootlab.generator.sha256": hs,
    "org.bootlab.scalar_blocks.sha256": cpp,
})
mode = path.stat().st_mode & 0o777
path.chmod(mode | 0o200)
path.write_text(json.dumps(labels, indent=2) + "\n")
path.chmod(mode)
PY
mksquashfs rootfs root.sqfs -noappend -comp gzip -processors "${JOBS:-4}" > squash.log
apptainer build candidate.sif root.sqfs
apptainer exec --cleanenv --pwd / candidate.sif sha256sum --check /opt/bootlab/MANIFEST-scalar.sha256
apptainer exec --cleanenv candidate.sif "/$cpp" --version
mv candidate.sif bootlab-scalar.sif
sha256sum bootlab-scalar.sif | tee bootlab-scalar.sif.sha256
