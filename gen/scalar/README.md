# Scalar generator image

Build in an empty working directory on Linux x86-64 with Apptainer, Python 3 and squashfs-tools. This repository includes the assembly script. Supply the matching base image and two executables separately. Use the sparse variant with the optional convolution enabled. Both executables must come from the reviewed pair. Their digests and the exact base SIF digest are pinned in [build_image.sh](build_image.sh). The build stops on a different digest. A different toolchain or a different gen5 build requires a new validation before updating this pin.

```sh
bash gen/scalar/build_image.sh "$BASE_SIF" "$SCALAR_BLOCKS" "$GEN5" "$NEW_DIRECTORY"
(cd "$NEW_DIRECTORY" && sha256sum -c bootlab-scalar.sif.sha256)
```

The output is a new `bootlab-scalar.sif`. It replaces both scalar executables together, checks them inside the final SIF, and keeps the existing generator wrapper and solver paths. Running an ordinary scalar card uses the pair inside the image. No extra bind mounts are needed.

Set `image` in the new installation's `bootlab.toml` to the absolute SIF path. If the selected site defines `sif`, that setting takes precedence. Keep the old installation and image for rollback. Run `bootlab regress` in an isolated runs directory before switching a deployment. Do not resume an old run under a different image. Tests cover the single-node scalar path only. Built-in and distributed generators have separate acceptance requirements.
