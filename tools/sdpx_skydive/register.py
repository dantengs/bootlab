"""Create or check a dedicated BootLab single-mu site for the SDPX switches.

Keep a separate run directory for each mode. New runs bind the solver
digest and its numerical switches to the checkpoint.
"""
import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import shutil
import tomllib

if __package__:
    from .experiments import site_switches
else:
    from experiments import site_switches


KEYS = ("BOOTLAB_SDPX_STEP", "BOOTLAB_SDPX_DOT", "BOOTLAB_SDPX_IFMA",
        "BOOTLAB_SCHUR_Q", "BOOTLAB_SCHUR_TRSM", "BOOTLAB_SCHUR_CHOL",
        "BOOTLAB_PC_MPI", "BOOTLAB_PC_IFMA",
        "BOOTLAB_STEP_REFINE", "BOOTLAB_PAIR_IFMA", "BOOTLAB_X_IFMA")
MODES = {"off": "00000000", "step": "10000000", "dot": "01000000", "both": "11000000",
         "ifma": "11100000", "q": "11110000", "trsm": "11101000", "schur": "11111000",
         "chol": "11100100", "full": "11111100", "pcscalar": "11111110", "pc": "11111111",
         "refine": "11111111100", "pair": "11111111110", "xy": "11111111111", "next": "11111111111",
         "wide": "11111111111", "window": "11111111111"}
TUNING = tuple(site_switches("off"))
RECEIPT = "sdpx-skydive.json"


def switches(mode, has_ifma=False, has_q=False, has_trsm=False, has_chol=False,
             has_pc_mpi=False, has_pc_ifma=False, has_refine=False,
             has_pair_ifma=False, has_x_ifma=False, tuning=()):
    # Receipts with fewer keys remain valid. Explicitly disable every
    # supported switch that is not enabled in the selected mode.
    flags = {}
    supported = (True, True, has_ifma, has_q, has_trsm, has_chol, has_pc_mpi, has_pc_ifma,
                 has_refine, has_pair_ifma, has_x_ifma)
    bits = MODES[mode].ljust(len(KEYS), "0")
    for key, bit, available in zip(KEYS, bits, supported, strict=True):
        if available:
            flags[key] = bit
        elif bit == "1":
            label = "BOOTLAB_SDPX_IFMA batches=" if key == "BOOTLAB_SDPX_IFMA" else key
            raise ValueError(f"{mode} requires a build with {label}")
    values = site_switches(mode)
    required = set(values)
    if mode == "next":
        required -= {"BOOTLAB_OPT_QWIDE", "BOOTLAB_OPT_QWINDOW"}
    if mode in ("next", "wide", "window") and required - set(tuning):
        raise ValueError(f"{mode} requires a build with " + ", ".join(sorted(required - set(tuning))))
    flags.update({key: values[key] for key in tuning})
    return flags


def check_build(config, binary, sha256):
    if any("dynamical_sdp" in gen for gen in config.get("generators", {}).values()):
        raise ValueError("a generator overrides dynamical_sdp")
    if (not binary.is_absolute() or ".." in binary.parts or not binary.name.endswith("_3.0sky")
            or any(c.isspace() for c in str(binary))):
        raise ValueError("expected an absolute _3.0sky path without whitespace")
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError(f"missing or non-executable solver: {binary}")
    if not any(Path(b) in binary.parents and Path(b).resolve() in binary.resolve().parents
               for b in config["binds"]):
        raise ValueError("the executable must be under a shared site bind at the same path")
    with binary.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError("solver SHA-256 does not match the reviewed build")
        stream.seek(0)
        if stream.read(4) != b"\x7fELF":
            raise ValueError("expected an ELF executable")
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as image:
            if any(image.find(label) < 0 for label in (b"BOOTLAB_SDPX_STEP calls=", b"BOOTLAB_SDPX_DOT hits=")):
                raise ValueError("expected a build with both SDPX diagnostics")
            if (config.get("generators", {}).get("sdpx-o2", {}).get("transport") == "memory"
                    and image.find(b"BootLab memory panel is unavailable") < 0):
                raise ValueError("memory transport requires a solver built with the SDPX panel reader")
            if (config.get("generators", {}).get("sdpx-o2", {}).get("execution", "process") != "process"
                    and image.find(b"BootLab session unavailable") < 0):
                raise ValueError("resident execution requires the BootLab session solver")
            # Check individual getenv names for partially enabled builds.
            return (image.find(b"BOOTLAB_SDPX_IFMA batches=") >= 0,
                    *(image.find(key.encode()+b"\0") >= 0 for key in KEYS[3:]),
                    tuple(k for k in TUNING if image.find(k.encode()+b"\0") >= 0))


def create(site, dest, mode, sha256, binary):
    site = site.resolve(strict=True)
    if dest.is_symlink() or dest.exists() or dest.resolve().is_relative_to(site):
        raise ValueError("use a new directory outside the source site")
    source = (site / "site.toml").read_text(encoding="utf-8")
    config = tomllib.loads(source)
    flags = switches(mode, *check_build(config, binary, sha256))
    env = config.get("env", {})
    reserved = set(KEYS + TUNING) | {"BOOTLAB_SCHUR_VERIFY", "BOOTLAB_PC_VERIFY", "BOOTLAB_XY_VERIFY"}
    if ("dynamical_sdp_sha256" in config or any(
            key.removeprefix("APPTAINERENV_").removeprefix("SINGULARITYENV_") in reserved
            for key in env)):
        raise ValueError("use a base site without a solver pin or SDPX switches")

    # Keep comments, site-specific tables and relative setup/bench paths.
    changes = dict(dynamical_sdp=str(binary), dynamical_sdp_sha256=sha256)
    pin = "\n".join(f"{k} = {json.dumps(v)}" for k, v in changes.items())
    text, count = re.subn(r"(?m)^[ \t]*dynamical_sdp[ \t]*=.*$", lambda m: pin, source)
    lines = "".join(f'\n{k} = "{v}"' for k, v in flags.items())
    if "env" in config:
        text = re.sub(r"(?m)^[ \t]*\[env\][ \t]*(?:#.*)?$", lambda m: m[0] + lines, text)
    else:
        text += "\n[env]" + lines + "\n"
    if count != 1 or tomllib.loads(text) != {**config, **changes, "env": {**env, **flags}}:
        raise ValueError("expected top-level dynamical_sdp and a standard [env] table")
    info = dict(source=str(site), mode=mode, switches=flags, program=str(binary), sha256=sha256,
                config_sha256=hashlib.sha256(text.encode()).hexdigest())
    # copytree makes the destination exclusively. Never follow an inherited
    # site.toml or receipt symlink on write. Publish site.toml last.
    shutil.copytree(site, dest, symlinks=True,
                    ignore=lambda directory, names: {"site.toml", RECEIPT} if Path(directory) == site else set())
    with (dest / RECEIPT).open("x", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
        f.write("\n")
    with (dest / "site.toml").open("xb") as f:
        f.write(text.encode())


def verify(site, mode, sha256, binary):
    raw = (site / "site.toml").read_bytes()
    config = tomllib.loads(raw.decode())
    info = json.loads((site / RECEIPT).read_bytes())
    flags = switches(mode, *check_build(config, binary, sha256))
    if (info["mode"] != mode or info["switches"] != flags or info["program"] != str(binary)
            or info["sha256"] != sha256 or info["config_sha256"] != hashlib.sha256(raw).hexdigest()
            or config["dynamical_sdp"] != str(binary) or config["dynamical_sdp_sha256"] != sha256
            or {k: config["env"][k] for k in KEYS + TUNING if k in config["env"]} != flags):
        raise ValueError("site, mode or executable differs from the requested registration")
    return info


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    for action in ("create", "verify"):
        sub = commands.add_parser(action)
        if action == "create":
            sub.add_argument("source", type=Path)
        sub.add_argument("site", type=Path)
        sub.add_argument("--mode", choices=MODES, required=True)
        sub.add_argument("--sha256", required=True)
        sub.add_argument("--binary", type=Path, required=True, help="absolute path to the reviewed _3.0sky executable")
    args = cli.parse_args()
    try:
        if args.action == "create":
            create(args.source, args.site, args.mode, args.sha256, args.binary)
        info = verify(args.site, args.mode, args.sha256, args.binary)
    except (OSError, ValueError, KeyError) as exc:
        cli.error(str(exc))
    print(json.dumps({"site": str(args.site), **info}, indent=2))


if __name__ == "__main__":
    main()
