"""Compatibility checks for the external solver used by the dual-mu backend."""
import hashlib
import os
import re
import subprocess
from pathlib import Path

REVISION = "ca0ff57a9da1d3ca8ff6d1c8755dd77718f1221a"
SHA256 = "2b3feacdcc80cdbabf9e23653c47850ae6a89909d1e58adbdf0de529e52071f0"
BETA_REVISION = "b467c396a85542d6ffd96b1f29c92371c78bb154"
BETA_SHA256 = "93b8571abbc49c52010c734be90d788f1ed09f3fe98543e2cdad2f7cd1708e62"
OPTIMIZED_REVISION = "0e930333eca59e316e8c4c2d7019d43db2ea0501"
OPTIMIZED_SHA256 = "a7f14d816f6fbb3803f6c7024c526b424a700b9af746bccbb0e26f1c2ce1f488"
SPARSE_REVISION = "8fc440ad90491b26dc188ad2524e1863b86c6fa3"
SPARSE_SHA256 = "732f935cea17a272b4366679c16c633a4b545d3121422c1b49fbf770c93894a2"
FLAGS = ("dualCacheLowGap", "stableDualCentering", "freezeOnNegative",
         "dualHandoffThreshold", "dualSeedDirectory")


def site_key(beta=False, *, optimized=False, sparse=False):
    if sparse:
        if beta:
            raise SystemExit("sparse perturbations and beta proposals are mutually exclusive")
        return "sparse_solver"
    if optimized:
        if beta:
            raise SystemExit("optimized and beta proposal kernels are mutually exclusive")
        return "dual_mu_optimized_solver"
    return "dual_mu_beta_solver" if beta else "dual_mu_solver"


def pin(beta=False, *, optimized=False, sparse=False):
    if sparse:
        if beta:
            raise SystemExit("sparse perturbations and beta proposals are mutually exclusive")
        return SPARSE_REVISION, SPARSE_SHA256
    if optimized:
        if beta:
            raise SystemExit("optimized and beta proposal kernels are mutually exclusive")
        return OPTIMIZED_REVISION, OPTIMIZED_SHA256
    return (BETA_REVISION, BETA_SHA256) if beta else (REVISION, SHA256)


def check(site, program, beta=False, probe=False, *, optimized=False, sparse=False):
    options = {k: True for k, flag in (("beta", beta), ("optimized", optimized), ("sparse", sparse)) if flag}
    verify_binary(site, program, **options)
    if probe:
        probe_image(site, program, **options)


def verify_binary(site, program, *, beta=False, optimized=False, sparse=False):
    """Safe on a login node. Do not run the solver or open a checkpoint."""
    revision, expected = pin(beta, optimized=optimized, sparse=sparse)
    key = site_key(beta, optimized=optimized, sparse=sparse)
    _verify_file(site, program, key, revision, expected)


def _sdpx_key(key):
    return key.startswith(("BOOTLAB_SDPX_", "BOOTLAB_OPT_", "BOOTLAB_SCHUR_", "BOOTLAB_PC_")) or key in {
        "BOOTLAB_STEP_REFINE", "BOOTLAB_PAIR_IFMA", "BOOTLAB_X_IFMA", "BOOTLAB_XY_VERIFY",
    }


def sdpx_switches(site):
    """Only solver switches belong to the pin. Never record the full site environment."""
    return {k: str(v) for k, v in getattr(site, "env", {}).items() if _sdpx_key(k)}


def _check_switches(site):
    # apply_env sets the unprefixed site values before the launch. A
    # container override could silently select a different solver mode.
    declared = sdpx_switches(site)
    keys = (os.environ.keys() - set(getattr(site, "env_unset", ()))) | getattr(site, "env", {}).keys()
    for key in sorted(keys):
        if _sdpx_key(key) and key not in declared:
            raise ValueError(f"undeclared solver switch {key} in the launch environment")
        for prefix in ("APPTAINERENV_", "SINGULARITYENV_"):
            if key.startswith(prefix) and _sdpx_key(key[len(prefix):]):
                raise ValueError(f"container override of a pinned solver switch: {key}")


def verify_single(site):
    """A dedicated single-mu site pins one shared executable without a generator override."""
    if any("dynamical_sdp" in gen for gen in site.generators.values()):
        raise ValueError("dynamical_sdp_sha256 cannot be combined with a generator override")
    _check_switches(site)
    expected = site.dynamical_sdp_sha256
    if not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError("dynamical_sdp_sha256 requires a lowercase SHA-256 digest")
    try:
        _verify_file(site, site.dynamical_sdp, "dynamical_sdp", "single-mu", expected)
    except SystemExit as exc:
        raise ValueError(f"single-mu SHA-256 check failed: {exc}") from None


def _verify_file(site, program, key, revision, expected):
    if not isinstance(program, str) or not Path(program).is_absolute():
        raise SystemExit(f"{key} must be an absolute path to the pinned {revision[:7]} executable")
    path = Path(program)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise SystemExit(f"{key} is missing or not executable: {path}")
    if not any(path.is_relative_to(b) and path.resolve().is_relative_to(Path(b).resolve()) for b in site.binds):
        raise SystemExit(f"{key} must be in a shared site.binds directory: {path}")
    try:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as exc:
        raise SystemExit(f"cannot read {key} {path}: {exc}") from None
    if digest != expected:
        raise SystemExit(f"{key} {path}: expected {revision} SHA256 {expected}, got {digest}")


def probe_image(site, program, *, beta=False, optimized=False, sparse=False):
    """Probe actual container visibility and dynamic linking before starting a run."""
    revision, expected = pin(beta, optimized=optimized, sparse=sparse)
    required = FLAGS + (("dualBetaMode",) if beta else ("dualMuProfile",) if optimized or sparse else ())
    if sparse:
        required += ("sparsePerturbations",)
    _probe_image(site, program, expected, revision, required)


def probe_single(site):
    _probe_image(site, site.dynamical_sdp, site.dynamical_sdp_sha256, None, ())


def _probe_image(site, program, expected, revision, required):
    from .runtime_process import local_env

    command = ["apptainer", "exec"]
    for b in site.binds:
        command.extend(["--bind", b])
    command.append(site.sif)
    env = local_env()
    for key in getattr(site, "env_unset", ()):
        env.pop(key, None)
    env.update({k: str(v) for k, v in getattr(site, "env", {}).items()})
    env.update(OMPI_MCA_plm="isolated", OMPI_MCA_pml="ob1", OMPI_MCA_btl="vader,self")

    def output(*args):
        try:
            result = subprocess.run(command + list(args), text=True, capture_output=True,
                                    timeout=60, env=env, check=True)
        except (OSError, subprocess.SubprocessError) as exc:
            raise SystemExit(f"solver preflight in {site.sif}: {exc} {getattr(exc, 'stderr', '')}") from None
        return result.stdout

    if output("sha256sum", program).split()[:1] != [expected]:
        raise SystemExit(f"solver SHA256 mismatch inside {site.sif}: {program}")
    switches = sdpx_switches(site) if revision is None else {}
    if switches and output("printenv", *switches).splitlines() != list(switches.values()):
        raise SystemExit(f"SDPX switches changed inside {site.sif}")
    help_text = output(program, "--help")
    if revision is not None and f"SDPB v{revision}" not in help_text.splitlines():
        raise SystemExit(f"solver must report SDPB v{revision} in {site.sif}")
    registered = getattr(site, "beta_scan_solvers", None)
    if isinstance(registered, list) and program in registered:
        required += ("betaRefineSteps", "betaRefineThreshold", "betaScanFloor", "betaPrune")
    missing = [key for key in required if not re.search(r"--" + key + r"\b", help_text)]
    if missing:
        raise SystemExit("solver lacks required flags: " + ", ".join(missing))
