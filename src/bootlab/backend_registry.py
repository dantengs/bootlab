"""The solver backends shipped with BootLab."""
from . import inputs
from .solver_backends import SdpbCpuBackend
from .dual_mu_backend import DualMuBackend
from .solver_modes import DualMu, mode_settings, option_errors, preflight_program


def _cpu(run, capabilities):
    return SdpbCpuBackend(run.site, run.node, run.dynamical_sdp, capabilities)


def _dual_mu(run, capabilities):
    mode = DualMu.configured(run.opts)
    if mode is None:
        raise ValueError("the dual_mu backend requires [skydive] dual_mu = true")
    return DualMuBackend(_cpu(run, capabilities), mode)


def _replay(run, capabilities, *, replay_case, from_receipt=False):
    from .replay_backend import ReplayBackend
    from .skydive_journal import solve_inputs
    mode = DualMu.configured(run.opts)
    replay = ReplayBackend(replay_case, capabilities, from_receipt=from_receipt, disk_cache=bool(mode and mode.cache_root))
    if "dual_mu_kernel" in run._bound_kernel:
        replay.expected_kernel = run._bound_kernel
        replay.legacy_inputs = solve_inputs(run.p, legacy=True)
    return DualMuBackend(replay, mode) if mode else replay


_FACTORIES = {"cpu": _cpu, "dual_mu": _dual_mu, "replay": _replay}


def bind_backend(run, backend, options):
    # A Python caller may have edited the parsed card before constructing Run.
    errors = option_errors(run.p.run, builtin=run.p.builtin)
    if not errors:
        errors = inputs.skydive_mode_errors(run.p)
    if not errors and run.p.run["skydive"].get("sparse_perturbations") and run.node.multi:
        errors.append("sparse_perturbations requires one node")
    if errors:
        raise ValueError(", ".join(errors))
    if backend is not None and not isinstance(backend, str):
        if options:
            raise TypeError("backend options require a named solver backend")
        if (backend.capabilities.mode == "dual_mu") != bool(run.opts.get("dual_mu")):
            raise ValueError("backend capabilities disagree with [skydive] dual_mu")
        sparse = getattr(backend.capabilities, "sparse_perturbations", False) is True
        if sparse != bool(run.opts.get("sparse_perturbations")):
            raise ValueError("backend capabilities disagree with [skydive] sparse_perturbations")
        if (run.opts.get("dual_mu")
                and getattr(backend.capabilities, "dual_mu_profile", None) != mode_settings(run.opts).dual_mu_profile):
            raise ValueError("backend capabilities disagree with [skydive] dual_mu_profile")
        if run._bound_kernel or getattr(run.site, "dynamical_sdp_sha256", None):
            # Capabilities alone do not attest to what an injected solver actually runs.
            # Rebuild a matching stock backend via the same preflight as the named path.
            mode = DualMu.configured(run.opts)
            cpu = backend.solver if type(backend) is DualMuBackend else backend
            if (type(cpu) is not SdpbCpuBackend or cpu.site is not run.site or cpu.node is not run.node
                    or (mode is not None and (type(backend) is not DualMuBackend or mode != backend.mode))
                    or cpu.program != preflight_program(run.p, run.site)):
                raise ValueError("pinned runs require the registered solver backend and program")
            backend = "cpu"
        else:
            run.backend = backend
            return
    name = "cpu" if backend is None else backend
    if name == "cpu" and run.opts.get("dual_mu"):
        name = "dual_mu"
    run._backend_factory = backend_factory(name)
    run._backend_options = options
    if name != "replay":
        run.dynamical_sdp = preflight_program(run.p, run.site) or run.dynamical_sdp
        run.pinned_dual_mu = (name == "dual_mu" or "freezeOnNegative" in run.p.run.get("dynamical", {})
                              or bool(run.opts.get("sparse_perturbations")))
    if name == "dual_mu":
        if not run.opts.get("dual_mu"):
            raise ValueError("the dual_mu backend requires [skydive] dual_mu = true")
        mode = DualMu.configured(run.opts)
        if mode.cache_root and run.node.multi:
            root = (run.dir / mode.cache_root).resolve()
            if not root.is_relative_to(run.dir.resolve()):
                raise ValueError("multi-node dual_mu_cache_dir must be under the shared run directory")


def backend_factory(name):
    try:
        return _FACTORIES[name]
    except KeyError:
        raise ValueError(f"unknown solver backend {name!r}; choose from {', '.join(_FACTORIES)}") from None
