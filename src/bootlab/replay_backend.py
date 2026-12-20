"""Replay one recorded Skydive call against its expected request, without a solver process."""
import hashlib
import json
import shlex
import shutil
from dataclasses import fields, replace
from pathlib import Path

from . import execute
from .builtin import solver_options_from
from .solver_backends import launch_dynamical, read_result
from .solver_contract import Capabilities, SolveRequest, SolveResult
from .solver_modes import MODE_OPTIONS


def _check_mode_options(case, argv, start, dimension, stop):
    """Check the full command before parsing slices into dictionaries that collapse duplicates."""
    seen = set()
    headers = {"sdpDir", "newSdpDirs", "outDir", "checkpointDir"}
    tail = {"dualityGapUpperLimit", "totalIterationCount", "boundingBoxMax", "boundingBoxMin",
            "findBoundaryDirection", "useExactHessian", "prevExternalStep", "prevGradientBFGS", "prevHessianBFGS"}
    managed = MODE_OPTIONS | headers | tail | {"numExternalParams", "paramFile"}
    # A native solver flag must not legitimize a shortened driver option.
    solver_keys = {x[2:] for x in argv[start:dimension] if x.startswith("--") and "=" not in x
                   and not any(key.startswith(x[2:]) for key in managed)}
    solver_keys.add("centeringRThreshold")
    managed |= solver_keys
    for i, arg in enumerate(argv):
        if not arg.startswith("--") or arg == "--":
            continue
        name = arg[2:].partition("=")[0]
        # Boost accepts prefixes and --name=value. The driver always writes --name value.
        if not any(option.startswith(name) for option in managed):
            if i >= stop or name in seen:
                raise ValueError(f"{case}: duplicate or misplaced {name}")
            if start <= i < stop:
                seen.add(name)
            continue
        valid = ((name in headers and i < start) or (name in tail and i >= stop)
                 or (name == "numExternalParams" and i == dimension)
                 or (name in solver_keys and start <= i < dimension)
                 or (name in MODE_OPTIONS and dimension + 2 <= i < stop))
        if (not valid or arg != "--" + name or name in seen or i + 1 >= len(argv)
                or not argv[i + 1] or argv[i + 1].startswith("--")):
            raise ValueError(f"{case}: duplicate or misplaced {name}, or invalid option syntax")
        seen.add(name)


def recorded_request(case: Path, *, call=None) -> SolveRequest:
    """Read an archived single-node mpirun call, its ordered SDP list and its v1 call state."""
    if call is None:
        call = json.loads((case / "solve.json").read_text())["call"]
    argv = shlex.split((case / "dynamical_sdp.cmd").read_text())
    start = argv.index("--checkpointDir") + 2
    dimension = argv.index("--numExternalParams")
    stop = argv.index("--dualityGapUpperLimit")
    _check_mode_options(case, argv, start, dimension, stop)
    solver = solver_options_from(argv[start:dimension])
    solver["precision"] = int(solver["precision"])
    dynamical = solver_options_from(argv[dimension + 2:stop])
    names = (case / "new_sdp_dirs.nsv").read_bytes().decode().split("\0")
    if len(names) != len(call["coords"]) + 1 or names[-1] or not all(names[:-1]):
        raise ValueError(f"{case}: expected one NUL-terminated SDP path per coordinate")

    def value(option):
        return argv[argv.index(option) + 1]

    request = SolveRequest.from_skydive(
        coords=call["coords"], x=dict(zip(call["coords"], call["x"], strict=True)),
        center=Path(value("--sdpDir")), neighbors=[Path(name) for name in names[:-1]],
        out_dir=Path(value("--outDir")), checkpoint=Path(value("--checkpointDir")), log=case / "dynamical_sdp",
        procs=int(value("-np")), solver=solver, dynamical=dynamical, state=call["state"])
    request.step = call["step"]
    request.inputs = call.get("inputs")
    for key, value_in_argv in (("precision", request.precision), ("gap_threshold", request.gap_threshold),
                               ("gap_upper_limit", value("--dualityGapUpperLimit")),
                               ("total_iterations", int(value("--totalIterationCount")))):
        if key in call["state"] and call["state"][key] != value_in_argv:
            raise ValueError(f"{case}: receipt differs from command in {key}")
    if "run" in call and Path(call["run"]) != request.checkpoint.parent:
        raise ValueError(f"{case}: receipt differs from command in run")
    return request


class ReplayBackend:
    def __init__(self, case: Path | list[Path] | tuple[Path, ...], capabilities: Capabilities, *,
                 from_receipt=False, disk_cache=False):
        """A single case is reusable. A sequence supplies one case per successful replay.

        from_receipt selects the kept solve.json when the original step matrices are unavailable.
        """
        self._cases = None if isinstance(case, (str, Path)) else map(Path, case)
        self.case = Path(case) if self._cases is None else next(self._cases, None)
        self.capabilities = replace(capabilities, uses_binary_checkpoint=False, replay=True)
        self.from_receipt = from_receipt
        self.disk_cache = disk_cache
        self.expected_kernel = {}
        self.legacy_inputs = None

    def solve(self, request: SolveRequest) -> SolveResult:
        if self.case is None:
            raise ValueError("no recorded calls left for replay")
        receipt = (self.case / "solve.json").read_bytes()
        saved = json.loads(receipt)
        call = saved["call"]
        recorded = recorded_request(self.case, call=call)
        recorded_pin = {k: call["state"][k] for k in self.expected_kernel if k in call["state"]}
        if recorded_pin and recorded_pin != self.expected_kernel:
            raise ValueError(f"{self.case}: replay kernel identity differs")
        if "dualSeedDirectory" in request.dynamical:
            # Replay the journal decision and launch flags, never open a live low iterate.
            if not recorded.dynamical.get("dualSeedDirectory"):
                raise ValueError(f"{self.case}: missing recorded dualSeedDirectory")
            recorded.dynamical["dualSeedDirectory"] = request.dynamical["dualSeedDirectory"]
        if self.disk_cache and request.step != "efm" and "dualCacheLowGap" in request.dynamical:
            # A per-call directory is deliberately unique. Never open it during replay.
            cache = recorded.dynamical
            if not cache.get("dualCacheDirectory"):
                raise ValueError(f"{self.case}: missing recorded dualCacheDirectory")
            expected_previous = next(k for k in ("dualMuProfile", "dualBetaMode", "stableDualCentering",
                                                  "dualCacheLowGap") if k in request.dynamical)
            order = list(cache)
            if expected_previous not in order or order.index("dualCacheDirectory") != order.index(expected_previous) + 1:
                raise ValueError(f"{self.case}: misplaced dualCacheDirectory")
            del cache["dualCacheDirectory"]

        def relocate(path):
            return request.out_dir.parent / path.relative_to(recorded.out_dir.parent)

        expected_call = replace(recorded, out_dir=relocate(recorded.out_dir), center=relocate(recorded.center),
                                neighbors=tuple(relocate(p) for p in recorded.neighbors), checkpoint=request.checkpoint,
                                log=request.log, read_stderr=request.read_stderr)
        dyn = launch_dynamical(request, self.capabilities)
        for field in fields(request):
            name = field.name
            if name == "inputs" and "inputs" not in call:
                continue  # reconstructed fixtures: always marked as replay, never certified
            if (name == "inputs" and not recorded_pin and self.legacy_inputs is not None
                    and recorded.inputs == self.legacy_inputs):
                continue  # legacy digest matches only for offline replay, never live recovery
            actual = dyn if name == "dynamical" else getattr(request, name)
            expected = getattr(expected_call, name)
            if name in ("solver", "dynamical"):
                # A recorded argv represents bools and integers as strings, in insertion order.
                actual = [(k, execute.flag(v)) for k, v in actual.items()]
                expected = [(k, execute.flag(v)) for k, v in expected.items()]
            if actual != expected:
                raise ValueError(f"{self.case}: replay request differs in {name}")

        launch = json.loads((self.case / "call.json").read_text())
        if launch.get("step", recorded.step) != recorded.step:
            raise ValueError(f"{self.case}: inconsistent replay step")
        code = launch.get("exit_code")
        if type(code) is not int:
            raise ValueError(f"{self.case}: replay requires an integer solver exit code")
        out = self.case / "out"
        log = self.case / "dynamical_sdp"
        if self.from_receipt and code == 0:
            for summary in ("out.txt", "skydiving_out.txt"):
                if not (out / summary).is_file():
                    raise FileNotFoundError(out / summary)
        result = read_result(request, out, log, code, saved_dive=saved.get("dive"), from_receipt=self.from_receipt)
        result.replay = {key: call[key] for key in ("run", "record", "step", "previous", "source", "inputs") if key in call}
        if self.expected_kernel and not recorded_pin:
            result.replay["kernel_identity"] = "unverified"
        result.replay.update(case=str(self.case.resolve()), job=launch.get("job"), from_receipt=self.from_receipt,
                             receipt_sha256=hashlib.sha256(receipt).hexdigest(), inputs_verified="inputs" in call,
                             record_sha256=saved.get("record_sha256"), generation=saved.get("generation"))

        for source in out.glob("*"):
            if source.is_file():
                self._copy(source, request.out_dir / source.name)
        for suffix in (".out", ".err"):
            source = log.with_suffix(suffix)
            if source.is_file():
                self._copy(source, request.log.with_suffix(suffix))
        if self._cases is not None:
            self.case = next(self._cases, None)
        return result

    def _copy(self, source: Path, target: Path):
        target = target.resolve()
        if target == source.resolve():
            return
        if target.is_relative_to(self.case.resolve()):
            raise ValueError(f"{target}: replay output would overwrite the recording")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
