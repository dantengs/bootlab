"""Fixed O(2) sampled model. Only generation and conversion differ from the usual single-mu Run."""
from contextlib import ExitStack
import json
import sys
import tarfile
import time

from . import execute, inputs, run_identity, sdpx_memory, sdpx_sampled, skydive
from .errors import StepFailed
from .sdpx_o2 import AXES, executable, generator, require, validate_point
from .skydive_journal import save_json


class Problem(inputs.Problem):
    sampled_o2 = True

    @property
    def wide_scalar(self):
        return False  # fixed 512-bit host generator, no scalar block tables


def load(path, run, model, spectrum, objective):
    # These parameters are in the compiled Rust model. Never silently ignore a card edit.
    if run.get("format") != "bootlab-run/1" or any(not isinstance(run.get(k, {}), dict)
            for k in ("skydive", "dynamical", "solver", "resources", "efm")):
        raise SystemExit("expected bootlab-run/1 and Skydive option tables")
    expected = dict(format="bootlab-spectrum/1", default_above_unitarity="0",
                    gap=[dict(channel=c, spins=[0], delta="3") for c in ("S", "V")],
                    isolated=[dict(channel="S", spin=0, delta="Delta_s"),
                              dict(channel="V", spin=0, delta="Delta_phi")])
    if (model != {"format": "sdpx-o2/1", "name": "o2-mixed"} or spectrum != expected or
            objective != dict(format="bootlab-objective/1", kind="navigator") or
            run.get("coords") != {"names": AXES} or run.get("numerics") != {"lambda": 11, "solver_precision": 512}):
        raise SystemExit("sdpx-o2/1 requires the fixed mixed model, spectrum, objective, coordinates and "
                         "numerics in examples/o2-sdpx")
    opts = run.get("skydive", {})
    if ("scan" in run or "feasibility" in run or opts.get("dual_mu") is not False or
            opts.get("mixed_precision") or opts.get("sparse_perturbations") or
            "freezeOnNegative" in run.get("dynamical", {})):
        raise SystemExit("sdpx-o2/1 requires single-mu Skydive at 512 bits with both perturbations")
    if inputs.efm_options(run)["low"] or inputs.efm_options(run)["high"]:
        raise SystemExit("set [efm] low = false and high = false for sampled SDPs")
    p = Problem(path, run, model, spectrum, objective, AXES.copy(), AXES.copy(), list(range(13)), [[0], [0]])
    errors = inputs.check_run_numbers(run, AXES, infinitesimal_min=inputs.WIDE_INFINITESIMAL_MIN)
    errors += inputs.execution_errors(run)
    if not errors:
        errors += inputs.skydive_mode_errors(p)
    if errors:
        raise SystemExit("\n".join(errors))
    try:
        validate_point([inputs.decimal_text(inputs.frac(v)) for v in opts["start"]])
    except (ValueError, ZeroDivisionError) as exc:
        raise SystemExit(str(exc)) from exc
    return p


class Skydive(skydive.Run):
    def __init__(self, problem, site, node, run_dir, scratch=None):
        super().__init__(problem, site, node, run_dir, scratch)
        self.gen = generator(site)
        self.transport = self.gen.get("transport", "files")
        if self.transport == "memory" and (node.multi or sys.platform != "linux"):
            raise SystemExit("SDPX memory transport requires a single Linux node")
        self.pmp2sdp = "bootlab.sdpx_memory" if self.transport == "memory" else "bootlab.sdpx_sampled"
        self.workers = None
        self.times = {}
        self.pin = run_dir / ".sdpx-o2.json"
        if self.pin.exists():
            pin = json.loads(self.pin.read_bytes())
            if pin["sha256"] != self.gen["sha256"]:
                raise SystemExit("SDPX generator changed since the first solve")
            if pin.get("transport", "files") != self.transport:
                raise SystemExit("SDPX transport changed since the first solve")
            self.layout = pin["layout"]
            if self.layout is None and self.records():
                raise SystemExit("missing SDPX basis layout for this trajectory")
        elif self.records():
            raise SystemExit("missing SDPX generator identity for this trajectory")
        else:
            self.layout = None
            self._save_layout(None)

    def _save_layout(self, layout):
        save_json(self.pin, dict(sha256=self.gen["sha256"], transport=self.transport, layout=layout))
        self.layout = layout

    def versions(self):
        return dict(super().versions(), generator=self.gen["program"], generator_in="host",
                    generator_sha256=self.gen["sha256"], sdpx_transport=self.transport)

    def loop(self, *args, **kwargs):
        if self.transport == "files":
            return super().loop(*args, **kwargs)
        self.workers = sdpx_memory.Workers()
        try:
            return super().loop(*args, **kwargs)
        finally:
            self.workers.close()
            self.workers = None

    def sdp_size(self, center):
        return sdpx_memory.SIZE if self.transport == "memory" else execute.sdp_size(center)

    def step(self, n, x, state, procs):
        self.times = {"transport": self.transport}
        start = time.monotonic()
        with ExitStack() as stack:
            self.stack, self.panels = stack, {}
            if self.transport == "memory" and self.workers is None:  # direct calls outside loop
                self.workers = sdpx_memory.Workers()
                stack.callback(setattr, self, "workers", None)
                stack.callback(self.workers.close)
            result = super().step(n, x, state, procs)
            dive, _, _, sdir, manifest = result
            if self.panels and dive.verdict == "optimal":
                t = time.monotonic()
                try:
                    sdpx_memory.materialize(self.panels["c"], sdir / "sdp" / "c", manifest)
                except (OSError, ValueError, tarfile.TarError) as exc:
                    raise StepFailed(f"sampled endpoint failed: {exc}") from exc
                self.times["materialize_s"] = time.monotonic() - t
        self.times["step_s"] = time.monotonic() - start
        save_json(self.dir / "steps" / str(n) / "generator" / "timing.json", self.times)
        return result

    def solve(self, *args, **kwargs):
        t = time.monotonic()
        result = super().solve(*args, **kwargs)
        self.times["solve_s"] = time.monotonic() - t
        return result

    def make_pmps(self, n, x, bits):
        t = time.monotonic()
        run_identity.verify_model(self.p, self.model_file)
        sdir = self.work / f"step_{n}"
        logs = self.dir / "steps" / str(n)
        pts = self.points(x)
        raw = sdir / "sampled"
        try:
            require(bits == 512, "precision changed")
            program = executable(self.gen["program"], self.gen["sha256"])
            if self.transport == "memory":
                require(self.workers is not None, "memory generator requires a step context")
                self.timed_generator(n, lambda stall: self.workers.generate(
                    self.stack, self.panels, program, pts, logs / "generator", self.node.cores, stall))
            else:
                self.timed_generator(n, lambda stall: sdpx_sampled.generate(
                    program, pts, raw, logs / "generator", self.node.cores, stall))
            self.times["generate_s"] = time.monotonic() - t
        except (ValueError, OSError, TypeError, KeyError, IndexError) as exc:
            raise StepFailed(f"sampled generator failed: {exc}") from exc
        return sdir, logs, {name: raw / name / "sampled.nsv" for name in pts}

    def build_sdps(self, n, lists, sdp_root, logs, prec):
        t = time.monotonic()
        try:
            if self.transport == "memory":
                require(self.workers is not None, "memory conversion requires a step context")
                sdps, layout = sdpx_memory.prepare(self.stack, self.panels, sdp_root, logs / "generator", self.node.cores)
            else:
                sdps, layout = sdpx_sampled.build(lists, sdp_root, logs / "generator")
            require(self.layout is None or self.layout == layout, "sampled layout changed since the first solve")
            if self.layout is None:
                self._save_layout(layout)
            self.times["prepare_s"] = time.monotonic() - t
            return sdps
        except (ValueError, OSError, TypeError, KeyError, IndexError, tarfile.TarError) as exc:
            raise StepFailed(f"sampled conversion failed: {exc}") from exc
