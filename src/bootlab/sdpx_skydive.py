"""Fixed O(2) sampled model with optional single-node worker lifetimes."""
from contextlib import ExitStack
import json
import os
import shutil
import sys
import tarfile
import time

from . import execute, inputs, run_identity, sdpx_memory, sdpx_sampled, sdpx_session, skydive
from .errors import StepFailed
from .sdpx_o2 import AXES, executable, file_sha256, generator, require, validate_point
from .skydive_journal import save_json


class Problem(inputs.Problem):
    sampled_o2 = True

    @property
    def wide_scalar(self):
        return False  # fixed 512-bit host generator, no scalar block tables


def check_model_card(run, model, spectrum, objective):
    """Shared with the standalone Navigator. These parameters are compiled into the native model."""
    expected = dict(format="bootlab-spectrum/1", default_above_unitarity="0",
                    gap=[dict(channel=c, spins=[0], delta="3") for c in ("S", "V")],
                    isolated=[dict(channel="S", spin=0, delta="Delta_s"),
                              dict(channel="V", spin=0, delta="Delta_phi")])
    if (model != {"format": "sdpx-o2/1", "name": "o2-mixed"} or spectrum != expected or
            objective != dict(format="bootlab-objective/1", kind="navigator") or
            run.get("coords") != {"names": AXES} or run.get("numerics") != {"lambda": 11, "solver_precision": 512}):
        raise SystemExit("sdpx-o2/1 requires the fixed mixed model, spectrum, objective, coordinates and "
                         "numerics in examples/o2-sdpx")


def load(path, run, model, spectrum, objective):
    # These parameters are in the compiled Rust model. Never silently ignore a card edit.
    if run.get("format") != "bootlab-run/1" or any(not isinstance(run.get(k, {}), dict)
            for k in ("skydive", "dynamical", "solver", "resources", "efm")):
        raise SystemExit("expected bootlab-run/1 and Skydive option tables")
    check_model_card(run, model, spectrum, objective)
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
        self.execution = self.gen.get("execution", "process")
        self.stride = self.gen.get("checkpoint_stride", 1)
        self.session = None
        self.pending = []
        self.costs = {}
        self.weights = None
        if self.transport == "memory" and (node.multi or sys.platform != "linux"):
            raise SystemExit("SDPX memory transport requires a single Linux node")
        if self.execution != "process":
            if not getattr(site, "dynamical_sdp_sha256", None) or not self.opts.get("block_timings"):
                raise SystemExit("SDPX sessions require a pinned solver and fixed block_timings")
            if self.opts.get("large_steps") or "oldSchurDir" in self.p.run.get("dynamical", {}):
                raise SystemExit("SDPX sessions do not support jump rollback or oldSchurDir")
            if self.p.run.get("solver", {}).get("noFinalCheckpoint"):
                raise SystemExit("SDPX sessions require final checkpoints")
            self.weights = file_sha256(self.opts["block_timings"])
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
            if (pin.get("execution", "process"), pin.get("checkpoint_stride", 1)) != (self.execution, self.stride):
                raise SystemExit("SDPX session settings changed since the first solve")
            if pin.get("weights") != self.weights:
                raise SystemExit("SDPX block timings changed since the first solve")
            self.layout = pin["layout"]
            if self.layout is None and self.records():
                raise SystemExit("missing SDPX basis layout for this trajectory")
        elif self.records():
            raise SystemExit("missing SDPX generator identity for this trajectory")
        else:
            self.layout = None
            self._save_layout(None)

    def _save_layout(self, layout):
        save_json(self.pin, dict(sha256=self.gen["sha256"], transport=self.transport, layout=layout,
                                 execution=self.execution, checkpoint_stride=self.stride, weights=self.weights))
        self.layout = layout

    def versions(self):
        return dict(super().versions(), generator=self.gen["program"], generator_in="host",
                    generator_sha256=self.gen["sha256"], sdpx_transport=self.transport,
                    sdpx_execution=self.execution, checkpoint_stride=self.stride)

    def loop(self, *args, **kwargs):
        if self.transport == "files":
            return super().loop(*args, **kwargs)
        self.costs = {"loop_begin_ns": time.monotonic_ns()}
        with ExitStack() as stack:
            stack.callback(self.pending.clear)
            self.workers = sdpx_memory.Workers()
            stack.callback(setattr, self, "workers", None)
            stack.callback(self.workers.close)
            self.session = sdpx_session.Session(self)
            self.backend.runner = self.session
            stack.callback(setattr, self.backend, "runner", None)
            stack.callback(setattr, self, "session", None)
            stack.callback(self.session.close, failed=True)
            result = super().loop(*args, **kwargs)
        if os.environ.get("BOOTLAB_STAGE_TIMING") == "1":
            self.costs["loop_end_ns"] = time.monotonic_ns()
            save_json(self.dir / "sdpx-driver.json", self.costs)
        return result

    def finish(self, *args, **kwargs):
        if self.pending:
            raise SystemExit("unpublished resident steps, resume from the last committed checkpoint")
        if self.session is not None:
            self.session.close()
        return super().finish(*args, **kwargs)

    def sdp_size(self, center):
        return sdpx_memory.SIZE if self.transport == "memory" else execute.sdp_size(center)

    def step(self, n, x, state, procs):
        self.times = {"transport": self.transport, "execution": self.execution}
        self.costs.setdefault("first_step_ns", time.monotonic_ns())
        if self.execution != "process" and not self.session:
            raise StepFailed("SDPX resident execution needs a Run loop")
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

    def solve(self, x, state, sdps, procs, solver, dynamical, out, logs, started, *, step=None, read_stderr=True):
        t = self.times["solve_begin_ns"] = time.monotonic_ns()
        result, seconds = super().solve(x, state, sdps, procs, solver, dynamical, out, logs, started,
                                        step=step, read_stderr=read_stderr)
        if self.session is not None:
            self.session.commit(x, step, result.dive)
            if self.execution != "process":
                seconds = round(time.time() - started, 1)
        end = self.times["solve_end_ns"] = time.monotonic_ns()
        self.times["solve_s"] = (end - t) * 1e-9
        return result, seconds

    def match_checkpoint(self, bits):
        if self.execution != "process":
            # A cold resume can remove the active checkpoint directory.
            weights = self.ck / "block_timings"
            if not weights.exists():
                self.ck.mkdir(exist_ok=True)
                shutil.copyfile(self.opts["block_timings"], weights)
            if file_sha256(weights) != self.weights:
                raise StepFailed("active checkpoint block timings changed")
        return super().match_checkpoint(bits)

    def records(self):
        return super().records() + len(self.pending)

    def keep_generation(self, procs, bits):
        if self.session and not self.session.durable:
            return None
        start = time.monotonic()
        done = super().keep_generation(procs, bits)
        self.times["retain_s"] = time.monotonic() - start
        if self.execution != "process" and (not done or done["generation"] == self.session.before):
            raise StepFailed("missing new resident checkpoint")
        return done

    def _timed(self, name, func, *args, **kwargs):
        start = time.monotonic()
        result = func(*args, **kwargs)
        self.costs[name] = self.costs.get(name, 0) + (time.monotonic() - start)
        return result

    def _discard_step(self, sdir):
        return self._timed("discard_s", super()._discard_step, sdir)

    def keep_endpoint(self, *args):
        result = self._timed("endpoint_s", super().keep_endpoint, *args)
        self._publish_optimum()
        return result

    def keep_checkpoint(self):
        # An optimum outside the acceptance criteria has no endpoint to copy.
        self._publish_optimum()
        return super().keep_checkpoint()

    def _publish_optimum(self):
        if self.pending and self.pending[-1].get("verdict") == "optimal":
            self._timed("journal_s", self._publish)

    def save_solve(self, *args):
        return self._timed("receipt_s", super().save_solve, *args)

    def record(self, line, *, preserve_checkpoint=False):
        return self._timed("journal_s", self._record, line, preserve_checkpoint)

    def _record(self, line, preserve_checkpoint):
        if not self.pending and (not self.session or self.session.durable):
            return super().record(line, preserve_checkpoint=preserve_checkpoint)
        # One writer. Never expose a journal prefix with no matching checkpoint.
        # A crash before replace leaves the old journal and its kept/<k> intact.
        run_identity.verify(self.p, self.dir, [])
        self.pending.append(line)
        # With a batched optimum the preceding row has no snapshot. Losing
        # scratch before the endpoint copy must replay the entire batch.
        if self.session.durable and line.get("verdict") != "optimal":
            self._publish()

    def _publish(self):
        count = self.records()
        self.ck_store.kept_layout(self.ck_store.record_path(count), self.node, self.pending[-1]["procs"])
        journal = self.dir / "solves.jsonl"
        new = journal.with_suffix(".new")
        with new.open("wb") as f:
            f.write(journal.read_bytes().rstrip(b"\n") + b"\n")
            for row in self.pending:
                f.write(json.dumps(row).encode() + b"\n")
        new.replace(journal)
        self.pending.clear()
        self.ck_store.prune(count, self.opts.get("keep_checkpoints", inputs.KEEP_CHECKPOINTS))

    def _step_failed(self, e, *args):
        if self.session and self.execution != "process":
            self.session.close(failed=True)
            if self.pending or not self.session.durable:
                raise SystemExit(f"{e}. Resume after committed record {super().records()} "
                                 f"({len(self.pending)} volatile steps)") from e
        return super()._step_failed(e, *args)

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
