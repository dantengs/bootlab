"""The Skydive loop, its records and its endings (docs/en/interfaces.md sections 10 and 12).

Each step: the generator writes the PMP of x and of its neighbours x + eps e_i; pmp2sdp builds their SDPs
side by side; one dynamical_sdp call; one line in solves.jsonl. The decisions follow the reference program's (bt r3.8)
Skydive loop: the boundary direction from the first
negative navigator value on (or from the start), and the configured gap and stopping rules.
Large steps that leave the allowed region go back and halve the step.
"""
import shutil
import time
from dataclasses import asdict
from functools import cached_property
from pathlib import Path

from . import bench, dual_mu_deploy, execute, inputs, jump, pmp, precision, report, run_identity
from . import skydive_endpoint as endpoint, skydive_journal as journal, skydive_step as step_driver
from .backend_registry import bind_backend
from .adaptive_mu import feedback
from .solver_modes import mode_settings, uses_optimized_solver
from .skydive_policy import Policy, v1_reproducible
from .skydive_runtime import Attempt, BuildState, build_field
from .trajectory import Action, accepted_step, transition
from .checkpoint_store import CheckpointStore
from .numbers import decimal_text, frac
from .solver_contract import Capabilities, EffectiveSolve, SolveRequest, SolverBackend, check_result
from .solver_io import check_dive, finite_values

# Retain the module-level entry points used by the CLI, built-in models and old trials.
from .skydive_step import BLOCK_CALLS_KEPT, TABLE_DELTAS, block_tables, x_independent
from .skydive_endpoint import continue_endpoint
from .skydive_journal import (
    check_generation, check_replay_history, complete_dive, completed_dive, optimal_assets, physical_record,
    read_records, record_digest, record_iterations, resume_checkpoint_record, resume_iterations, resume_state,
    save_json, solve_identity, solve_inputs, solve_source,
)
from .skydive_state import (
    GAP_FLOOR, GAP_RHO, TRACK_FLOOR, TRACK_KAPPA, _recover_hessian, advance_bfgs, boundary_reference, bounded_jump,
    call_precision, call_state, ending, first_boundary_record, flat_hessian, gap_threshold, in_box, moved,
    optimal_ending, preserve_checkpoint, reached_gap, scaled, source_state, start_state, step_bfgs, tracked_gap_limit,
)
from .solver_defaults import DYNAMICAL_DEFAULTS, SOLVER_BY_NMAX, SOLVER_COMMON, solver_defaults

# Run.generator_stall_s: a generator call whose logs and directories stay unchanged this long ends the run as unfinished
# (execute.wait_watched): FACTOR times the run's first call (its wall time, the block tables built), at least FLOOR;
# DEFAULT before any call has been timed. A generator once hung silently in its parts stage for 1 h 48 min.
GENERATOR_STALL_FACTOR = 5
GENERATOR_STALL_FLOOR = 600
GENERATOR_STALL_DEFAULT = 3600


class Run:
    # Compatibility for the existing CLI, built-in generators and trials.
    sdp_mem = build_field("sdp_mem")
    pmp_ahead_s = build_field("pmp_ahead_s")
    block_calls = build_field("block_calls")
    gen_first_s = build_field("gen_first_s")
    stall_logged = build_field("stall_logged")

    @property
    def solve_generations(self):
        return self.attempt.generations

    @solve_generations.setter
    def solve_generations(self, generations):
        self.attempt.generations = generations

    def __init__(self, problem, site, node, run_dir: Path, scratch: Path = None, *,
                 backend: SolverBackend | str | None = "cpu", **backend_options):
        """scratch: the run's directory as execute.choose_scratch chose it; left out, under the site's one
        scratch path (tests, and sites with one). The default "cpu" backend uses the selected solver program.
        For "replay", pass replay_case=path or a sequence in solve order, in a separate run and scratch.
        Use from_receipt=True when the recording has a Dive receipt in place of the step matrices."""
        self.p, self.site, self.node, self.dir = problem, site, node, run_dir
        self.opts = problem.run["skydive"]
        self.efm = inputs.efm_options(problem.run)    # [efm] (docs/en/interfaces.md section 20)
        self.scratch = scratch or Path(site.scratch) / run_dir.name
        self.wide = problem.wide_scalar
        self.work = pmp.work_dir(self.scratch, self.wide)
        self.ck = run_dir / "checkpoint"   # the solver's checkpoint directory, on the runs file system (docs/en/interfaces.md section 11)
        self.blocks = self.work / "blocks"
        self.scratch_info = None    # result.json: where the run's large files were (cli)
        self.model_file = run_dir / "model.json"
        self.started = execute.now()
        self.build = BuildState()
        self.attempt = Attempt()
        self.sif_sha256 = None      # the image's, worked out once at the start (cli.note_image)
        self.pmp2sdp = site.pmp2sdp           # a built-in model's are its generator's (builtin.Skydive)
        self.dynamical_sdp = site.dynamical_sdp
        self._bound_kernel = journal.kernel_identity(problem)
        bind_backend(self, backend, backend_options)
        self._bound_program = self.dynamical_sdp if getattr(self, "pinned_dual_mu", False) else None
        self.t0 = time.time()       # the end block's "this job"
        self.said = {}              # detail_changed: the last text of each routine line
        self.replay = None          # provenance of the last replayed call

    # ------------------------------------------------------------ what a built-in model replaces (builtin.Skydive)

    def make_pmps(self, n: int, x: dict, bits: int):
        return step_driver.make_pmps(self, n, x, bits)

    def generator_stall_s(self) -> float | None:
        return step_driver.generator_stall_s(self.opts, self.gen_first_s, GENERATOR_STALL_DEFAULT,
                                             GENERATOR_STALL_FACTOR, GENERATOR_STALL_FLOOR)

    def timed_generator(self, n: int, call):
        return step_driver.timed_generator(self, n, call, GENERATOR_STALL_FACTOR, GENERATOR_STALL_FLOOR)

    def prune_blocks(self, n: int, before: dict):
        return step_driver.prune_blocks(self, n, before, BLOCK_CALLS_KEPT)

    def solver_base(self) -> dict:
        """The solver's options under run.toml [solver]: bt's Skydive defaults at the problem's nmax."""
        return solver_defaults((self.p.numerics["lambda"] + 1) // 2)

    def threshold_setting(self, n: int, x: dict, bits: int) -> str:
        """dualityGapThreshold's setting for the steps from n + 1 on (n the steps done, x the next point, bits the
        next call's precision)."""
        return {**self.solver_base(), **self.p.run.get("solver", {})}["dualityGapThreshold"]

    def optimal(self, dive, boundary: bool, threshold: str = None) -> tuple:
        """(status, reason) of a run whose call ended optimal at full precision."""
        return optimal_ending(dive.primal, dive.dual, boundary, dive.reason, dive.gap, threshold, builtin=self.p.builtin)

    def versions(self) -> dict:
        result = {"sif": self.site.sif, "sif_sha256": self.sif_sha256,
                  "generator": pmp.generator_program(self.site, self.wide),
                  "pmp2sdp": self.pmp2sdp, "dynamical_sdp": self.dynamical_sdp}
        if getattr(self, "pinned_dual_mu", False):
            self._check_kernel()
            optimized = uses_optimized_solver(self.opts)
            sparse = self.opts.get("sparse_perturbations", False)
            revision, digest = dual_mu_deploy.pin(self.opts.get("dual_mu_beta_mode"), optimized=optimized, sparse=sparse)
            result.update(dual_mu_revision=revision, dual_mu_sha256=digest)
            if sparse:
                result["sparse_perturbations"] = True
            if optimized:
                result["dual_mu_profile"] = self.opts["dual_mu_profile"]
        elif getattr(self.site, "dynamical_sdp_sha256", None) and self.dynamical_sdp == self.site.dynamical_sdp:
            result["dynamical_sdp_sha256"] = self.site.dynamical_sdp_sha256
        return result

    def solver_options(self, bits: int, threshold: str) -> tuple:
        """(SDPB's options, dynamical_sdp's) of a call at `bits` stopping at `threshold`."""
        solver = {**self.solver_base(),
                  **({"maxRuntime": execute.job_seconds_left() - 900} if self.node.launcher != "local" else {}),
                  **self.p.run.get("solver", {}),
                  "precision": bits,
                  "dualityGapThreshold": threshold}
        dynamical = {**DYNAMICAL_DEFAULTS, **self.p.run.get("dynamical", {}),
                     "externalParamInfinitestimal": self.opts.get("infinitesimal", inputs.INFINITESIMAL)}
        # Native directions are emitted once through the same call state as the Skydive option.
        solver.pop("findBoundaryDirection", None)
        dynamical.pop("findBoundaryDirection", None)
        return solver, dynamical

    # ------------------------------------------------------------ records

    def log(self, msg: str):
        """To the job's output and driver.log (report: the levels)."""
        report.emit(self.dir, msg)

    def detail(self, msg: str):
        """To driver.log only."""
        report.emit(self.dir, f"    {msg}", echo=False)

    def detail_changed(self, key: str, n: int, text: str):
        """A routine line of step n to driver.log when its text differs from the last one of its kind."""
        if self.said.get(key) != text:
            self.said[key] = text
            self.detail(f"step {n}: {text}")

    def event(self, n: int, text: str):
        self.log(f">> step {n}: {text}")

    def warn(self, msg: str):
        self.log(f"!! {msg}")

    def watch(self) -> list:
        return report.watched(self.p.coords, inputs.boundary_direction(self.p.run))

    def show(self, line: dict, before):
        """A record's row in the step table, its x (driver.log) and its events; before: the cumulative iterations
        before its call."""
        it = report.call_iterations(line, {"iterations": before})
        self.log(report.step_row(line, self.watch(), it))
        self.detail(f"x {report.xs(line['x'])}")
        for e in report.events(line):
            self.event(line["step"], e)

    def where(self) -> dict:
        """A record's node: node 0's name; with more than one node also all of them, node 0 first (procs is
        then the processes on each)."""
        return {"node": self.node.host, "nodes": self.node.hosts} if self.node.multi else {"node": self.node.host}

    def records(self) -> int:
        f = self.dir / "solves.jsonl"
        return sum(1 for l in f.read_text().splitlines() if l.strip()) if f.exists() else 0

    def record(self, line: dict, *, preserve_checkpoint: bool = False):
        if self.replay is not None:
            line["replay"] = self.replay
            if self.replay.get("kernel_identity") == "unverified":
                for key in journal.KERNEL_KEYS:
                    line.pop(key, None)
        elif (self.dir / ".physics.json").is_file():
            run_identity.verify(self.p, self.dir, [])
        else:
            run_identity.bind(self.p, self.dir, read_records(self.dir, problem=self.p))
        journal.append_record(self.dir, line)
        if preserve_checkpoint or self.ck_store is None:
            return
        # a record in state confirm: its call is done again from the generation before it, which stays
        keep = self.opts.get("keep_checkpoints", inputs.KEEP_CHECKPOINTS)
        if accepted_step(line):
            self.ck_store.prune(self.records(), keep)
        else:
            # An abort or provisional solve at m > 1 may still lead to a rejection on resume.
            history = read_records(self.dir)
            self.ck_store.prune(len(history), keep + (line.get("precision_state") == "confirm"),
                                protect=transition(history).rollback_source)

    def inputs_sha(self) -> dict:
        return journal.inputs_sha(self.dir, self.p.numerics)

    def finish(self, status: str, reason: str, x: dict, steps: int, navigator=None, dive=None, n_bound=None,
               *, endpoint_efm=None):
        result = {"status": status, "reason": reason, "x": [x[c] for c in self.p.coords], "coords": self.p.coords,
                  "navigator": navigator, "primal": dive.primal if dive else None, "dual": dive.dual if dive else None,
                  "gap": dive.gap if dive else None, "steps": steps, "inputs": self.inputs_sha(),
                  "versions": self.versions(), "start": self.started, "end": execute.now()}
        result, records = journal.write_result(self.dir, result, dive=dive, n_bound=n_bound,
                                               endpoint_efm=endpoint_efm, scratch=self.scratch_info, replay=self.replay)
        self.log("\n".join(report.end_items(result, records, self.p.coords, self.watch(),
                                            ending(result["status"], reason, n_bound), time.time() - self.t0)))
        execute.clear(self.site, self.node, self.scratch)    # on every node; the checkpoint is in the run's

    # ------------------------------------------------------------ a step

    def _check_kernel(self):
        backend = self.__dict__.get("backend")  # Avoid forcing lazy backend construction.
        cpu = getattr(backend, "solver", backend)
        if (self._bound_kernel != journal.kernel_identity(self.p)
                or self._bound_program is not None and (
                    self.dynamical_sdp != self._bound_program
                    or backend is not None and getattr(cpu, "program", None) != self._bound_program)):
            raise ValueError("pinned solver changed since Run construction. Create a new Run.")

    @cached_property
    def backend(self) -> SolverBackend:
        # A built-in generator selects its solver program after Run.__init__.
        self._check_kernel()
        return self._backend_factory(self, mode_settings(self.opts), **self._backend_options)

    @cached_property
    def ck_store(self):
        if self.backend.capabilities.uses_binary_checkpoint:
            return CheckpointStore(self.ck)

    def solve(self, x, state, sdps, procs, solver, dynamical, out, logs, started, *, step=None, read_stderr=True):
        self._check_kernel()
        coords = self.p.coords
        request = SolveRequest.from_skydive(
            coords=coords, x=x, center=sdps["c"], neighbors=[sdps[f"plus_{i}"] for i in range(len(coords))],
            out_dir=out, checkpoint=self.ck, log=logs / "dynamical_sdp", procs=procs, solver=solver,
            dynamical=dynamical, state=state, read_stderr=read_stderr)
        request.step = step
        request.inputs = solve_inputs(self.p)
        expected = EffectiveSolve.requested(request)
        result = self.backend.solve(request)
        check_result(result, expected, len(coords))
        self.replay = result.replay
        ended = result.process_ended_at if result.process_ended_at is not None else time.time()
        return result, round(ended - started, 1)

    def points(self, x: dict) -> dict:
        return step_driver.points(self.p.coords, x, self.opts.get("infinitesimal", inputs.INFINITESIMAL))

    def step(self, n: int, x: dict, state: dict, procs):
        """Return the Dive, process count, timings, step directory and central PMP."""
        self.attempt = Attempt()  # step can also be called directly outside loop
        return step_driver.run_step(self, n, x, state, procs)

    def keep_generation(self, procs, bits):
        """The generation the call ended with, kept for its record: a job killed
        later, while the solver saves again, resumes from it (docs/en/interfaces.md section 11). Its layout.json has the call's
        precision: the binary checkpoint is of that precision."""
        return self.ck_store.keep(self.records() + 1, {"nodes": self.node.all_hosts, "node_type": self.node.node_type,
                                                       "ppn": procs, "precision": bits})

    def checkpoint_kept(self):
        """The retained MPI layout and current binary precision, or None for a cold start."""
        kept = self.ck_store.kept_for(self.records())
        if kept is None or self.ck_store.current_generation() is None:
            return None
        lay = self.ck_store.layout(kept)
        return lay, self.ck_store.active_precision(lay, self.p.solver_precision())

    def match_checkpoint(self, bits: int):
        """Before a call at `bits`: its checkpoint converted when kept at another precision (up, or down when a
        mixed precision run goes back down, precision.decide)."""
        kept = self.checkpoint_kept()
        if kept is None or kept[1] == bits:
            return
        lay, have = kept
        t = time.time()
        g = self.ck_store.convert(lay, have, bits)
        self.detail(f"checkpoint generation {g - 1} from {have} to {bits} bits as generation {g}, "
                    f"{round(time.time() - t, 1)} s")

    def build_sdps(self, n: int, lists: dict, sdp_root: Path, logs: Path, prec: int) -> dict:
        return step_driver.build_sdps(self, n, lists, sdp_root, logs, prec)

    # ------------------------------------------------------------ the loop

    def save_solve(self, line, history, x, state, threshold, dive, sdir, center):
        if not self.solve_generations or not complete_dive(dive, len(x), state["total_iterations"]):
            return
        if not v1_reproducible(self.opts, self.backend.capabilities, self.attempt.effective, dive, state):
            self.detail("skip v1 solve receipt: backend policy inputs cannot be reconstructed from the run card and gap")
            return
        before, generation = self.solve_generations
        source = solve_source(self.ck, history)
        if before != (source[1] if source else None):
            return
        assets = None
        if dive.verdict == "optimal":
            if self.node.others and (state["precision"] == self.p.solver_precision() or self.efm["low"]):
                self.gather_solution(sdir / "out")
            assets = optimal_assets(center, sdir / "out")
        call = solve_identity(self.p, self.ck, history, line["step"], x, state, source)
        save_json(self.ck_store.record_path(call["record"]) / "solve.json",
                  {"call": call, "generation": generation, "threshold": threshold, "pmp": str(center), "assets": assets,
                   "record_sha256": record_digest(line), "dive": asdict(dive), "seconds": line["seconds"],
                   **({"low_state": self.attempt.low_state} if self.attempt.low_state else {}), "pmp2sdp": self.sdp_mem})

    def _discard_step(self, sdir):
        execute.discard_step(self.site, self.node, sdir)

    def _step_failed(self, e, n, x, state, procs, source, retry, generator_fields):
        status = "unfinished" if isinstance(e, execute.Stalled) else "failed"   # stalled: resumable
        generator_fields = {**generator_fields, **journal.kernel_fields(state)}
        if retry and self.ck_store is not None:
            self.ck_store.jump_layout(source, self.node, procs)
        self.record({"step": n + 1, "x": [x[c] for c in self.p.coords], "verdict": "aborted",
                     "reason": f"{status}: {e}", "procs": procs, **self.where(),
                     "pmp2sdp": self.sdp_mem, "precision": state["precision"], **generator_fields},
                    preserve_checkpoint=retry is not None)
        if retry:
            self.restore_jump_checkpoint(source, procs)
        self.warn(f"step {n + 1}: {status}: {report.short_numbers(str(e))}")
        return self.finish(status, f"{status}: {e}", x, n)

    def loop(self, x: dict, n: int, bfgs: dict, boundary_on: bool, procs, *, resume: bool = False, completed=None):
        """x: the point of step n + 1; bfgs: total_iterations, prev_step, prev_gradient, prev_hessian,
        prev_navigator (the N of step n), and first_call when step n + 1 is the solver's first call (a new
        run, or a resume without a checkpoint)."""
        self._check_kernel()
        o = self.opts
        if getattr(self.backend.capabilities, "replay", False) is True:
            if resume or completed or self.ck.exists() or (self.dir / "result.json").exists() or (self.dir / "endpoint").exists():
                raise ValueError("replay needs a separate run directory without a checkpoint, result or endpoint")
            self.replay = {}
            self.log("Replay only: no physical certification or endpoint")
        history = read_records(self.dir, problem=self.p if resume else None)
        if self.replay is None and any("replay" in row for row in history):
            raise ValueError("cannot solve from a replay journal")
        if self.replay is None:
            run_identity.single_solver(self.site, self.dir, bind=True)
            run_identity.bind(self.p, self.dir, history)
        execute.prepare_scratch(self.site, self.node, self.dir, self.scratch)
        if resume:
            read_records(self.dir, repair_tail=True, problem=self.p)
        recorded = history.pop() if completed and completed["recorded"] else None
        if completed is None and (resume or history) and n < o["max_steps"]:
            # A killed call can leave its outputs in scratch without a record.
            execute.clear(self.site, self.node, self.work / f"step_{n + 1}")
        policy = Policy.bind(self.p, self.backend.capabilities)
        bfgs = policy.initial_state(bfgs)
        full = policy.full
        plan = transition(history, full)
        # Built-in models can start the next generator in threshold_setting.
        if (resume and not completed and plan.action in (Action.CONFIRM, Action.REFINE)
                and type(history[-1].get("precision")) is int):
            journal.archive_low_logs(self.dir, n + 1, history[-1]["precision"])
        threshold = (completed["threshold"] if completed else
                     self.threshold_setting(n, x, call_precision(self.p, bfgs)))
        direction = inputs.boundary_direction(self.p.run)
        generator_fields = {} if self.p.builtin else {"wide_scalar": self.wide}
        self.log(report.step_header(self.p.coords, self.watch()))
        while True:
            if n >= o["max_steps"]:
                self.keep_checkpoint()
                return self.finish("unfinished", "unfinished: max steps", x, n)
            source, retry = plan.source, plan.retry
            if retry and self.ck_store is not None and not (recorded and completed.get("endpoint")):
                self.ck_store.jump_layout(source, self.node, procs)
            state = call_state(self.p, bfgs, boundary_on, threshold)
            self.detail(report.describe_call(n + 1, state))
            where = self.where()
            self.attempt = Attempt()  # also covers recovered receipts and legacy step overrides
            published = completed and completed.get("endpoint")
            spectra = completed.get("endpoint_efm") if completed else None
            receipt_digest = completed.get("record_sha256") if completed and (
                "solver_mode" in state or "dual_targets" in state) else None
            try:
                if completed:
                    dive, procs, seconds, sdir, center_pmp, where = step_driver.recover_step(
                        self, completed, n + 1, len(history) + 1)
                    completed = None
                else:
                    dive, procs, seconds, sdir, center_pmp = self.step(n + 1, x, state, procs)
            except execute.StepFailed as e:
                return self._step_failed(e, n, x, state, procs, source, retry, generator_fields)
            if self.replay is not None:
                check_replay_history(self.replay, history)
            if recorded:
                line = recorded
            else:
                line = journal.solve_record(
                    n + 1, [x[c] for c in self.p.coords], state, dive, procs=procs, where=where, seconds=seconds,
                    memory=self.sdp_mem, generator=generator_fields, track_calls=policy.mixed or policy.jumps)
                if "dual_targets" in state and dive.verdict == "stepped":
                    previous = history[source - 1].get("dual_feedback") if source else None
                    line["dual_feedback"] = feedback(o, state["dual_targets"], dive, self.attempt.low_state, previous)
                line = policy.decide(line, history, plan, x, self.precision_fields)
                if receipt_digest is not None and record_digest(line) != receipt_digest:
                    raise execute.SolverFormatError("recovered solve differs from the pending record digest")
            if "jump_note" in line:
                self.detail(f"step {n + 1}: large steps: {line['jump_note']}; next point {line['jump']} steps ahead")
            # Keep the source until an accepted result is written. A resume after this append can
            # restore it even if the driver was stopped before restoring it here.
            if ("jump_retry" in line or retry) and not published and self.ck_store is not None:
                self.ck_store.jump_layout(source, self.node, procs)
            if not recorded:
                self.save_solve(line, history, x, state, threshold, dive, sdir, center_pmp)
                self.record(line, preserve_checkpoint=preserve_checkpoint(line, retry, full))
            recorded = None
            history.append(line)
            plan = transition(history, full)
            self.show(line, state["total_iterations"])
            if plan.action is Action.RETRY:
                back = plan.retry
                x, bfgs, g = self.jump_back(line, bfgs, history)
                self.event(n + 1, f"back to the point before the jump: {back['m']} steps ahead of step "
                                  f"{back['step']}, from its generation {g} (record {back['record']})")
                self._discard_step(sdir)
                n += 1
                continue
            if plan.action is Action.CONFIRM:
                iterations = line["iterations"]
                # the same call again at full precision: the same point and BFGS state, from the generation before it
                hot = self.confirm_at_full(n + 1, line["precision"], sdir, history)
                bfgs = {**bfgs, "precision": full, "first_call": not hot,
                        "total_iterations": iterations if iterations is not None else bfgs["total_iterations"]}
                continue
            if plan.action is Action.ABORT:
                if plan.retry:
                    self.restore_jump_checkpoint(source, procs)
                self.keep_checkpoint()
                status = "failed" if dive.reason.startswith("failed:") else "unfinished"
                return self.finish(status, dive.reason, x, n)
            if plan.action is Action.REFINE:
                endpoint.refine_optimum(self, n + 1, line["precision"], x, dive, sdir, center_pmp)
                bfgs = {**bfgs, "first_call": False, "total_iterations": dive.iterations, "precision": full}
                continue
            if plan.action is Action.OPTIMAL:
                return endpoint.finish_optimal(self, n + 1, x, state, dive, line, procs, sdir, center_pmp,
                                               published, spectra)
            x_next = moved(x, dive.ext_step, plan.multiplier)
            negative = frac(dive.navigator) < 0
            if o.get("stop_on_negative", False) and negative:
                return self.finish("stopped", "stopped: negative navigator", x_next, n + 1, dive.navigator, dive)
            if not in_box(x_next, policy.box_min, policy.box_max):
                return self.finish("stopped", "stopped: left box", x, n + 1, dive.navigator, dive)
            boundary_on = boundary_on or bool(direction and negative)
            if bfgs.get("boundary_navigator") is None and dive.find_minimum is False:
                self.event(n + 1, f"findMinimumQ false for the first time (N_b = {report.num(dive.navigator, sign=True)}): "
                                  f"travel from the next step, the gap upper limit without its kappa term (kappa |N_b| "
                                  f"when gap_upper_limit_track_floor is set); the finish is gap_threshold_tighten = false "
                                  f"on a resume")
            bfgs = advance_bfgs(bfgs, line)
            self._discard_step(sdir)
            x, n = x_next, n + 1

    def precision_fields(self, line: dict, history: list, full: int) -> dict:
        """A mixed precision record's precision_state, precision_next and precision_note (precision.decide); line
        has call_iterations and first_call, history the records before it."""
        effective = self.attempt.effective
        if effective is None:   # recovered v1 receipt or legacy step hook
            return precision.decide(line, history, full, self.opts)
        return precision.decide(line, history, full, self.opts, sizing_gap=effective.sizing_gap)

    def restore_jump_checkpoint(self, record: int, procs):
        """Restore the source generation after recording the rejected call."""
        if self.ck_store is not None:
            self.ck_store.jump_layout(record, self.node, procs)
            return self.ck_store.restore(self.ck_store.record_path(record))

    def jump_back(self, line: dict, bfgs: dict, history: list) -> tuple:
        """The next retry's point, BFGS state and checkpoint generation, all from the same source record."""
        plan = transition(history)
        ref = history[plan.source - 1]
        g = self.restore_jump_checkpoint(plan.source, line["procs"])
        x, previous = source_state(self.p.coords, history, plan)
        return x, {**bfgs, **previous, "total_iterations": line["iterations"],
                   "precision": journal.next_precision(self.p, ref), "first_call": False}, g

    def confirm_at_full(self, n: int, bits: int, sdir: Path, history: list) -> bool:
        """Before step n is done again at full precision: its logs moved to steps/<n>-<bits>bits, its scratch
        removed, and the checkpoint set back to the generation kept for the record before it (none: a cold start,
        as the call was)."""
        record, exact = resume_checkpoint_record(history)
        before = None
        if self.ck_store is not None:
            if exact:
                self.ck_store.jump_layout(record, self.node, history[-1]["procs"])
            before = self.ck_store.kept_for(record, exact=exact)
            if before is not None:
                generation = self.ck_store.restore(before)
        journal.archive_low_logs(self.dir, n, bits)
        self._discard_step(sdir)
        if self.ck_store is None:
            # A replay has the recorded call state but no binary generation to restore.
            self.event(n, "again at full precision from the provisional call's starting state")
            return not history[-1].get("first_call", False)
        if before is None:
            shutil.rmtree(self.ck, ignore_errors=True)
            self.event(n, "again at full precision from scratch (no generation before it)")
        else:
            self.event(n, f"again at full precision from generation {generation}, kept for record {before.name}")
        return before is not None

    def keep_checkpoint(self):
        """The solver's checkpoint, for a resume to start hot (docs/en/interfaces.md section 11): the run's checkpoint/,
        with the generation of every call kept (keep_generation), so already there."""

    # ------------------------------------------------------------ the EFM (docs/en/interfaces.md section 20)

    def gather_solution(self, out: Path):
        return endpoint.gather_solution(self, out)

    def efm_stage(self, name: str, pmp_src: Path, out_dir: Path, bits: int, x: dict, dive, *, center=None, extra=None):
        return endpoint.efm_stage(self, name, pmp_src, out_dir, bits, x, dive, center=center, extra=extra)

    def efm_at_end(self, x: dict, dive, state: dict, procs, n: int, sdir: Path, center: Path):
        return endpoint.efm_at_end(self, x, dive, state, procs, n, sdir, center)

    def efm_continue(self, x: dict, dive, state: dict, procs, n: int, sdir: Path, center: Path):
        return endpoint.efm_continue(self, x, dive, state, procs, n, sdir, center)

    def efm_solve(self, x: dict, state: dict, procs, bits: int):
        return endpoint.efm_solve(self, x, state, procs, bits)

    def keep_endpoint(self, center_nsv: Path, out_dir: Path, bits: int):
        return endpoint.keep_endpoint(self, center_nsv, out_dir, bits)
