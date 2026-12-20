"""Backend selection for EFM and checkpoint handling in a Skydive step."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bootlab import execute, inputs, skydive
from bootlab.replay_backend import ReplayBackend
from bootlab.solver_contract import SolveResult
from test_solver_backends import RecordedSkydiveCase
from test_solver_contract import STEP


class SolverBackendPaths(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.problem = inputs.load(ROOT / "examples" / "ising" / "run.toml")
        self.problem.run["efm"] = {"high": True, "gap": "1e-40"}
        self.site = execute.load_site("lab", ROOT / "tests" / "fixtures")
        self.node = execute.Node("localhost", "test", 4, 1000, launcher="local")
        start = skydive.start_state(self.problem)
        self.x = dict(reversed(list(start["x"].items())))
        self.state = skydive.call_state(self.problem, start["bfgs"], False, "1e-30")
        self.sdir = self.root / "step_1"
        self.center = self.sdir / "pmp" / "c" / "pmp.nsv"
        self.end = execute.Dive("optimal", "found primal-dual optimal solution", iterations=97)

    def test_efm_continuation_uses_injected_backend_on_existing_sdps(self):
        backend = mock.Mock()
        extra = execute.Dive("optimal", self.end.reason, iterations=101)
        raw = {"terminateReason": extra.reason, "primalError": "1e-50", "dualError": "1e-50"}
        backend.solve.side_effect = lambda request: SolveResult.from_dive(extra, request, raw_output=raw)
        run = skydive.Run(self.problem, self.site, self.node, self.root, backend=backend)
        out = self.sdir / "out-efm"
        out.mkdir(parents=True)
        previous = out / "existing-output"
        previous.touch()
        with mock.patch.object(execute, "run_dynamical_sdp", side_effect=AssertionError("launched CPU solver")), \
                mock.patch.object(run, "efm_stage") as stage:
            self.assertIs(run.efm_continue(self.x, self.end, self.state, 4, 1, self.sdir, self.center),
                          stage.return_value)

        backend.solve.assert_called_once()
        request, = backend.solve.call_args.args
        self.assertEqual(request.coords, tuple(self.problem.coords))
        self.assertEqual(request.x, tuple(self.x[c] for c in self.problem.coords))
        self.assertEqual(request.center, self.sdir / "sdp" / "c")
        self.assertEqual(request.neighbors, tuple(self.sdir / "sdp" / f"plus_{i}" for i in range(len(request.x))))
        self.assertEqual((request.out_dir, request.checkpoint, request.log),
                         (out, run.ck, self.root / "steps" / "1-efm" / "dynamical_sdp"))
        self.assertEqual((request.precision, request.gap_threshold), (self.state["precision"], "1e-40"))
        self.assertEqual(skydive.frac(request.gap_upper_limit), skydive.frac("1e-41"))
        self.assertEqual((request.procs, request.total_iterations, request.first_call, request.boundary_direction),
                         (4, 97, False, None))
        self.assertFalse(request.read_stderr)
        self.assertTrue(previous.is_file())
        self.assertIs(stage.call_args.args[-1], extra)
        self.assertEqual(stage.call_args.kwargs["extra"]["iterations"], 4)

    def test_nonzero_exit_with_fatal_stderr_and_new_checkpoint(self):
        run = skydive.Run(self.problem, self.site, self.node, self.root)
        logs = self.root / "steps" / "1"
        logs.mkdir(parents=True)
        self.sdir.mkdir()
        sdps = {name: self.sdir / "sdp" / name for name in ("c", "plus_0", "plus_1", "plus_2")}

        def sigterm(site, node, procs, center, neighbors, out, ck, solver, dynamical, state, log, program=None):
            out.mkdir()
            (out / "out.txt").write_text('terminateReason = "SIGTERM signal received";\n')
            log.with_suffix(".err").write_text("Cholesky factorization error\n")
            ck.mkdir(exist_ok=True)
            (ck / "checkpoint.json").write_text('{"current":1,"backup":0}')
            (ck / "checkpoint_1_0").write_bytes(bytes(16))  # one empty matrix block
            (ck / "block_timings").write_text("1\n")
            return 143

        with mock.patch.object(execute, "run_dynamical_sdp", sigterm), \
                mock.patch.object(run, "make_pmps", return_value=(self.sdir, logs, {"c": self.center})), \
                mock.patch.object(run, "build_sdps", return_value=sdps), mock.patch.object(run, "efm_stage") as stage:
            dive, *_ = run.step(1, self.x, self.state, 1)
            self.assertIn("failed: dynamical_sdp exit 143: Cholesky factorization error", dive.reason)
            self.assertTrue((run.ck / "kept" / "1" / "checkpoint_1_0").exists())
            self.assertIsNone(run.solve_generations)
            run.efm_continue(self.x, self.end, self.state, 1, 1, self.sdir, self.center)
            self.assertEqual(stage.call_args.args[-1].reason, "unfinished: SIGTERM signal received")


class ReplayCheckpoint(RecordedSkydiveCase):
    def test_replay_preserves_live_generations_and_pending_receipt(self):
        request = self.local_request(STEP)
        ck = request.checkpoint
        ck.mkdir()
        (ck / "block_timings").write_text("1\n")
        (self.root / "solves.jsonl").write_text('{"step": 1}\n')
        # The log ends at record 1 (512 bits). Record 2 was saved before its log append.
        for generation, bits in ((1, 512), (2, request.precision)):
            (ck / "checkpoint.json").write_text(json.dumps({"current": generation, "backup": generation - 1}))
            layout = {"nodes": [self.node.host], "ppn": request.procs, "node_type": self.node.node_type,
                      "precision": bits}
            for name in execute.rank_files(layout, generation):
                (ck / name).write_bytes(bytes(16))  # one empty matrix block
            execute.keep_generation(ck, generation, layout)
        (ck / "kept" / "2" / "solve.json").write_bytes((STEP / "solve.json").read_bytes())

        def contents():
            return {p.relative_to(ck): p.read_bytes() for p in ck.rglob("*") if p.is_file()}

        before = contents()
        replay = ReplayBackend(STEP, self.caps, from_receipt=True)
        with mock.patch.object(execute, "run_dynamical_sdp", side_effect=AssertionError("launched CPU solver")):
            _, result = self.run_step(STEP, request, replay)
        self.assertEqual((result.dive.verdict, result.dive.iterations), ("stepped", 147))
        self.assertEqual(contents(), before)
