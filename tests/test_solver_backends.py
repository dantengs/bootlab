"""Exercise the normal Run.step dispatch on two recorded 785-bit Ising calls."""
import shlex
import shutil
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest import mock

from test_solver_contract import OPTIMUM, ROOT, STEP, flag_values, read_json
from bootlab import execute, inputs, skydive
from bootlab.replay_backend import ReplayBackend, recorded_request
from bootlab.solver_backends import SdpbCpuBackend
from bootlab.solver_contract import Capabilities


class RecordedSkydiveCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.site = execute.load_site("lab", ROOT / "tests" / "fixtures")
        self.node = execute.Node("node", "amd1", 128, 253099)
        self.problem = inputs.load(ROOT / "examples" / "ising" / "run.toml")
        self.caps = Capabilities.current_single_mu("0.1")

    def local_request(self, case):
        """Rebase the recorded files onto this run's temporary scratch and checkpoint."""
        saved = read_json(case / "solve.json")
        old = recorded_request(case)
        old_step = old.out_dir.parent
        step = self.root / "scratch" / old_step.name
        logs = self.root / "steps" / str(saved["call"]["step"])
        logs.mkdir(parents=True)
        step.mkdir(parents=True)
        return replace(old, center=step / old.center.relative_to(old_step),
                       neighbors=tuple(step / p.relative_to(old_step) for p in old.neighbors),
                       out_dir=step / old.out_dir.name, checkpoint=self.root / old.checkpoint.name,
                       log=logs / old.log.name)

    def run_step(self, case, expected, backend=None):
        call = read_json(case / "solve.json")["call"]
        run = skydive.Run(self.problem, self.site, self.node, self.root, self.root / "scratch", backend=backend)
        self.assertIsInstance(run.backend, type(backend) if backend is not None else SdpbCpuBackend)
        step = expected.out_dir.parent
        sdps = {p.name: p for p in (expected.center, *expected.neighbors)}
        pmp = {"c": step / "pmp" / "pmp.nsv"}
        point = dict(reversed(list(zip(call["coords"], call["x"]))))
        calls = []
        solve = type(run.backend).solve

        def capture(selected, request):
            result = solve(selected, request)
            calls.append((request, result))
            return result

        with mock.patch.object(run, "make_pmps", return_value=(step, expected.log.parent, pmp)), \
                mock.patch.object(run, "build_sdps", return_value=sdps), \
                mock.patch.object(execute, "job_seconds_left", return_value=900 + int(expected.solver["maxRuntime"])), \
                mock.patch.object(type(run.backend), "solve", capture):
            dive, procs, seconds, sdir, center = run.step(call["step"], point, call["state"], expected.procs)
        self.assertEqual(len(calls), 1)
        self.assertEqual((dive, procs, sdir, center), (calls[0][1].dive, expected.procs, step, pmp["c"]))
        self.assertIn("dive", seconds)
        self.assertIsNone(run.solve_generations)
        return calls[0]

    def use_optimum_card(self):
        # The optimal case used a different box, stopping rule and source label from the stepped case.
        self.problem.run["skydive"].update(box_min=["0.517", "1.2", "0.90"], gap_threshold_tighten=False)
        self.problem.run["solver"]["dualityGapThreshold"] = "1e-15"
        self.problem.model["source"] = (OPTIMUM / "model-source.txt").read_text().strip()
        self.assertEqual(skydive.solve_inputs(self.problem), read_json(OPTIMUM / "solve.json")["call"]["inputs"])


class SolverBackends(RecordedSkydiveCase):
    def test_stepped_replay_requires_the_recorded_request(self):
        request = self.local_request(STEP)
        replay = ReplayBackend(STEP, self.caps, from_receipt=True)
        gradient = request.prev_gradient.copy()
        mantissa, e, exponent = gradient[0].partition("e")
        gradient[0] = mantissa[:-1] + ("1" if mantissa[-1] == "0" else "0") + e + exponent
        with mock.patch.object(execute, "run_dynamical_sdp", side_effect=AssertionError("unexpected solver launch")):
            for wrong in (replace(request, neighbors=request.neighbors[::-1]), replace(request, prev_gradient=gradient)):
                with self.assertRaises(ValueError):
                    replay.solve(wrong)
            _, result = self.run_step(STEP, request, replay)
        dive = result.dive
        self.assertEqual(asdict(dive), read_json(STEP / "solve.json")["dive"])
        self.assertEqual((request.total_iterations, dive.iterations, dive.verdict), (144, 147, "stepped"))
        next_argv = shlex.split((STEP / "next-dynamical_sdp.cmd").read_text())
        self.assertEqual(dive.ext_step, flag_values(next_argv, "--prevExternalStep", 3))
        self.assertEqual(dive.gradient, flag_values(next_argv, "--prevGradientBFGS", 3))
        self.assertEqual([v for row in dive.hessian for v in row], flag_values(next_argv, "--prevHessianBFGS", 9))

    def test_replay_rejects_a_changed_run_card_option(self):
        self.use_optimum_card()
        request = self.local_request(OPTIMUM)
        command = shlex.split((OPTIMUM / "dynamical_sdp.cmd").read_text())
        self.assertEqual(flag_values(command, "--finiteDualityGapTarget"), ["0"])
        self.problem.run["dynamical"]["finiteDualityGapTarget"] = "1e-8"
        replay = ReplayBackend(OPTIMUM, self.caps)
        with mock.patch.object(execute, "run_dynamical_sdp", side_effect=AssertionError("unexpected solver launch")), \
                self.assertRaisesRegex(ValueError, "dynamical|finiteDualityGapTarget"):
            self.run_step(OPTIMUM, request, replay)

    def test_optimal_cpu_delegate_and_replay_return_the_same_result(self):
        self.use_optimum_card()
        request = self.local_request(OPTIMUM)
        replay = ReplayBackend(OPTIMUM, self.caps)
        with mock.patch.object(execute, "run_dynamical_sdp", side_effect=AssertionError("unexpected solver launch")):
            replay_input, recorded = self.run_step(OPTIMUM, request, replay)

        command = shlex.split((OPTIMUM / "dynamical_sdp.cmd").read_text())
        solver_argv = command[command.index("--sdpDir") - 1:]
        nsv = request.out_dir.parent / "new_sdp_dirs.nsv"
        for flag, local in (("--sdpDir", request.center), ("--newSdpDirs", nsv),
                            ("--outDir", request.out_dir), ("--checkpointDir", request.checkpoint)):
            solver_argv[solver_argv.index(flag) + 1] = str(local)

        def recorded_process(site, node, argv, ntasks, cpus, mem_mb, mpi, log, hosts):
            self.assertEqual([str(a) for a in argv], solver_argv)
            self.assertEqual((ntasks, mpi, log), (request.procs, True, request.log))
            self.assertEqual(nsv.read_bytes(), b"".join(str(p).encode() + b"\0" for p in request.neighbors))
            shutil.copytree(OPTIMUM / "out", request.out_dir)
            for suffix in (".out", ".err"):
                shutil.copy((OPTIMUM / "dynamical_sdp").with_suffix(suffix), log.with_suffix(suffix))
            return mock.Mock(wait=mock.Mock(return_value=read_json(OPTIMUM / "call.json")["exit_code"]))

        with mock.patch.object(execute, "launch", side_effect=recorded_process) as launch:
            cpu_input, cpu = self.run_step(OPTIMUM, request)
        launch.assert_called_once()
        self.assertEqual(cpu_input, replay_input)
        self.assertEqual(recorded.replay["job"], 2)
        self.assertEqual(cpu, replace(recorded, replay=None))
        self.assertEqual(asdict(cpu.dive), read_json(OPTIMUM / "solve.json")["dive"])
        raw = execute.read_kv(OPTIMUM / "out" / "out.txt")
        self.assertEqual((cpu.exit_code, cpu.dive.verdict, cpu.dive.iterations), (0, "optimal", 679))
        self.assertEqual((cpu.terminate_reason, cpu.primal_error, cpu.dual_error),
                         (raw["terminateReason"], raw["primalError"], raw["dualError"]))
        self.assertEqual((cpu.effective.precision, cpu.effective.gap_threshold, cpu.effective.sizing_gap),
                         (785, "1e-15", raw["dualityGap"]))
        self.assertEqual((cpu.effective.primal_error_threshold, cpu.effective.dual_error_threshold), ("1e-12", "1e-12"))
