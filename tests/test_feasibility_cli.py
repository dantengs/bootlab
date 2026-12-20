"""CLI point-table integration with external programs replaced (not physics data)."""
import json
import os
import shutil
import subprocess
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bootlab import cli, execute, feasibility, pmp  # noqa: E402


class FeasibilityCLI(unittest.TestCase):
    def test_point_table_rejected_by_skydive_only_commands_before_site_lookup(self):
        card = ROOT / "examples/ising/run-feasibility.toml"
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(execute, "load_site") as site:
            run = cli._new_run_dir(cli.inputs.load(card), SimpleNamespace(runs=temp))
            for args in (["bench", str(card), "--dry"], ["bench", str(card)], ["bench", "run", str(card)],
                         ["regress", "run", str(card)], ["regress", "check", str(run)],
                         ["efm", "submit", str(run), "--dry"], ["efm", "run", str(run)]):
                with self.subTest(args=args), self.assertRaisesRegex(SystemExit, "Skydive"):
                    cli.main(args)
            site.assert_not_called()

    @unittest.skipUnless(os.name == "posix", "feasibility run locks use POSIX flock")
    def test_linked_lock_output_or_point_directory_stops_before_scratch(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(execute, "choose_scratch") as choose:
            run = Path(temp)
            outside = run / "outside"
            outside.write_text("original")
            node = execute.Node("test", "test", 4, 4096)
            for name in (".feasibility.lock", "result.json.new", "summary.md", "driver.pid",
                         "checkpoint", "points/0"):
                path = run / name
                path.parent.mkdir(exist_ok=True)
                if name in ("checkpoint", "points/0"):
                    path.symlink_to(run, target_is_directory=True)
                else:
                    path.hardlink_to(outside)
                with self.subTest(name=name), self.assertRaises(ValueError):
                    cli.run_feasibility(None, None, node, run)
                path.unlink()
            self.assertEqual(outside.read_text(), "original")
            choose.assert_not_called()

    def test_legacy_site_pair_and_explicit_cross_check(self):
        problem = SimpleNamespace(run={"feasibility": {}})
        site = SimpleNamespace(pmp2sdp="custom-converter", sdpb="custom-solver")
        sky = ("pmp2sdp_3.0sky", "sdpb_3.0sky")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "feasibility-inputs.json"
            path.write_text(json.dumps(vars(site)))
            self.assertEqual(feasibility.programs(problem, site, temp), ("custom-converter", "custom-solver"))
            path.write_text(json.dumps(dict(pmp2sdp=sky[0], sdpb=sky[1])))
            self.assertEqual(feasibility.programs(problem, site, temp), sky)
            problem.run["feasibility"]["sdpb_version"] = "3.0sky"
            self.assertEqual(feasibility.programs(problem, site), sky)
            self.assertEqual(feasibility.programs(problem, site, temp), sky)
            problem.run["feasibility"].clear()
            for solver in ("sdpb_3.1.0", "/tmp/other"):
                path.write_text(json.dumps(dict(pmp2sdp=sky[0], sdpb=solver)))
                with self.assertRaisesRegex(SystemExit, "solver changed"):
                    feasibility.programs(problem, site, temp)

    def test_submit_resume_selects_point_table_and_rejects_mode_change(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            card = root / "inputs"
            shutil.copytree(ROOT / "examples" / "ising", card)
            site = SimpleNamespace(runs=str(root), launcher="local")
            with mock.patch.object(cli.execute, "site_name"), mock.patch.object(cli.execute, "load_site", return_value=site), \
                    mock.patch.object(cli, "local_submit") as submit:
                problem = cli.inputs.load(card / "run-feasibility.toml")
                run = cli._new_run_dir(problem, site)
                args = SimpleNamespace(target=run, resume=True, dry=True)
                (run / "queue.jsonl").touch()
                with self.assertRaisesRegex(SystemExit, "no input identity"):
                    cli.cmd_submit(args)
                (run / "feasibility-inputs.json").write_text(json.dumps(
                    {"pmp2sdp": "pmp2sdp_3.0sky", "sdpb": "sdpb_3.0sky"}))
                cli.cmd_submit(args)
                self.assertEqual(submit.call_args.args[1:4], ("resume", run, True))
                (run / "solves.jsonl").touch()
                with self.assertRaisesRegex(SystemExit, "cannot switch"):
                    cli.cmd_submit(args)
                with self.assertRaisesRegex(SystemExit, "cannot switch"):
                    cli.run_identity.check_mode(SimpleNamespace(run={"skydive": {}}), run)
                submit.assert_called_once()

    @unittest.skipUnless(os.name == "posix", "feasibility run locks use POSIX flock")
    def test_run_lock_excludes_other_driver_and_releases_on_exception(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            node = execute.Node("test", "test", 4, 4096)
            with cli.feasibility_lock(run):
                child = subprocess.run([sys.executable, "-c",
                                        "import fcntl, sys; f = open(sys.argv[1], 'a+'); "
                                        "fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)",
                                        str(run / ".feasibility.lock")], capture_output=True)
                self.assertNotEqual(child.returncode, 0)
                with mock.patch.object(execute, "choose_scratch") as choose:
                    with self.assertRaisesRegex(SystemExit, "already holds"):
                        cli.run_feasibility(None, None, node, run)
                    choose.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "test exception"):
                with cli.feasibility_lock(run):
                    raise RuntimeError("test exception")
            with cli.feasibility_lock(run):
                pass

    def test_run_resume_and_frozen_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            card = root / "inputs"
            shutil.copytree(ROOT / "examples" / "ising", card)
            image = root / "image.sif"
            image.write_bytes(b"synthetic image")
            site = execute.Site("test", str(image), [str(root)], "generator", str(root / "scratch"),
                                str(root), "pmp2sdp", "dynamical", 0, root / "bench")
            node = execute.Node("test", "test", 4, 4096)
            calls = []
            solver_args = []
            solver_sdps = []

            def generate(site, node, request, log, **kwargs):
                p = request.parent / "p"
                p.mkdir()
                (p / "pmp.nsv").write_text("")

            def build(site, node, lists, root, *args, **kwargs):
                self.assertEqual(site.pmp2sdp, "pmp2sdp_3.1.0")
                d = root / "p"
                d.mkdir(parents=True)
                (d / "objectives.json").write_text('{"b":[0]}')
                (d / "block_info_0.json").touch()
                (d / "control.json").write_text(json.dumps({"command": str(d)}))
                return {"p": d}, []

            def solve(site, node, program, procs, sdp, out, ck, args, log):
                self.assertEqual(program, "sdpb_3.1.0")
                calls.append(out.parent.name)
                solver_args.append(args)
                solver_sdps.append(sdp)
                reason = "maxRuntime exceeded" if len(calls) <= 2 else "primal feasible jump detected"
                if len(calls) <= 2:
                    (ck / "block_timings").write_text("1\n")
                    (ck / "checkpoint.json").write_text(json.dumps(
                        {"current": 1, "options": {"precision": "785", "sdpDir": str(sdp)}}))
                    for i in range(procs):
                        (ck / f"checkpoint_1_{i}").write_bytes(struct.pack('<qq', 0, 0))
                (out / "out.txt").write_text(f'terminateReason = "{reason}";\nprimalObjective = 0;\n'
                                             'dualObjective = 0;\ndualityGap = 0;\nprimalError = 0;\n'
                                             'dualError = 0;\nSolver runtime = 1;\n')
                return 0

            with mock.patch.object(cli.execute, "site_name", return_value="test"), \
                 mock.patch.object(cli.execute, "load_site", return_value=site), \
                 mock.patch.object(cli, "here", return_value=node), \
                 mock.patch.object(cli.execute, "choose_scratch", side_effect=lambda s, n, d: (root / "scratch", False, [])), \
                 mock.patch.object(cli.execute, "prepare_scratch"), \
                 mock.patch.object(cli.execute, "discard_step"), \
                 mock.patch.object(cli.execute, "job_seconds_left", return_value=3600), \
                 mock.patch.object(pmp, "generate", side_effect=generate), \
                 mock.patch.object(execute, "build_sdps", side_effect=build), \
                 mock.patch.object(execute, "run_sdpb", side_effect=solve):
                run = cli.cmd_run(SimpleNamespace(run_toml=card / "run-feasibility.toml"))
                result = json.loads((run / "result.json").read_text())
                self.assertEqual(result["status"], "unfinished")
                self.assertEqual((site.pmp2sdp, site.sdpb, site.dynamical_sdp), ("pmp2sdp", "sdpb_3.0sky", "dynamical"))
                frozen = run / "run.toml"
                original = frozen.read_bytes()
                frozen.write_bytes(original.replace(b"[feasibility]", b'[feasibility]\nsdpb_version = "3.0sky"'))
                with self.assertRaisesRegex(SystemExit, "solver changed"):
                    cli.cmd_resume(SimpleNamespace(run_dir=run))
                self.assertEqual(len(calls), 1)
                frozen.write_bytes(original)
                identity = run / "feasibility-inputs.json"
                original = identity.read_bytes()
                identity.write_bytes(original.replace(b"3.1.0", b"3.0sky"))
                with self.assertRaisesRegex(ValueError, "point programs"):
                    cli.cmd_resume(SimpleNamespace(run_dir=run))
                self.assertEqual(len(calls), 1)
                identity.write_bytes(original)
                cli.cmd_resume(SimpleNamespace(run_dir=run))
                result = json.loads((run / "result.json").read_text())
                self.assertEqual(result["status"], "unfinished")
                cli.cmd_resume(SimpleNamespace(run_dir=run))
                result = json.loads((run / "result.json").read_text())
                self.assertEqual(result["allowed"], [0, 1])
                self.assertEqual(len(calls), 4)
                self.assertIn("--initialCheckpointDir", solver_args[1])
                self.assertEqual(solver_sdps[0], solver_sdps[1])
                self.assertIn("--initialCheckpointDir", solver_args[2])
                self.assertEqual(solver_sdps[0], solver_sdps[2])
                rows = [json.loads(line) for line in (run / "points.jsonl").read_text().splitlines()]
                self.assertEqual((rows[1]["start"], rows[1]["source_attempt"], rows[1]["source_generation"]),
                                 ("resume", 1, 1))
                self.assertEqual((rows[2]["start"], rows[2]["source_attempt"], rows[2]["sdp_source_attempt"]),
                                 ("resume", 2, 1))
                self.assertNotIn("--initialCheckpointDir", solver_args[3])
                output = run / "points" / "0" / "3" / "out.txt"
                original = output.read_bytes()
                output.write_bytes(original.replace(b"primal feasible", b"dual feasible"))
                with self.assertRaises(ValueError):
                    cli.cmd_resume(SimpleNamespace(run_dir=run))
                output.write_bytes(original)
                request = run / "points" / "0" / "3" / "request.json"
                original_request = request.read_bytes()
                request.write_bytes(original_request.replace(b"0.5181", b"0.5182"))
                with self.assertRaises(ValueError):
                    cli.cmd_resume(SimpleNamespace(run_dir=run))
                request.write_bytes(original_request)
                self.assertEqual(len(calls), 4)
                image.write_bytes(b"changed")
                with self.assertRaises(SystemExit):
                    cli.cmd_resume(SimpleNamespace(run_dir=run))
                self.assertEqual(len(calls), 4)
