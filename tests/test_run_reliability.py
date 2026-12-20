"""Regression checks for shared run directories and new-card parsing."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from bootlab import cli, execute, inputs

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
DEMO = EXAMPLES.parent / "tests/fixtures/runs/builtin-demo"


class RunReliability(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ising = shutil.copytree(EXAMPLES / "ising", self.root / "ising")
        self.card = self.ising / "run.toml"

    def test_duplicate_model_coordinates_before_mapping_or_fixing(self):
        model = self.ising / "model.json"
        data = json.loads(model.read_text())
        data["externals"][1]["delta"] = "deltaSig"
        model.write_text(json.dumps(data))
        source = self.card.read_text().replace("deltaEps", "deltaSig")
        for control in ("", "dual_mu = false"):
            self.card.write_text(source.replace("[skydive]", "[skydive]\n" + control))
            for fresh in (True, False):
                with self.subTest(control=control, fresh=fresh), self.assertRaisesRegex(SystemExit, "unique"):
                    inputs.load(self.card, fresh=fresh)
        self.card.write_text(source.replace("[coords]", '[coords]\nfixed = {deltaSig = "0.519"}'))
        with self.assertRaisesRegex(SystemExit, "unique"):
            inputs.load(self.card)

    def test_duplicate_builtin_coordinates(self):
        j = shutil.copytree(DEMO, self.root / "builtin-demo")
        model = j / "model.json"
        data = json.loads(model.read_text())
        data["coordinates"] = ["x", "x"]
        model.write_text(json.dumps(data))
        for filename in ("run.toml", "skydive.toml"):
            with self.subTest(card=filename), self.assertRaisesRegex(SystemExit, "unique"):
                inputs.load(j / filename, fresh=True)

    def test_bench_loads_the_same_new_card_as_run(self):
        source = self.card.read_text()
        for control in ('dual_mu_profile = "batched"', "sparse_perturbations = true", "dual_mu = false"):
            self.card.write_text(source.replace("[skydive]", "[skydive]\n" + control))
            for args in (["run", self.card], ["bench", self.card, "--dry"], ["bench", "run", self.card]):
                with self.subTest(args=args, control=control), \
                        mock.patch.object(inputs, "require_run", wraps=inputs.require_run) as check, \
                        mock.patch.object(execute, "site_name", side_effect=InterruptedError):
                    with self.assertRaises(InterruptedError):
                        cli.main(list(map(str, args)))
                    self.assertEqual(check.call_args.args[0].run, inputs.load(self.card, fresh=True).run)

    def test_bench_validates_the_selected_site_before_entering_a_job(self):
        with mock.patch.object(execute, "site_name", return_value="lab"), \
                mock.patch.object(execute, "load_site", return_value=SimpleNamespace()), \
                mock.patch.object(cli, "here", side_effect=AssertionError("missing solver ignored")):
            for args in (["bench", str(self.card), "--dry"], ["bench", "run", str(self.card)]):
                with self.subTest(args=args), self.assertRaisesRegex(SystemExit, "dual_mu_optimized_solver"):
                    cli.main(args)

    def test_second_driver_cannot_reopen_active_lock(self):
        with cli.run_lock(self.root):
            with self.assertRaisesRegex(SystemExit, "already holds"), cli.run_lock(self.root):
                self.fail("run lock acquired twice")
        with cli.run_lock(self.root):
            pass

    @unittest.skipUnless(os.name == "posix", "cross-process flock")
    def test_slurm_resumes_reject_second_writer_before_history_or_scratch(self):
        import fcntl
        for example in (EXAMPLES / "ising", DEMO):
            name = example.name
            d = shutil.copytree(example, self.root / ("run-" + name))
            journal = d / "solves.jsonl"
            journal.write_bytes(b'{"step":1}\n{"step":2}\n')
            result = d / "result.json"
            result.write_bytes(b'{"steps":2}')
            with self.subTest(name=name), (d / ".run.lock").open("ab") as lock, \
                    mock.patch.object(execute, "site_name", return_value="lab"), \
                    mock.patch.object(execute, "load_site", return_value=SimpleNamespace()), \
                    mock.patch.object(cli, "here", return_value=SimpleNamespace(launcher="slurm")), \
                    mock.patch.object(cli.skydive, "read_records", side_effect=AssertionError("read during write")), \
                    mock.patch.object(cli, "run_scan", side_effect=AssertionError("second scan")):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(SystemExit, "already holds"):
                    cli.main(["resume", str(d)])
                self.assertEqual(journal.read_bytes(), b'{"step":1}\n{"step":2}\n')
                self.assertEqual(result.read_bytes(), b'{"steps":2}')

    @unittest.skipUnless(os.name == "posix", "cross-process flock")
    def test_fresh_run_and_resume_hold_lock_and_release_on_failure(self):
        import fcntl
        site = SimpleNamespace(runs=self.root / "runs")
        def active(problem, site, node, d, how):
            self.assertTrue((d / ".run.lock").is_file())
            child = subprocess.run([sys.executable, "-c",
                                    "import sys, fcntl\nwith open(sys.argv[1], 'ab') as f:\n"
                                    " try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
                                    " except BlockingIOError: sys.exit(7)", str(d / ".run.lock")])
            self.assertEqual(child.returncode, 7)
            raise InterruptedError
        with mock.patch.object(execute, "site_name", return_value="lab"), \
                mock.patch.object(execute, "load_site", return_value=site), \
                mock.patch.object(cli, "here", return_value=SimpleNamespace(launcher="slurm")), \
                mock.patch.object(cli, "run_scan", side_effect=active):
            with self.assertRaises(InterruptedError):
                cli.main(["run", str(DEMO / "run.toml")])
            d, = site.runs.iterdir()
            with self.assertRaises(InterruptedError):
                cli.main(["resume", str(d)])
            with (d / ".run.lock").open("ab") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
