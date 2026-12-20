"""Synthetic solver runs. Real request, journal, receipt, exit and restart checks."""
import hashlib
import json
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bootlab import execute, feasibility, inputs, pmp, search  # noqa: E402


class PointHistory(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "runs" / "sample"
        shutil.copytree(ROOT / "examples/ising", self.path)
        card = (self.path / "run-feasibility.toml").read_text()
        (self.path / "run.toml").write_text(card.replace('objective-feasibility.toml', 'objective.toml'))
        shutil.copyfile(self.path / "objective-feasibility.toml", self.path / "objective.toml")
        image = self.root / "sif"
        image.write_bytes(b"test")
        self.site = execute.Site("test", str(image), [str(self.path.parent)], "gen", "", str(self.path.parent),
                                 "convert", "dynamic", 0, self.root / "bench")
        self.node = execute.Node("test", "cpu", 1, 4096)
        self.node.launcher = "local"
        self.reason = "primal feasible jump detected"
        self.code, self.complete = 0, True
        self.calls = []
        self.enterContext(patch.object(pmp, "generate"))
        self.enterContext(patch.object(pmp, "pmp_lists", return_value={}))
        self.enterContext(patch.object(execute, "build_sdps", side_effect=self.build))
        self.enterContext(patch.object(execute, "run_sdpb", side_effect=self.solve))
        self.enterContext(patch.object(execute, "discard_step"))
        self.enterContext(patch.object(feasibility.report, "emit"))

    def build(self, site, node, lists, directory, *args):
        path = directory / "p"
        path.mkdir(parents=True)
        (path / "objectives.json").write_text('{"b":[0]}')
        (path / "block_info_0.json").touch()
        return {"p": path}, []

    def solve(self, site, node, program, procs, sdp, out, ck, args, log):
        self.calls.append(args)
        (ck / "checkpoint.json").write_text(json.dumps(
            {"current": 1, "options": {"precision": "785", "sdpDir": str(sdp)}}))
        (ck / "checkpoint_1_0").write_bytes(struct.pack("<qq", 0, 0))
        text = f'terminateReason = "{self.reason}";\n'
        if self.complete:
            text += ("primalObjective = 0;\ndualObjective = 0;\ndualityGap = 0;\n"
                     "primalError = 0;\ndualError = 0;\nSolver runtime = 1;\n")
        (out / "out.txt").write_text(text)
        return self.code

    def driver(self, scratch="job1"):
        work = self.root / scratch / self.path.name
        work.mkdir(parents=True, exist_ok=True)
        return feasibility.Run(inputs.load(self.path / "run.toml"), self.site, self.node, self.path, work)

    def test_cross_run_and_legacy_spectrum_mismatch(self):
        self.assertEqual(self.driver().run()["status"], "done")
        first = self.path
        self.path = first.with_name("other")
        shutil.copytree(first, self.path, ignore=shutil.ignore_patterns(
            "points*", "queue.jsonl", "checkpoint", "feasibility-inputs.json"))
        self.driver().freeze_inputs()
        shutil.copytree(first / "points", self.path / "points")
        shutil.copyfile(first / "points.jsonl", self.path / "points.jsonl")
        with self.assertRaisesRegex(ValueError, "different inputs"):
            self.driver().run()
        self.path = first
        identity = first / "feasibility-inputs.json"
        legacy = json.loads(identity.read_text())
        del legacy["run_id"]
        legacy["site_environment"] = feasibility._environment(self.driver().site)
        journal = first / "points.jsonl"
        rows = search.read_log(journal)
        for row in rows:
            del row["inputs_sha256"], row["programs"]
            receipt = first / row["output"] / "receipt.json"
            old = json.loads(receipt.read_text())
            del old["inputs_sha256"]
            receipt.write_text(json.dumps(old))
        journal.write_text("".join(json.dumps(r) + "\n" for r in rows))
        identity.write_text(json.dumps(legacy))
        self.assertEqual(self.driver("job2").run()["status"], "done")
        spectrum = first / "spectrum.toml"
        spectrum.write_text(spectrum.read_text().replace('delta   = "3"', 'delta   = "4"', 1))
        legacy["spectrum.toml"] = hashlib.sha256(spectrum.read_bytes()).hexdigest()
        identity.write_text(json.dumps(legacy))
        with self.assertRaisesRegex(ValueError, "frozen problem"):
            self.driver().run()
        self.assertEqual(len(self.calls), 2)

    def test_bad_interrupts_never_supply_checkpoints(self):
        self.reason = "maxRuntime exceeded"
        for code, complete in [(0, False), (15, False), (15, True), (1, True)]:
            self.code, self.complete = code, complete
            self.assertEqual(self.driver().run()["status"], "failed")
            receipt = self.path / f"points/0/{len(self.calls)}/receipt.json"
            self.assertNotIn("checkpoint", json.loads(receipt.read_text()))
        self.assertTrue(all("--initialCheckpointDir" not in args for args in self.calls))

    def test_bad_receipt_or_moved_scratch_goes_cold(self):
        self.reason = "maxRuntime exceeded"
        self.assertEqual(self.driver().run()["status"], "unfinished")
        path = self.path / "points/0/1/receipt.json"
        receipt = json.loads(path.read_text())
        self.assertIn("checkpoint", receipt)
        path.write_text(json.dumps(dict(receipt, solver=None)))
        self.assertEqual(self.driver().run()["status"], "unfinished")
        self.assertEqual(self.driver("job2").run()["status"], "unfinished")
        self.assertTrue(all("--initialCheckpointDir" not in args for args in self.calls))

    def test_missing_attempt_directory_retries_in_fresh_paths(self):
        self.reason = "maxRuntime exceeded"
        self.assertEqual(self.driver().run()["status"], "unfinished")
        shutil.rmtree(self.path / "points/0/1")
        self.assertEqual(self.driver().run()["status"], "unfinished")
        self.assertNotIn("--initialCheckpointDir", self.calls[-1])
        self.assertTrue((self.path / "points/0/2/receipt.json").is_file())

    def test_spectrum_changed_between_load_and_freeze(self):
        driver = self.driver()
        spectrum = self.path / "spectrum.toml"
        spectrum.write_text(spectrum.read_text().replace('delta   = "3"', 'delta   = "4"', 1))
        with self.assertRaisesRegex(ValueError, "before execution"):
            driver.run()
        self.assertFalse(self.calls)

    def test_generator_model_must_include_sigma_override(self):
        card = self.path / "run.toml"
        card.write_text(card.read_text().replace('"jump"', '"sign"'))
        (self.path / "objective.toml").write_text(
            'format = "bootlab-objective/1"\nkind = "navigator"\n[sigma]\ncoeff = "2"\n')
        with self.assertRaisesRegex(SystemExit, "generator's model"):
            self.driver().run()
        self.assertFalse(self.calls)

    def test_restart_source_and_completed_replay(self):
        self.reason, self.code = "SIGTERM signal received", 15
        self.assertEqual(self.driver().run()["status"], "unfinished")
        self.reason, self.code = "dual feasible jump detected", 0
        self.assertEqual(self.driver().run()["excluded"], [0, 1])
        self.assertIn("--initialCheckpointDir", self.calls[1])
        self.assertEqual(self.driver("job2").run()["status"], "done")
        journal = self.path / "points.jsonl"
        rows = search.read_log(journal)
        rows[1]["source_generation"] += 1
        journal.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaises(ValueError):
            self.driver().run()
        self.assertEqual(len(self.calls), 3)

    def test_slurm_limit_rechecked_at_launch(self):
        self.node.launcher = "slurm"
        with (self.path / "run.toml").open("a") as card:
            card.write("\n[solver]\nmaxRuntime = 99\n")
        with patch.object(execute, "job_seconds_left", side_effect=[950, 899]):
            self.assertEqual(self.driver().run()["status"], "unfinished")
        args, = self.calls
        self.assertEqual(args[args.index("--maxRuntime") + 1], "50")

    def test_failed_exit_cannot_be_relabelled(self):
        self.code = 1
        self.assertEqual(self.driver().run()["status"], "failed")
        journal = self.path / "points.jsonl"
        row, = search.read_log(journal)
        row.update(exit_code=0, verdict="allowed", reason=self.reason)
        journal.write_text(json.dumps(row) + "\n")
        with self.assertRaisesRegex(ValueError, "receipt"):
            self.driver().run()
        self.assertEqual(len(self.calls), 1)

    def test_missing_restart_ancestor_forces_cold_retry(self):
        self.reason = "maxRuntime exceeded"
        for _ in range(2):
            self.assertEqual(self.driver().run()["status"], "unfinished")
        journal = self.path / "points.jsonl"
        journal.write_text(journal.read_text().splitlines(True)[1])
        self.assertEqual(self.driver().run()["status"], "unfinished")
        self.assertIn("--initialCheckpointDir", self.calls[1])
        self.assertNotIn("--initialCheckpointDir", self.calls[2])

    def test_model_edit_during_generation_and_modified_journal(self):
        model = self.path / "model.json"
        original = model.read_bytes()
        with patch.object(pmp, "generate", side_effect=lambda *a: model.write_bytes(b"{}")):
            self.assertEqual(self.driver().run()["status"], "failed")
        self.assertFalse(self.calls)
        model.write_bytes(original)
        journal = self.path / "points.jsonl"
        with patch.object(feasibility.report, "emit", side_effect=lambda *a: journal.write_bytes(b"")):
            with self.assertRaisesRegex(ValueError, "journals changed"):
                self.driver().run()
