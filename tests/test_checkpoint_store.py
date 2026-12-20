"""Failure and retry at the boundary between a retained record and the active Elemental generation."""
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bootlab import cli, execute, inputs, precision, skydive
from bootlab.checkpoint_store import CheckpointStore


class CheckpointRecovery(unittest.TestCase):
    layout = {"nodes": ["nodea-1"], "node_type": "amd1", "ppn": 2}

    def setUp(self):
        self.run_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ck = self.run_dir / "checkpoint"
        self.ck.mkdir()
        self.rank = (ROOT / "tests" / "fixtures" / "checkpoint-384").read_bytes()

    def save(self, generation):
        for rank in range(self.layout["ppn"]):
            (self.ck / f"checkpoint_{generation}_{rank}").write_bytes(self.rank)
        (self.ck / "block_timings").write_text(f"{generation}\n")
        (self.ck / "checkpoint.json").write_text(json.dumps({"current": generation, "backup": generation - 1}))

    def files(self):
        return {p.relative_to(self.run_dir): (p.stat().st_ino, hashlib.sha256(p.read_bytes()).digest())
                for p in self.run_dir.rglob("*") if p.is_file()}

    def test_restore_only_owns_local_records(self):
        for k, g in [(2, 7), (3, 8)]:
            self.save(g)
            execute.keep_generation(self.ck, k, self.layout)
        source = self.ck / "kept/2"
        target = self.run_dir / "target"
        store = CheckpointStore(target)
        store.import_kept(4, self.ck / "kept/3")
        store.restore(store.record_path(4))
        before = self.files()
        with self.assertRaisesRegex(ValueError, "import_kept"):
            execute.restore_generation(target, source)
        self.assertEqual(self.files(), before)

        alias = target / "kept/2"
        alias.symlink_to(source, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            store.restore(alias)
        alias.unlink()
        (target / "kept").rename(target / "local")
        (target / "kept").symlink_to(self.ck / "kept", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            store.restore(alias)
        (target / "kept").unlink()
        (target / "local").rename(target / "kept")
        self.assertEqual(self.files(), before)

        notes = target / "kept/notes.new"
        notes.mkdir()
        self.assertEqual(store.restore(store.import_kept(2, source)), 7)
        self.assertTrue(notes.exists())
        self.assertFalse((target / "kept/4").exists())
        self.assertTrue((self.ck / "kept/3/checkpoint_8_0").is_file())

    def test_truncated_rank_cannot_replace_a_good_generation(self):
        store = CheckpointStore(self.ck)
        layout = {**self.layout, "precision": 384}
        self.save(7)
        rank = self.ck / "checkpoint_7_1"
        rank.write_bytes(self.rank[:-4])
        with self.assertRaisesRegex(ValueError, "truncated"):
            store.keep(2, layout)
        self.assertFalse(store.record_path(2).exists())
        rank.write_bytes(self.rank)
        store.keep(2, layout)
        self.save(8)
        store.keep(3, layout)
        old = store.record_path(2)
        path = old / "layout.json"
        saved = json.loads(path.read_text())
        self.assertEqual(saved.pop("rank_bytes"), [len(self.rank)] * 2)
        for cut in (1, 4, 16):
            with self.subTest(cut=cut):
                if cut == 16:   # pre-manifest layout: walk just the headers
                    path.write_text(json.dumps(saved))
                rank.write_bytes(self.rank[:-cut])
                before = self.files()
                with self.assertRaisesRegex(ValueError, "checkpoint_7_1"):
                    store.restore(old)
                self.assertEqual(self.files(), before)
        rank.write_bytes(self.rank)
        saved.pop("precision")
        path.write_text(json.dumps(saved))
        self.assertEqual(store.restore(old), 7)
        fallback, = old.parent.glob("3.rollback-*")
        self.assertEqual((fallback / "checkpoint_8_1").read_bytes(), self.rank)
        self.assertEqual(store.kept_for(3), old)

    def test_incomplete_restore_preserves_active_and_later_retained_generations(self):
        self.save(7)
        execute.keep_generation(self.ck, 2, self.layout)
        old = self.ck / "kept" / "2"
        (old / "checkpoint_7_1").unlink()
        self.save(11)
        execute.keep_generation(self.ck, 3, self.layout)
        current = self.ck / "kept" / "3"
        (current / "solve.json").write_text('{"version": 1}\n')

        before = self.files()
        with self.assertRaisesRegex((ValueError, FileNotFoundError), "checkpoint_7_1"):
            execute.restore_generation(self.ck, old)
        self.assertEqual(self.files(), before)
        for rank in range(self.layout["ppn"]):
            name = f"checkpoint_11_{rank}"
            self.assertTrue((self.ck / name).samefile(current / name))

        # A layout declaring no ranks must not pass the missing-file check vacuously.
        (old / "layout.json").write_text(json.dumps({**self.layout, "nodes": [], "generation": 7}))
        before = self.files()
        with self.assertRaisesRegex(ValueError, "ranks"):
            execute.restore_generation(self.ck, old)
        self.assertEqual(self.files(), before)

    def test_conversion_failure_then_retry_preserves_retained_rank_links(self):
        self.save(7)
        execute.keep_generation(self.ck, 2, {**self.layout, "precision": 384})
        kept = self.ck / "kept" / "2"
        # An orphaned name from a previous attempt can still be a hard link to retained data.
        os.link(kept / "checkpoint_7_0", self.ck / "checkpoint_8_0")
        broken = self.ck / "checkpoint_7_1"
        broken.unlink()
        broken.write_bytes(self.rank[:-1])
        pointer = (self.ck / "checkpoint.json").read_bytes()

        with self.assertRaises(SystemExit):
            precision.convert_checkpoint(self.ck, self.layout, 384, 785)
        self.assertEqual((self.ck / "checkpoint.json").read_bytes(), pointer)
        self.assertTrue((self.ck / "checkpoint_8_0").samefile(kept / "checkpoint_7_0"))
        self.assertFalse((self.ck / "checkpoint_8_1").exists())
        self.assertEqual(broken.read_bytes(), self.rank[:-1])
        self.assertTrue((self.ck / "checkpoint_7_0").samefile(kept / "checkpoint_7_0"))
        for rank in range(self.layout["ppn"]):
            self.assertEqual((kept / f"checkpoint_7_{rank}").read_bytes(), self.rank)

        broken.unlink()
        os.link(kept / "checkpoint_7_1", broken)
        self.assertEqual(precision.convert_checkpoint(self.ck, self.layout, 384, 785), 8)
        self.assertEqual(json.loads((self.ck / "checkpoint.json").read_text())["backup"], 7)
        for rank in range(self.layout["ppn"]):
            original = kept / f"checkpoint_7_{rank}"
            converted = self.ck / f"checkpoint_8_{rank}"
            self.assertTrue(original.samefile(self.ck / original.name))
            self.assertEqual(original.read_bytes(), self.rank)
            self.assertGreater(converted.stat().st_size, original.stat().st_size)

    def test_resume_then_convert_again_before_the_next_record(self):
        """Two log entries for step 1, generation 7, from before kept/ and layout precision."""
        self.save(7)
        history = [{"step": 1, "verdict": verdict, "node": self.layout["nodes"][0], "procs": 2}
                   for verdict in ("aborted", "stepped")]
        (self.run_dir / "solves.jsonl").write_text("".join(json.dumps(row) + "\n" for row in history))
        problem = inputs.load(ROOT / "examples" / "ising" / "run.toml")
        problem.numerics["solver_precision"] = 384
        site = execute.load_site("lab", ROOT / "tests" / "fixtures")
        node = execute.Node(self.layout["nodes"][0], "amd1", 4, 1000)
        run = skydive.Run(problem, site, node, self.run_dir)
        from bootlab import run_identity
        (self.run_dir / ".physics.json").write_text(json.dumps(run_identity.identity(problem)))
        self.assertTrue(cli.place_checkpoint(run, self.run_dir, 2, lines=history))
        kept = self.ck / "kept" / "2"
        self.assertEqual(json.loads((kept / "layout.json").read_text()),
                         {**self.layout, "generation": 7, "rank_bytes": [len(self.rank)] * 2})
        self.assertIsNone(execute.kept_for(self.ck, 3, exact=True))
        self.assertEqual(execute.kept_for(self.ck, 3), kept)
        run.match_checkpoint(785)
        self.assertEqual(execute.generation(self.ck), 8)
        run.match_checkpoint(785)
        self.assertEqual(execute.generation(self.ck), 8)
        run.match_checkpoint(384)
        self.assertEqual(execute.generation(self.ck), 9)
        self.assertEqual((kept / "checkpoint_7_0").read_bytes(), self.rank)

        self.assertTrue(cli.place_checkpoint(run, self.run_dir, 2, lines=history))
        run.match_checkpoint(384)
        self.assertEqual(execute.generation(self.ck), 7)
        self.assertTrue((self.ck / "checkpoint_7_0").samefile(kept / "checkpoint_7_0"))

    def test_precision_change_and_rollback_invalidate_solver_state(self):
        self.save(7)
        execute.keep_generation(self.ck, 2, {**self.layout, "precision": 384})
        kept = self.ck / "kept" / "2"
        # save_solver_state writes Schur factors, an internal iterate and an external direction.
        cache = [self.ck / ".schur" / name for name in
                 ("Q_cholesky.txt", "schur_complement_cholesky_1.txt", "schur_off_diagonal_1.txt")]
        cache += [self.ck / directory / name for directory in (".int_ck", ".ext_ck")
                  for name in ("checkpoint_3_0", "checkpoint.0", "checkpoint.json", "checkpoint_new.json")]
        profile = self.ck / "profiling.0"
        profile.write_text("timings")
        for action in ("convert", "restore"):
            with self.subTest(action=action):
                for path in cache:
                    path.parent.mkdir(exist_ok=True)
                    path.write_text("state from the previous solve")
                if action == "convert":
                    self.assertEqual(precision.convert_checkpoint(self.ck, self.layout, 384, 785), 8)
                else:
                    self.assertEqual(execute.restore_generation(self.ck, kept), 7)
                self.assertEqual([p for p in cache if p.exists()], [])
                self.assertEqual(profile.read_text(), "timings")
