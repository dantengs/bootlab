"""Exercise both install paths against an optional upstream checkout."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import install


class Package(unittest.TestCase):
    def test_patches_chain_and_headers_present(self):
        beta = {p: new for p, _, new in install.read_patch("winning_beta")[1]}
        changes = install.read_patch("skydive")[1]
        self.assertEqual(len(beta), 3)
        self.assertEqual(len(changes), 27)
        self.assertEqual({p: old for p, old, _ in changes if p in beta}, beta)
        self.assertEqual({f.stem for f in install.HERE.glob("*.hxx")}, set(install.HEADERS))


@unittest.skipUnless(os.getenv("SDPB_SOURCE"), "set SDPB_SOURCE to the upstream checkout")
class Upstream(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name).resolve()
        subprocess.run(["git", "init", "-q"], cwd=self.repo, check=True)
        self.root = self.repo / "nested" / "solver"
        self.paths = [p for p, _, _ in install.read_patch("skydive")[1]]
        for path in self.paths:
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(os.environ["SDPB_SOURCE"]) / path, self.root / path)

    def snapshot(self):
        return {f.relative_to(self.root): f.read_bytes() for f in self.root.rglob("*") if f.is_file()}

    def test_nested_checkout_and_reapplication(self):
        with mock.patch.dict(os.environ, GIT_DIR=str(self.repo / ".git"), GIT_WORK_TREE=str(self.repo)):
            self.assertEqual(install.install(self.root), 47)
        expected = self.snapshot()
        with self.assertRaises(ValueError):
            install.install(self.root)
        self.assertEqual(self.snapshot(), expected)
        self.assertEqual(install.check(self.root), 47)
        (self.root / "src/ifma_dot.hxx").write_text("different\n")
        with self.assertRaisesRegex(ValueError, "ifma_dot.hxx"):
            install.check(self.root)

    def test_separate_reference_then_kernels(self):
        self.assertEqual(install.install(self.root, beta_only=True), 27)
        ctor = self.root / "src/dynamical_solve/Dynamical_Solver/Dynamical_Solver.cxx"
        self.assertIn("findMinimumQ(false)", ctor.read_text(encoding="utf-8"))
        self.assertFalse((self.root / "src/diagnostics.hxx").exists())
        self.assertEqual(install.install(self.root, beta_applied=True), 47)
        self.assertIn("findMinimumQ(false)", ctor.read_text(encoding="utf-8"))
        with self.assertRaises(ValueError):
            install.check(self.root, beta_only=True)

    def test_late_mismatch_leaves_tree_alone(self):
        (self.root / self.paths[-1]).write_text("changed\n")
        expected = self.snapshot()
        for reference in (False, True):
            with self.assertRaisesRegex(ValueError, "does not match"):
                install.install(self.root, beta_only=reference)
            self.assertEqual(self.snapshot(), expected)

    def test_missing_file_leaves_tree_alone(self):
        (self.root / self.paths[-1]).unlink()
        expected = self.snapshot()
        with self.assertRaisesRegex(ValueError, "regular file"):
            install.install(self.root)
        self.assertEqual(self.snapshot(), expected)

    def test_symlink_cannot_redirect_a_write(self):
        target = self.repo / "original"
        path = self.root / self.paths[-1]
        path.rename(target)
        path.symlink_to(target)
        original = target.read_bytes()
        expected = self.snapshot()
        with self.assertRaisesRegex(ValueError, "regular file"):
            install.install(self.root)
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(self.snapshot(), expected)
        path.unlink()
        target.rename(path)
        (self.root / "src/exact_dot.hxx").symlink_to(target)
        with self.assertRaises(FileExistsError):
            install.install(self.root)
        self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
