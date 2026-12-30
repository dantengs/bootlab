"""Tests for generic atomic deployment promoter (tools/deploy/promote.py)."""
import contextlib
import errno
import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "deploy"))

import promote  # noqa: E402


def python_exchange(src: Path, dst: Path) -> None:
    """Fallback atomic-like swap in Python for filesystems/OSes without renameat2(RENAME_EXCHANGE)."""
    tmp = src.with_name(f".swap-{os.getpid()}-{src.name}")
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    os.replace(src, tmp)
    os.replace(dst, src)
    os.replace(tmp, dst)


def _supports_renameat2(directory: Path) -> bool:
    if os.name != "posix":
        return False
    a = directory / ".probe_a"
    b = directory / ".probe_b"
    a.write_text("a", encoding="utf-8")
    b.write_text("b", encoding="utf-8")
    try:
        promote.exchange(a, b)
        return a.read_text(encoding="utf-8") == "b" and b.read_text(encoding="utf-8") == "a"
    except OSError as exc:
        if exc.errno in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP, errno.ENOTSUP):
            return False
        raise
    finally:
        a.unlink(missing_ok=True)
        b.unlink(missing_ok=True)


@contextlib.contextmanager
def exchange_ctx(directory: Path):
    if _supports_renameat2(directory):
        yield
    else:
        with mock.patch.object(promote, "exchange", side_effect=python_exchange):
            yield


def _populate_tree(root: Path, version: str, *, include_release_json: bool = False, include_bootlab_toml: bool = False):
    (root / "src" / "bootlab").mkdir(parents=True, exist_ok=True)
    (root / "src" / "bootlab" / "cli.py").write_text(f"VERSION = {version!r}\n", encoding="utf-8")
    (root / "sites" / "testsite").mkdir(parents=True, exist_ok=True)
    (root / "sites" / "testsite" / "site.toml").write_text(f'name = "test-{version}"\n', encoding="utf-8")
    (root / "bin").mkdir(parents=True, exist_ok=True)
    (root / "bin" / "bootlab").write_text(f"#!/bin/sh\necho {version}\n", encoding="utf-8")
    (root / "COMMIT").write_text(f"commit-{version}\n", encoding="utf-8")
    (root / "DEPLOYED.commit").write_text(f"commit-{version}\n", encoding="utf-8")
    if include_release_json:
        (root / "DEPLOYED.release.json").write_text(f'{{"version": "{version}"}}\n', encoding="utf-8")
    if include_bootlab_toml:
        (root / "bootlab.toml").write_text('site = "local-install"\n', encoding="utf-8")


class PromoteTests(unittest.TestCase):
    def test_signature_files_and_symlinks(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "src").mkdir()
            (root / "src" / "a.py").write_bytes(b"hello")
            (root / "bin").mkdir()
            (root / "bin" / "bootlab").symlink_to("../src/a.py")
            (root / "extra.txt").write_bytes(b"ignored-by-items")

            full_sig = promote.signature(root)
            self.assertEqual(full_sig["src/a.py"], f"file:{hashlib.sha256(b'hello').hexdigest()}")
            self.assertEqual(full_sig["bin/bootlab"], "link:../src/a.py")
            self.assertIn("extra.txt", full_sig)

            filtered_sig = promote.signature(root, items=["src", "bin/bootlab"])
            self.assertEqual(set(filtered_sig), {"src/a.py", "bin/bootlab"})

    def test_activate_and_rollback_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            prod = base / "prod"
            rel = base / "release"
            arch = base / "archive"
            _populate_tree(prod, "v1", include_release_json=False, include_bootlab_toml=True)
            _populate_tree(rel, "v2", include_release_json=True, include_bootlab_toml=False)
            sig_v1_full = promote.signature(prod)
            sig_v2_rel = promote.signature(rel)

            with exchange_ctx(base):
                act = promote.activate(
                    prod,
                    rel,
                    arch,
                    expected_commit="commit-v2",
                    lock_file=base / "promote.lock",
                )
                self.assertEqual(act["mode"], "activate")
                self.assertIn("DEPLOYED.release.json", act["added"])
                self.assertEqual((prod / "src" / "bootlab" / "cli.py").read_text(encoding="utf-8"), "VERSION = 'v2'\n")
                self.assertEqual((prod / "bootlab.toml").read_text(encoding="utf-8"), 'site = "local-install"\n')
                self.assertTrue((prod / "DEPLOYED.release.json").is_file())
                # Release directory remains intact and archive holds v1 items.
                self.assertEqual(promote.signature(rel), sig_v2_rel)
                self.assertEqual((arch / "src" / "bootlab" / "cli.py").read_text(encoding="utf-8"), "VERSION = 'v1'\n")
                self.assertEqual((arch / "COMMIT").read_text(encoding="utf-8"), "commit-v1\n")

                rb = promote.rollback(
                    prod,
                    arch,
                    expected_commit="commit-v1",
                    lock_file=base / "promote.lock",
                )
                self.assertEqual(rb["mode"], "rollback")
                self.assertEqual(promote.signature(prod), sig_v1_full)
                self.assertFalse((prod / "DEPLOYED.release.json").exists())
                self.assertEqual((prod / "bootlab.toml").read_text(encoding="utf-8"), 'site = "local-install"\n')

    def test_activate_rolls_back_on_verification_failure(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            prod = base / "prod"
            public = base / "stale_public"
            rel = base / "release"
            arch = base / "archive"
            _populate_tree(prod, "v1", include_bootlab_toml=True)
            _populate_tree(public, "v1", include_bootlab_toml=True)
            _populate_tree(rel, "v2", include_release_json=True)
            sig_v1_full = promote.signature(prod)

            with exchange_ctx(base):
                with self.assertRaises(promote.PromoteError):
                    promote.activate(
                        prod,
                        rel,
                        arch,
                        public_root=public,
                        expected_commit="commit-v2",
                    )
            self.assertEqual(promote.signature(prod), sig_v1_full)
            self.assertFalse((prod / "DEPLOYED.release.json").exists())
            self.assertFalse(arch.exists())

    def test_activate_rolls_back_on_partial_exchange_error(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            prod = base / "prod"
            rel = base / "release"
            arch = base / "archive"
            _populate_tree(prod, "v1")
            _populate_tree(rel, "v2")
            sig_v1 = promote.signature(prod)

            calls = {"n": 0}

            def flaky_exchange(src: Path, dst: Path) -> None:
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError(errno.EIO, "simulated swap failure")
                python_exchange(src, dst)

            with mock.patch.object(promote, "exchange", side_effect=flaky_exchange):
                with self.assertRaises(OSError):
                    promote.activate(prod, rel, arch, items="sites,src,COMMIT")
            self.assertEqual(promote.signature(prod), sig_v1)

    def test_archive_and_manifest_failures_restore_live_items(self):
        for failure in ("archive", "manifest"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as d:
                base = Path(d)
                prod, rel, arch = base / "prod", base / "release", base / "archive"
                _populate_tree(prod, "v1")
                _populate_tree(rel, "v2", include_release_json=True)
                before = promote.signature(prod)
                move = promote._move_entry

                def fail_second_archive_move(src, dst):
                    if dst == arch / "src":
                        raise OSError("archive full")
                    move(src, dst)

                if failure == "archive":
                    fault = mock.patch.object(promote, "_move_entry", fail_second_archive_move)
                else:
                    fault = mock.patch.object(Path, "write_text", side_effect=OSError("manifest full"))
                with exchange_ctx(base), fault, self.assertRaisesRegex(OSError, failure + " full"):
                    promote.activate(prod, rel, arch, items="sites,src,COMMIT,DEPLOYED.release.json")
                self.assertEqual(promote.signature(prod), before)

    def test_failed_revert_keeps_the_original_for_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            prod, rel = base / "prod", base / "release"
            _populate_tree(prod, "v1")
            _populate_tree(rel, "v2")
            original = promote.signature(prod / "sites")

            def fail_after_first(src, dst):
                if src == prod / "sites" or dst == prod / "src":
                    raise OSError("swap failed")
                python_exchange(src, dst)

            with mock.patch.object(promote, "exchange", fail_after_first), self.assertRaisesRegex(
                    promote.PromoteError, "retained") as error:
                promote.activate(prod, rel, base / "archive", items="sites,src")
            stage, = base.glob(".promote-stage-*")
            self.assertIn(str(stage), str(error.exception))
            self.assertEqual(promote.signature(stage / "sites"), original)

    def test_cli_roundtrip_with_mocked_exchange(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            prod = base / "prod"
            rel = base / "release"
            arch = base / "archive"
            _populate_tree(prod, "v1")
            _populate_tree(rel, "v2")
            sig_v1 = promote.signature(prod)
            sig_v2 = promote.signature(rel)

            with mock.patch.object(promote, "exchange", side_effect=python_exchange):
                rc1 = promote.main([
                    "--prod-root", str(prod),
                    "--release", str(rel),
                    "--archive", str(arch),
                    "--mode", "activate",
                    "--expected-commit", "commit-v2",
                    "--items", "sites,src,bin/bootlab,COMMIT,DEPLOYED.commit",
                    "--lock-file", str(base / "deploy.lock"),
                ])
                self.assertEqual(rc1, 0)
                self.assertEqual(promote.signature(prod), sig_v2)

                rc2 = promote.main([
                    "--prod-root", str(prod),
                    "--archive", str(arch),
                    "--mode", "rollback",
                    "--expected-commit", "commit-v1",
                    "--items", "sites,src,bin/bootlab,COMMIT,DEPLOYED.commit",
                ])
                self.assertEqual(rc2, 0)
                self.assertEqual(promote.signature(prod), sig_v1)


if __name__ == "__main__":
    unittest.main()
