#!/usr/bin/env python3
"""Generic atomic deployment promoter using renameat2(RENAME_EXCHANGE) and verification."""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import errno
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None

AT_FDCWD = -100
RENAME_EXCHANGE = 2

DEFAULT_ITEMS = (
    "sites",
    "tests",
    "docs",
    "examples",
    "gen",
    "tools",
    "bootlab.toml",
    "src",
    "bin/bootlab",
    "install.sh",
    "pyproject.toml",
    "README.md",
    "README.zh-CN.md",
    "bootlab.example.toml",
    "COMMIT",
    "DEPLOYED.commit",
    "DEPLOYED.release.json",
    "DEPLOYED.sha256",
)


class PromoteError(RuntimeError):
    """Raised when deployment staging, swapping, or verification fails."""


def _lexists(path: Path) -> bool:
    return path.is_symlink() or path.exists()


def _sha256(path: Path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _validate_rel_item(item: str) -> str:
    clean = item.strip().strip("/")
    p = Path(clean)
    if not clean or p.is_absolute() or ".." in p.parts:
        raise PromoteError(f"Invalid deployment item path: {item!r}")
    return p.as_posix()


def parse_items(items_arg: str | Sequence[str] | None) -> list[str] | None:
    if items_arg is None:
        return None
    if isinstance(items_arg, str):
        raw = [part.strip() for part in items_arg.split(",") if part.strip()]
    else:
        raw = [str(part).strip() for part in items_arg if str(part).strip()]
    return [_validate_rel_item(part) for part in raw]


def _walk_signature(root: Path, base: Path, out: dict[str, str]) -> None:
    if base.is_symlink():
        out[base.relative_to(root).as_posix()] = f"link:{os.readlink(base)}"
        return
    if base.is_file():
        out[base.relative_to(root).as_posix()] = f"file:{_sha256(base)}"
        return
    if base.is_dir():
        children = sorted(base.iterdir(), key=lambda p: p.name)
        if not children and base != root:
            out[base.relative_to(root).as_posix()] = "dir"
            return
        for child in children:
            _walk_signature(root, child, out)


def signature(root: Path, items: Iterable[str] | None = None) -> dict[str, str]:
    """Return a deterministic content signature mapping relative POSIX paths to entries."""
    root = Path(root)
    out: dict[str, str] = {}
    if items is None:
        if root.is_dir():
            _walk_signature(root, root, out)
        return out
    for item in items:
        rel = _validate_rel_item(item)
        target = root / rel
        if _lexists(target):
            _walk_signature(root, target, out)
    return out


def _load_renameat2():
    if os.name != "posix":
        raise OSError(errno.ENOSYS, "renameat2 is only supported on Linux")
    for lib_name in (None, "libc.so.6"):
        try:
            libc = ctypes.CDLL(lib_name, use_errno=True)
        except OSError:
            continue
        fn = getattr(libc, "renameat2", None)
        if fn is not None:
            fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
            fn.restype = ctypes.c_int
            return fn
    raise OSError(errno.ENOSYS, "libc.renameat2 is unavailable")


def exchange(src: Path, dst: Path) -> None:
    """Atomically exchange two existing paths on the same filesystem via renameat2(RENAME_EXCHANGE)."""
    fn = _load_renameat2()
    rc = fn(AT_FDCWD, os.fsencode(src), AT_FDCWD, os.fsencode(dst), RENAME_EXCHANGE)
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(src), None, str(dst))


@contextlib.contextmanager
def acquire_lock(lock_file: Path | None):
    if lock_file is None:
        yield
        return
    lock_path = Path(lock_file)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as fh:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _copy_entry(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_symlink():
        os.symlink(os.readlink(src), dst)
    elif src.is_dir():
        shutil.copytree(src, dst, symlinks=True)
    else:
        shutil.copy2(src, dst)


def _remove_entry(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _move_entry(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if _lexists(dst):
        _remove_entry(dst)
    try:
        os.replace(src, dst)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        _copy_entry(src, dst)
        _remove_entry(src)


def _make_stage_dir(prod_root: Path, archive: Path, prefix: str = ".promote-stage-") -> Path:
    prod_dev = prod_root.stat().st_dev
    for parent in (prod_root.parent, archive.parent, prod_root):
        if parent.is_dir() and os.access(parent, os.W_OK | os.X_OK):
            try:
                if parent.stat().st_dev == prod_dev:
                    return Path(tempfile.mkdtemp(prefix=prefix, dir=parent))
            except OSError:
                continue
    return Path(tempfile.mkdtemp(prefix=prefix, dir=prod_root.parent))


def _manifest_path(archive: Path) -> Path:
    return archive.parent / f".{archive.name}.promote-manifest.json"


def _verify_commit(root: Path, expected_commit: str, items: Sequence[str] | None = None) -> None:
    wanted = expected_commit.strip()
    candidates = ("DEPLOYED.commit", "COMMIT")
    if items is not None:
        item_set = set(items)
        ordered = [name for name in candidates if name in item_set and (root / name).is_file()]
    else:
        ordered = [name for name in candidates if (root / name).is_file()]
    if not ordered:
        raise PromoteError(f"Expected commit {wanted!r}, but no DEPLOYED.commit or COMMIT found in {root}")
    for name in ordered:
        actual = (root / name).read_text(encoding="utf-8").strip()
        if actual != wanted:
            raise PromoteError(f"Commit mismatch in {root / name}: expected {wanted!r}, got {actual!r}")


def _resolve_items(source_root: Path, items_arg: str | Sequence[str] | None, *, label: str) -> list[str]:
    parsed = parse_items(items_arg)
    if parsed is None:
        selected = [item for item in DEFAULT_ITEMS if _lexists(source_root / item)]
    else:
        missing = [item for item in parsed if not _lexists(source_root / item)]
        if missing:
            raise PromoteError(f"Requested items missing in {label} ({source_root}): {', '.join(missing)}")
        selected = parsed
    if not selected:
        raise PromoteError(f"No deployable items found in {label} ({source_root})")
    return selected


def _diff_keys(expected: dict[str, str], actual: dict[str, str]) -> list[str]:
    return sorted(k for k in (set(expected) | set(actual)) if expected.get(k) != actual.get(k))


def activate(
    prod_root: Path,
    release: Path,
    archive: Path,
    *,
    public_root: Path | None = None,
    expected_commit: str | None = None,
    items: str | Sequence[str] | None = None,
    lock_file: Path | None = None,
) -> dict:
    """Atomically promote items from release into prod_root, archiving previous live items."""
    prod_root = Path(prod_root)
    release = Path(release)
    archive = Path(archive)
    public_root = Path(public_root) if public_root is not None else prod_root

    with acquire_lock(lock_file):
        if not prod_root.is_dir():
            raise PromoteError(f"Production root is not a directory: {prod_root}")
        if not release.is_dir():
            raise PromoteError(f"Release directory is not a directory: {release}")
        if not public_root.is_dir():
            raise PromoteError(f"Public root is not a directory: {public_root}")

        selected = _resolve_items(release, items, label="release")
        if expected_commit is not None:
            _verify_commit(release, expected_commit, selected)

        expected_sig = signature(release, selected)
        swappable = [item for item in selected if _lexists(prod_root / item)]
        added = [item for item in selected if not _lexists(prod_root / item)]
        old_prod_sig = signature(prod_root, swappable)

        stage_dir = _make_stage_dir(prod_root, archive, prefix=".promote-stage-")
        exchanged: list[str] = []
        placed: list[str] = []
        try:
            for item in selected:
                _copy_entry(release / item, stage_dir / item)
            stage_sig = signature(stage_dir, selected)
            if stage_sig != expected_sig:
                raise PromoteError(f"Staging signature mismatch: {_diff_keys(expected_sig, stage_sig)}")

            for item in swappable:
                exchange(stage_dir / item, prod_root / item)
                exchanged.append(item)
            for item in added:
                _move_entry(stage_dir / item, prod_root / item)
                placed.append(item)

            prod_after = signature(prod_root, selected)
            if prod_after != expected_sig:
                raise PromoteError(f"prod-root verification failed: {_diff_keys(expected_sig, prod_after)}")

            stage_after = signature(stage_dir, swappable)
            if stage_after != old_prod_sig:
                raise PromoteError(f"Atomic swap archive check failed: {_diff_keys(old_prod_sig, stage_after)}")

            public_after = signature(public_root, selected)
            if public_after != expected_sig:
                raise PromoteError(f"public-root verification failed: {_diff_keys(expected_sig, public_after)}")

            if expected_commit is not None:
                _verify_commit(prod_root, expected_commit, selected)
                _verify_commit(public_root, expected_commit, selected)

            if _lexists(archive):
                _remove_entry(archive)
            archive.mkdir(parents=True, exist_ok=True)
            for item in swappable:
                _move_entry(stage_dir / item, archive / item)

            manifest = _manifest_path(archive)
            if placed:
                manifest.write_text(json.dumps({"added": placed}, indent=2) + "\n", encoding="utf-8")
            elif manifest.exists():
                manifest.unlink()

            return {
                "mode": "activate",
                "items": selected,
                "exchanged": exchanged,
                "added": placed,
                "signature": expected_sig,
            }
        except Exception as exc:
            rollback_errors: list[str] = []
            for item in reversed(placed):
                try:
                    if _lexists(prod_root / item):
                        _move_entry(prod_root / item, stage_dir / item)
                except Exception as rb_exc:
                    rollback_errors.append(f"revert added {item}: {rb_exc}")
            for item in reversed(exchanged):
                try:
                    exchange(prod_root / item, stage_dir / item)
                except Exception as rb_exc:
                    rollback_errors.append(f"revert exchange {item}: {rb_exc}")
            if rollback_errors:
                raise PromoteError(f"{exc}; rollback errors: {'; '.join(rollback_errors)}") from exc
            raise
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)


def rollback(
    prod_root: Path,
    archive: Path,
    *,
    public_root: Path | None = None,
    expected_commit: str | None = None,
    items: str | Sequence[str] | None = None,
    lock_file: Path | None = None,
) -> dict:
    """Atomically restore archived items back into prod_root."""
    prod_root = Path(prod_root)
    archive = Path(archive)
    public_root = Path(public_root) if public_root is not None else prod_root

    with acquire_lock(lock_file):
        if not prod_root.is_dir():
            raise PromoteError(f"Production root is not a directory: {prod_root}")
        if not archive.is_dir():
            raise PromoteError(f"Archive directory is not a directory: {archive}")
        if not public_root.is_dir():
            raise PromoteError(f"Public root is not a directory: {public_root}")

        restore_items = _resolve_items(archive, items, label="archive")
        if expected_commit is not None:
            _verify_commit(archive, expected_commit, restore_items)

        manifest = _manifest_path(archive)
        manifest_added: list[str] = []
        if items is None and manifest.is_file():
            data = json.loads(manifest.read_text(encoding="utf-8"))
            manifest_added = [
                _validate_rel_item(x)
                for x in data.get("added", [])
                if _validate_rel_item(x) not in restore_items and _lexists(prod_root / _validate_rel_item(x))
            ]

        archive_sig = signature(archive, restore_items)
        swappable = [item for item in restore_items if _lexists(prod_root / item)]
        missing_in_prod = [item for item in restore_items if not _lexists(prod_root / item)]
        prod_sig = signature(prod_root, swappable)

        stash_dir = _make_stage_dir(prod_root, archive, prefix=".promote-rollback-")
        exchanged: list[str] = []
        placed: list[str] = []
        stashed: list[str] = []
        try:
            for item in swappable:
                exchange(archive / item, prod_root / item)
                exchanged.append(item)
            for item in missing_in_prod:
                _move_entry(archive / item, prod_root / item)
                placed.append(item)
            for item in manifest_added:
                _move_entry(prod_root / item, stash_dir / item)
                stashed.append(item)

            prod_after = signature(prod_root, restore_items)
            if prod_after != archive_sig:
                raise PromoteError(f"prod-root rollback verification failed: {_diff_keys(archive_sig, prod_after)}")

            archive_after = signature(archive, swappable)
            if archive_after != prod_sig:
                raise PromoteError(f"Atomic rollback archive check failed: {_diff_keys(prod_sig, archive_after)}")

            public_after = signature(public_root, restore_items)
            if public_after != archive_sig:
                raise PromoteError(f"public-root rollback verification failed: {_diff_keys(archive_sig, public_after)}")

            if expected_commit is not None:
                _verify_commit(prod_root, expected_commit, restore_items)
                _verify_commit(public_root, expected_commit, restore_items)

            if manifest.exists():
                manifest.unlink()

            return {
                "mode": "rollback",
                "items": restore_items,
                "exchanged": exchanged,
                "removed": stashed,
                "signature": archive_sig,
            }
        except Exception as exc:
            revert_errors: list[str] = []
            for item in reversed(stashed):
                try:
                    if _lexists(stash_dir / item):
                        _move_entry(stash_dir / item, prod_root / item)
                except Exception as rv_exc:
                    revert_errors.append(f"restore stashed {item}: {rv_exc}")
            for item in reversed(placed):
                try:
                    if _lexists(prod_root / item):
                        _move_entry(prod_root / item, archive / item)
                except Exception as rv_exc:
                    revert_errors.append(f"restore placed {item}: {rv_exc}")
            for item in reversed(exchanged):
                try:
                    exchange(prod_root / item, archive / item)
                except Exception as rv_exc:
                    revert_errors.append(f"revert exchange {item}: {rv_exc}")
            if revert_errors:
                raise PromoteError(f"{exc}; rollback revert errors: {'; '.join(revert_errors)}") from exc
            raise
        finally:
            shutil.rmtree(stash_dir, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Atomically promote or roll back a bootlab deployment.")
    parser.add_argument("--prod-root", required=True, help="Backing store production root path")
    parser.add_argument("--public-root", default=None, help="Mounted view path to verify (defaults to --prod-root)")
    parser.add_argument("--release", default=None, help="Staged release directory path (required for --mode activate)")
    parser.add_argument("--archive", required=True, help="Rollback archive directory path")
    parser.add_argument("--mode", choices=("activate", "rollback"), default="activate", help="Promotion mode")
    parser.add_argument("--expected-commit", default=None, help="Expected DEPLOYED.commit / COMMIT string")
    parser.add_argument("--items", default=None, help="Comma-separated list of relative paths to promote")
    parser.add_argument("--lock-file", default=None, help="Optional lock file path for flock serialization")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode == "activate" and not args.release:
        parser.error("--release is required when --mode is 'activate'")

    try:
        if args.mode == "activate":
            result = activate(
                Path(args.prod_root),
                Path(args.release),
                Path(args.archive),
                public_root=Path(args.public_root) if args.public_root else None,
                expected_commit=args.expected_commit,
                items=args.items,
                lock_file=Path(args.lock_file) if args.lock_file else None,
            )
        else:
            result = rollback(
                Path(args.prod_root),
                Path(args.archive),
                public_root=Path(args.public_root) if args.public_root else None,
                expected_commit=args.expected_commit,
                items=args.items,
                lock_file=Path(args.lock_file) if args.lock_file else None,
            )
    except (PromoteError, OSError) as exc:
        print(f"promote error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps({"ok": True, **result}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
