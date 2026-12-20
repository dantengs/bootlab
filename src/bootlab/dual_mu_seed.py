"""Optional low iterate carried with an accepted high checkpoint.

Only x, X, y, Y are reused as an initial guess. Every response, residual,
factorization and sign test belongs to the new SDP. A missing or unmatched
seed is a cache miss; it never replaces or repairs the primary checkpoint.
"""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .checkpoint_store import CheckpointStore, rank_files, wait_present
from .errors import StepFailed
from .numbers import frac


def _digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"not a regular seed file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(kept, directory, layout):
    names = rank_files(layout, layout["generation"])
    return {"layout": layout, "checkpoint": _digest(kept / "checkpoint.json"),
            "timings": _digest(kept / "block_timings"),
            "high": [_digest(kept / name) for name in names],
            "low": [_digest(directory / f"out-{r}") for r in range(len(names))]}


def candidate(request):
    """Return all or none. A retry, converted generation or changed input cannot borrow an old guess."""
    if type(request.step) is not int or request.step <= 1 or not request.inputs:
        return []
    store = CheckpointStore(request.checkpoint)
    kept = store.record_path(request.step - 1)
    directory = kept / "low-seed"
    if not directory.is_dir() or directory.is_symlink():
        return []
    try:
        layout = store.kept_layout(kept)
        saved = json.loads((kept / "solve.json").read_bytes())
        call, dive = saved["call"], saved["dive"]
        if (layout["generation"] != store.current_generation() or saved["generation"] != layout["generation"]
                or request.precision != layout["precision"] or request.procs != layout["ppn"]
                or call["step"] != request.step - 1 or call["record"] != request.step - 1
                or call["run"] != str(request.checkpoint.parent.resolve())
                or call["inputs"] != request.inputs or call["coords"] != list(request.coords)
                or dive["verdict"] != "stepped" or dive["iterations"] != request.total_iterations
                or dive["ext_step"] != request.prev_step or not saved.get("low_state")
                or not all(frac(x) + frac(d) == frac(y) for x, d, y in zip(
                    call["x"], dive["ext_step"], request.x, strict=True))):
            return []
        names = rank_files(layout, layout["generation"])
        if not all(os.path.samefile(kept / name, store.ck / name) for name in names):
            return []
        signature = json.loads((directory / "manifest.json").read_bytes())
        if (signature != _fingerprint(kept, directory, layout)
                or signature["timings"] != _digest(store.ck / "block_timings")
                or signature["checkpoint"] != _digest(store.ck / "checkpoint.json")):
            return []
        return [directory / f"out-{r}" for r in range(len(names))]
    except (OSError, KeyError, ValueError, TypeError, ZeroDivisionError):
        return []


class LowSeed:
    def __init__(self, request):
        self.temp = TemporaryDirectory(prefix=".low-", dir=request.checkpoint.parent)
        self.path = Path(self.temp.name)
        sources = candidate(request)
        self.loaded = bool(sources)
        for rank, path in enumerate(sources):
            os.link(path, self.path / f"in-{rank}")

    def publish(self, kept):
        """Publish only after keep() verified the new primary generation. Its pruning owns both."""
        layout = CheckpointStore.kept_layout(kept)
        paths = [f"out-{r}" for r in range(len(layout["rank_bytes"]))]
        wait_present(self.path, paths, "low seed")
        for name, size in zip(paths, layout["rank_bytes"], strict=True):
            if (self.path / name).stat().st_size != size:
                raise StepFailed(f"incorrect low seed size for {name}")
        manifest = _fingerprint(kept, self.path, layout)
        for path in self.path.glob("in-*"):
            path.unlink()
        (self.path / "manifest.json").write_text(json.dumps(manifest) + "\n")
        self.path.rename(kept / "low-seed")
        self.temp.cleanup()
