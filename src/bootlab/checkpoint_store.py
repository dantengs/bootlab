"""Elemental binary checkpoints for the SDPB Skydive solver (SPEC 7.3).

Each retained directory is named for a solves.jsonl record. Its layout and checkpoint.json
identify the solver generation, which may advance several times within one call.
"""
import json
import os
import re
import shutil
import stat
import struct
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from itertools import repeat
from pathlib import Path

from .errors import SolverFormatError, StepFailed


RANK_FILE = re.compile(r"checkpoint_\d+_\d+")
LEGACY_RANK_FILE = re.compile(r"checkpoint\.\d+")
_AUX_FILE = re.compile(rf"checkpoint(?:_new)?\.json|{RANK_FILE.pattern}|{LEGACY_RANK_FILE.pattern}")
SCHUR_FILE = re.compile(r"Q_cholesky\.txt|schur_(?:complement_cholesky|off_diagonal)_\d+\.txt")


def check_hard_links(runs: Path):
    """Reject filesystems that cannot retain generations as hard links (SPEC 7.3)."""
    try:
        with tempfile.TemporaryDirectory(prefix=".bootlab-link-probe-", dir=runs) as tmp:
            probe = Path(tmp) / "source"
            probe.touch(exist_ok=False)
            os.link(probe, probe.with_name("link"))
            count = probe.stat().st_nlink
            if count == 2:
                return
            why = f"st_nlink {count}, want 2"
    except OSError as e:
        why = str(e)
    raise SystemExit(f"the runs directory {runs} cannot make hard links ({why}): bootlab keeps the solver's "
                     f"checkpoint generations by hard links there (docs/en/interfaces.md section 11); put runs on a file "
                     f"system that does (sites/_template/site.toml)")


def wait_present(d: Path, names: list, what: str):
    """Files other nodes wrote into d on NFS can take a while to show here: look until all are there,
    up to a minute."""
    for _ in range(30):
        missing = [n for n in names if not (d / n).exists()]
        if not missing:
            return
        time.sleep(2)
    raise StepFailed(f"{what}: {len(missing)} of {len(names)} files not in {d} (e.g. {missing[0]})")


def _rank_count(lay: dict) -> int:
    nodes = lay["nodes"]
    if (not isinstance(nodes, list) or not nodes or not all(isinstance(n, str) and n.strip() for n in nodes)
            or len(set(nodes)) != len(nodes) or type(lay["ppn"]) is not int or lay["ppn"] < 1):
        raise ValueError("checkpoint layout must specify a positive number of ranks")
    return len(nodes) * lay["ppn"]


def rank_files(lay: dict, g: int) -> list:
    return [f"checkpoint_{g}_{r}" for r in range(_rank_count(lay))]


def _check_blocks(path: Path, size: int, bits: int):
    """Read only Elemental block headers. Seek past the BigFloat payload, which can be GB per rank."""
    with path.open("rb", buffering=0) as f:
        pos = 0
        while pos < size:
            f.seek(pos)
            header = f.read(16)
            if len(header) != 16:
                raise ValueError(f"{path}: incomplete block header at byte {pos}")
            h, w = struct.unpack("<qq", header)
            pos += 16 + h * w * (12 + 8 * limbs(bits))
            if h < 0 or w < 0 or pos > size:
                raise ValueError(f"{path}: invalid or truncated {h} x {w} block at {bits} bits")


def _rank_sizes(directory, lay, names, checked=None, default_bits=None):
    """New snapshots carry lengths in MPI rank order. Legacy ones need the block check on restore."""
    if not isinstance(lay["node_type"], str) or not lay["node_type"].strip():
        raise ValueError("missing checkpoint node type")
    bits = lay.get("precision", default_bits)
    if "precision" in lay and (type(bits) is not int or bits < 1):
        raise ValueError("invalid checkpoint precision")
    if "rank_bytes" in lay:
        sizes = lay["rank_bytes"]
        if not isinstance(sizes, list) or len(sizes) != len(names) or any(type(s) is not int for s in sizes):
            raise ValueError("invalid rank_bytes for checkpoint layout")
    actual = []
    for r, name in enumerate(names):
        path = directory / name
        try:
            info = path.lstat()
        except FileNotFoundError:
            raise ValueError(f"missing {path.name}") from None
        size = info.st_size
        if not stat.S_ISREG(info.st_mode) or size < 16 or size % 4:
            raise ValueError(f"{path}: invalid or truncated rank ({size} bytes)")
        if "rank_bytes" in lay and size != sizes[r]:
            raise ValueError(f"{path}: expected {sizes[r]} bytes, found {size}")
        actual.append(size)
    if bits and "rank_bytes" not in lay and checked != (bits, actual):
        for name, size in zip(names, actual):
            _check_blocks(directory / name, size, bits)
    return actual


def kept_layout(kept: Path, node=None, ppn=None, *, default_bits=None) -> dict:
    if kept.is_symlink() or kept.parent.is_symlink():
        raise ValueError(f"symlinked checkpoint snapshot: {kept}")
    lay = CheckpointStore.layout(kept)
    g = CheckpointStore(kept).generation()
    if type(lay["generation"]) is not int or g != lay["generation"]:
        raise ValueError(f"checkpoint.json names generation {g}, layout.json names {lay['generation']}")
    if not (kept / "block_timings").is_file():
        raise ValueError("missing block_timings")
    sizes = _rank_sizes(kept, lay, rank_files(lay, g), default_bits=default_bits)
    if "rank_bytes" not in lay and sum(1 for p in kept.iterdir() if RANK_FILE.fullmatch(p.name)) != len(sizes):
        raise ValueError("unexpected ranks for checkpoint layout")
    if ppn is not None and ppn != lay["ppn"]:
        raise ValueError(f"layout needs {lay['ppn']} processes per node, requested {ppn}")
    if node is not None:
        if (len(node.all_hosts), node.node_type) != (len(lay["nodes"]), lay["node_type"]) or node.cores < lay["ppn"]:
            raise ValueError(f"layout needs {len(lay['nodes'])} x {lay['node_type']} x {lay['ppn']} processes, "
                             f"allocation has {len(node.all_hosts)} x {node.node_type} x {node.cores} cores")
    return lay


def limbs(bits: int) -> int:
    """Elemental's gmp::num_limbs for a precision (SetPrecision, as GMP's mpf_set_prec)."""
    return (max(bits, 53) + 127) // 64 + 1


def convert_rank_file(src: Path, dst: Path, n_from: int, n_to: int):
    """One rank's checkpoint file at n_to limbs a number: blocks of (int64 height, int64 width, height x width
    numbers); a number keeps its exponent and its |size| limbs, zeros after them (where the solver leaves whatever
    was there); with more than n_to limbs (n_to < n_from) only its n_to most significant, its size n_to with its
    sign (truncated, as GMP's mpf). The file must end at a block's end and no number may have more than n_from
    limbs: else it is not of that precision."""
    b = src.read_bytes()
    rec = 12 + 8 * n_from
    out = bytearray()
    zeros = bytes(8 * n_to)
    i = 0
    while i < len(b):
        if len(b) - i < 16:
            raise SolverFormatError(f"{src}: incomplete block header at byte {i}")
        h, w = struct.unpack_from("<qq", b, i)
        if h < 0 or w < 0:
            raise SolverFormatError(f"{src}: invalid block dimensions {h} x {w} at byte {i}")
        out += b[i:i + 16]
        i += 16
        end = i + h * w * rec
        if end > len(b):
            raise SolverFormatError(f"{src}: a block of {h} x {w} numbers runs past the file's end at {n_from} limbs a "
                                    f"number: not a checkpoint of that precision")
        while i < end:
            s = struct.unpack_from("<i", b, i)[0]
            a = abs(s)
            if a > n_from:
                raise SolverFormatError(f"{src}: a number with {a} limbs in a checkpoint of {n_from}")
            if a > n_to:
                out += struct.pack("<i", n_to if s > 0 else -n_to) + b[i + 4:i + 12] \
                    + b[i + 12 + 8 * (a - n_to):i + 12 + 8 * a]
            else:
                out += b[i:i + 12 + 8 * a] + zeros[:8 * (n_to - a)]
            i += rec
    dst.unlink(missing_ok=True)       # a new file: the old name may be a hard link of kept/ (CheckpointStore.keep)
    dst.write_bytes(out)


def _link_generation(src, dest, names):
    """Only rank data can be shared. The solver may rewrite its metadata in place."""
    for n in names:
        os.link(src / n, dest / n)
    for n in ("block_timings", "checkpoint.json"):
        shutil.copy(src / n, dest / n)


def _records(directory, limit):
    entries = directory.iterdir() if directory.exists() else ()
    numbers = (int(p.name) for p in entries if p.name.isdigit())
    return (k for k in numbers if k <= limit)


class CheckpointStore:
    """Active and retained generations of one Elemental checkpoint directory."""

    def __init__(self, ck: Path):
        self.ck = ck
        self._converted = None
        self._checked = None

    @contextmanager
    def _stage(self, files):
        # The run has one writer. A retry or restore also reclaims a killed conversion.
        stage = self.ck / ".bootlab-checkpoint.new"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir()
        try:
            yield stage
            # Publish the pointer last, only after all ranks have been staged successfully.
            self.invalidate_aux()
            for n in (*files, "checkpoint.json"):
                os.replace(stage / n, self.ck / n)
        finally:
            shutil.rmtree(stage)

    def metadata(self) -> dict:
        data = json.loads((self.ck / "checkpoint.json").read_text())
        g = data["current"]
        if type(g) is not int or g < 0:
            raise ValueError(f"{self.ck}: invalid checkpoint generation")
        return data

    def generation(self) -> int:
        return self.metadata()["current"]

    def current_generation(self):
        return self.generation() if (self.ck / "checkpoint.json").is_file() else None

    def before_kept(self):
        return (self.ck / "checkpoint.json").is_file() and not (self.ck / "kept").exists()

    @staticmethod
    def layout(directory: Path):
        return json.loads((directory / "layout.json").read_text())

    kept_layout = staticmethod(kept_layout)

    def active_precision(self, lay: dict, default_bits: int) -> int:
        """A converted generation can be active before the next solve has a retained layout."""
        active = self.generation()
        if lay["generation"] == active:
            return lay.get("precision", default_bits)
        if self._converted is not None and self._converted[0] == active:
            return self._converted[1]
        raise SolverFormatError(f"{self.ck}: active generation {active} has no matching precision; "
                                f"selected layout is for generation {lay['generation']}")

    def invalidate_aux(self):
        """Discard the external corrector's matrices and directions (SDPB save_solver_state)."""
        for name in (".schur", ".int_ck", ".ext_ck"):
            folder = self.ck / name
            if folder.is_symlink():
                folder.unlink()
            elif folder.is_dir():
                pattern = SCHUR_FILE if name == ".schur" else _AUX_FILE
                for f in folder.iterdir():
                    if pattern.fullmatch(f.name):
                        f.unlink()

    @property
    def retained(self) -> Path:
        d = self.ck / "kept"
        if self.ck.is_symlink() or d.is_symlink():
            raise ValueError(f"symlinked checkpoint directory: {d}")
        return d

    def record_path(self, record: int) -> Path:
        if type(record) is not int or record < 1:
            raise ValueError(f"invalid checkpoint record {record}")
        return self.retained / str(record)

    def keep(self, record: int, lay: dict, *, default_bits=None):
        if not (self.ck / "checkpoint.json").exists():
            return None
        t = time.time()
        g = self.generation()
        kept = self.record_path(record)
        names = rank_files(lay, g)
        wait_present(self.ck, names, "checkpoint")
        sizes = _rank_sizes(self.ck, lay, names, self._checked, default_bits)
        self._checked = lay.get("precision", default_bits), sizes
        new = kept.with_suffix(".new")
        shutil.rmtree(new, ignore_errors=True)
        new.mkdir(parents=True)
        _link_generation(self.ck, new, names)
        (new / "layout.json").write_text(json.dumps({**lay, "generation": g, "rank_bytes": sizes}) + "\n")
        shutil.rmtree(kept, ignore_errors=True)
        new.rename(kept)
        return {"generation": g, "files": len(names) + 3, "seconds": round(time.time() - t, 1)}

    def import_kept(self, record: int, snapshot: Path) -> Path:
        """Bring an endpoint snapshot back under its original record number for resume."""
        kept_layout(snapshot)
        kept = self.record_path(record)
        new = kept.with_suffix(".new")
        shutil.rmtree(new, ignore_errors=True)
        shutil.copytree(snapshot, new, copy_function=os.link)
        shutil.rmtree(kept, ignore_errors=True)
        new.rename(kept)
        return kept

    def kept_for(self, records: int, *, exact: bool = False):
        """The newest kept/<k> with k <= records, or only kept/<records> when exact. None if absent."""
        d = self.retained
        if exact:
            kept = d / str(records)
            return kept if kept.is_dir() else None
        k = max(_records(d, records), default=None)
        return d / str(k) if k is not None else None

    def jump_layout(self, record: int, node=None, ppn=None) -> dict:
        """Check the saved generation and MPI layout before a jump retry changes the run."""
        kept = self.record_path(record)
        try:
            return kept_layout(kept, node, ppn)
        except (OSError, KeyError, TypeError, ValueError) as err:
            raise SystemExit(f"jump retry needs the checkpoint for record {record} ({kept}): {err}") from err

    def prune(self, records: int, keep: int, *, protect: int = 0):
        """Keep the last `keep` snapshots and any source still needed for a jump rollback."""
        d = self.retained
        for k in sorted(_records(d, records))[:-keep]:
            if k != protect:
                shutil.rmtree(d / str(k))

    def restore(self, kept: Path) -> int:
        """Validate the entire source before replacing the active generation or pruning records."""
        record = int(kept.name)
        if kept.absolute() != self.record_path(record).absolute():
            raise ValueError(f"{kept} is not a record of {self.ck}; import_kept first")
        return self._restore(kept, kept_layout(kept))

    def restore_jump(self, record: int, node, ppn) -> int:
        """Use the exact snapshot whose ranks and allocation jump_layout just validated."""
        lay = self.jump_layout(record, node, ppn)
        return self._restore(self.record_path(record), lay)

    def _restore(self, kept, lay):
        record, g = int(kept.name), lay["generation"]
        names = set(rank_files(lay, g))
        with self._stage((*names, "block_timings")) as stage:
            _link_generation(kept, stage, names)
        self._converted = None
        for f in self.ck.iterdir():
            if RANK_FILE.fullmatch(f.name) and f.name not in names:
                f.unlink()
        for p in self.retained.iterdir():
            if re.fullmatch(r"\d+\.new", p.name):
                shutil.rmtree(p)
            elif p.name.isdigit() and int(p.name) > record:
                if "rank_bytes" in lay:
                    shutil.rmtree(p)
                else:  # A truncated legacy file can end on a block boundary. Keep a fallback.
                    p.rename(p.with_name(f"{p.name}.rollback-{time.time_ns()}"))
        return g

    def convert(self, lay: dict, bits_from: int, bits_to: int) -> int:
        """Publish g + 1 only after every rank converts; kept hard links always retain their data."""
        ck = self.ck
        meta = json.loads((ck / "checkpoint.json").read_text())
        g = meta["current"]
        names = rank_files(lay, g + 1)
        with self._stage(names) as stage:
            sources = (ck / n for n in rank_files(lay, g))
            targets = (stage / n for n in names)
            with ProcessPoolExecutor(max_workers=min(len(names), os.cpu_count() or 1, 32)) as pool:
                list(pool.map(convert_rank_file, sources, targets, repeat(limbs(bits_from)), repeat(limbs(bits_to))))
            meta.update(current=g + 1, backup=g)
            (stage / "checkpoint.json").write_text(json.dumps(meta, indent=4) + "\n")
        self._converted = (g + 1, bits_to)
        return g + 1
