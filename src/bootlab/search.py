"""Small, deterministic primitives for point-table search.

The driver is the only journal writer. Workers must never share generator output or
checkpoint directories; resource planning alone does not make those paths safe.
"""
import json
import os
import shutil
import stat
from contextlib import contextmanager
from pathlib import Path

from .numbers import frac


def _plain_path(path):
    """Do not follow symbolic links or Windows junctions."""
    return not path.is_symlink() and not getattr(path, 'is_junction', lambda: False)()


def check_file(path, *, fd=None):
    """A run's writable files must be private regular files, or absent."""
    try:
        info = path.lstat() if fd is None else os.fstat(fd)
    except FileNotFoundError:
        return
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f'unsafe run file: {path}')


def _check_dir(path):
    if not _plain_path(path) or (path.exists() and not path.is_dir()):
        raise ValueError(f'unsafe run directory: {path}')


def check_run_paths(run_dir):
    """Check existing destinations before writing PID, status or new attempt directories."""
    root = Path(run_dir)
    _check_dir(root)
    for name in ('driver.pid', 'driver.log', 'feasibility-inputs.json', 'result.json', 'result.json.new',
                 'summary.md', 'queue.jsonl', 'points.jsonl', 'queue.jsonl.tail', 'points.jsonl.tail'):
        check_file(root / name)
    for folder in (root / 'points', root / 'checkpoint'):
        _check_dir(folder)
        if folder.exists():
            for child in folder.iterdir():
                if child.name.isdecimal():
                    _check_dir(child)


@contextmanager
def open_journal(path, mode, permissions=0o666):
    """Never truncate on open. Check the actual descriptor before modifying a journal or lock."""
    path = Path(path)
    _check_dir(path.parent)
    check_file(path)

    def opener(name, flags):
        if flags & os.O_TRUNC:
            raise ValueError('cannot truncate a journal on open')
        return os.open(name, flags | getattr(os, 'O_NOFOLLOW', 0), permissions)

    with open(path, mode, opener=opener) as stream:
        check_file(path, fd=stream.fileno())
        yield stream


def read_log(path, repair=False):
    """Read JSON objects; preserve a torn last append before truncating it."""
    path = Path(path)
    if not path.exists() and not path.is_symlink():
        return []
    records = []
    with open_journal(path, 'r+b' if repair else 'rb') as stream:
        while raw := stream.readline():
            offset = stream.tell() - len(raw)
            if not raw.strip():
                continue
            try:
                item = json.loads(raw)
            except (ValueError, UnicodeDecodeError) as exc:
                if raw.endswith(b'\n'):
                    raise ValueError(f'{path}: invalid journal record') from exc
                if not repair:
                    raise ValueError(f'{path}: incomplete final journal record; repair required') from exc
                with open_journal(path.with_suffix(path.suffix + '.tail'), 'ab') as tail:
                    tail.write(raw + b'\n')
                    tail.flush()
                    os.fsync(tail.fileno())
                stream.truncate(offset)
                break
            if not isinstance(item, dict):
                raise ValueError(f'{path}: journal records must be objects')
            records.append(item)
            if repair and not raw.endswith(b'\n'):
                stream.write(b'\n')
    return records


def append(path, record):
    """Append one complete UTF-8 record. Caller serializes all writes."""
    with open_journal(path, 'ab') as stream:
        stream.write((json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8'))
        stream.flush()
        os.fsync(stream.fileno())


def replay(queue, results):
    """Return (known, pending), validating identities and retaining queue order.

    An aborted attempt is not a result and remains pending. A later attempt can
    complete it. Duplicate terminal results or unknown ids are corrupt history.
    """
    proposed = {}
    for item in queue:
        i = item.get('id')
        if type(i) is not int or i < 0 or i in proposed or not isinstance(item.get('x'), list):
            raise ValueError('invalid or duplicate queued point')
        proposed[i] = item
    known = {}
    for item in results:
        i = item.get('id')
        if type(i) is not int or i not in proposed or item.get('x') != proposed[i]['x']:
            raise ValueError('result does not match queued point')
        verdict = item.get('verdict')
        if verdict not in ('allowed', 'excluded', 'undecided', 'skipped', 'aborted'):
            raise ValueError('unknown point verdict')
        if i in known:
            raise ValueError('result follows terminal point')
        if verdict != 'aborted':
            known[i] = item
    return known, [item for i, item in proposed.items() if i not in known]


def distance2(a, b, scale):
    """Squared scaled distance, calculated without losing decimal precision."""
    if not (len(a) == len(b) == len(scale)) or not scale:
        raise ValueError('coordinate dimensions do not match')
    aa, bb, ss = ([frac(v) for v in values] for values in (a, b, scale))
    if any(v <= 0 for v in ss):
        raise ValueError('coordinates and positive scales must be finite')
    return sum(((x - y) / s) ** 2 for x, y, s in zip(aa, bb, ss))


def nearest(x, checkpoints, scale, radius=None):
    """Return the nearest entry, ties newest first; None if beyond radius.

    Entries have id, x, and sequence (creation order). The caller must only
    supply complete, layout-compatible checkpoints.
    """
    if not checkpoints:
        return None
    winner = min(checkpoints, key=lambda c: (distance2(x, c['x'], scale), -c['sequence']))
    if radius is not None:
        r = frac(radius)
        if r <= 0:
            raise ValueError('radius must be finite and positive')
        if distance2(x, winner['x'], scale) > r ** 2:
            return None
    return winner


def eviction_order(checkpoints, pending, recent, scale, count):
    """Return safe eviction candidates in deletion order, preserving in-use sources.

    last_used is a monotonically increasing sequence; the caller keeps sources
    pinned while a worker is reading them as well as pending nearest sources.
    """
    if type(count) is not int or count < 1:
        raise ValueError('count must be positive')
    protected = {c['id'] for x in pending if (c := nearest(x, checkpoints, scale)) is not None}
    reference = recent[-count:]
    if not reference:
        return []
    candidates = [c for c in checkpoints if c['id'] not in protected and not c.get('in_use', False)]
    return sorted(candidates, key=lambda c: (-min(distance2(c['x'], x, scale) for x in reference),
                                              c['last_used'], c['sequence']))


def slot_capacity(cores, memory_mb, reserve_mb, slot_cores, slot_memory_mb):
    """Maximum slots on one node from both physical cores and usable memory."""
    values = (cores, memory_mb, reserve_mb, slot_cores, slot_memory_mb)
    if any(type(v) is not int for v in values) or min(cores, memory_mb, slot_cores, slot_memory_mb) <= 0 or reserve_mb < 0:
        raise ValueError('slot resources must be positive integer quantities')
    capacity = min(cores // slot_cores, max(0, memory_mb - reserve_mb) // slot_memory_mb)
    if capacity < 1:
        raise ValueError('one slot does not fit on the node')
    return capacity


def _tree_bytes(path):
    """Refuse linked or unusual entries before computing a deletion's size."""
    total = 0
    def fail(error):
        raise error
    for root, dirs, files in os.walk(path, followlinks=False, onerror=fail):
        for name in dirs + files:
            entry = Path(root) / name
            if not _plain_path(entry):
                raise ValueError(f'refusing linked checkpoint entry: {entry}')
            if entry.is_file():
                total += entry.stat().st_size
            elif not entry.is_dir():
                raise ValueError(f'refusing unusual checkpoint entry: {entry}')
    return total


def prune_checkpoints(run_dir, verified_rows, *, keep=20, protected=()):
    """Prune only committed, independently reverified terminal attempts.

    ``verified_rows`` is in commit order and must come from durable journal
    rows revalidated against their outputs. The single driver calls this only
    between solves. Other attempts are never inspected or removed; ``protected``
    contains point ids still in use. The newest two eligible directories are
    always retained, without asserting that they are restorable generations.
    Missing directories are harmless, so retrying after a crash is safe. Each
    deletion has a durable intent and, if completed, a completion record.
    """
    if type(keep) is not int or keep < 2:
        raise ValueError('keep must be an integer of at least two')
    run_dir = Path(run_dir)
    _check_dir(run_dir)
    root = run_dir / 'checkpoint'
    if not root.exists():
        return []
    if not _plain_path(root) or not root.is_dir():
        raise ValueError(f'unsafe checkpoint root: {root}')
    journal = run_dir / 'files.jsonl'
    check_file(journal.with_suffix('.jsonl.tail'))
    read_log(journal, repair=True)
    entries, seen = [], set()
    for row in verified_rows:
        i, attempt = row.get('id'), row.get('attempt')
        if (type(i) is not int or i < 0 or type(attempt) is not int or attempt < 1
                or row.get('verdict') not in ('allowed', 'excluded', 'undecided', 'skipped')):
            raise ValueError('checkpoint candidate is not a committed terminal attempt')
        if (i, attempt) in seen:
            raise ValueError('duplicate checkpoint candidate')
        seen.add((i, attempt))
        parent, path = root / str(i), root / str(i) / str(attempt)
        if not _plain_path(parent) or not _plain_path(path):
            raise ValueError(f'unsafe checkpoint path: {path}')
        if path.exists():
            if not parent.is_dir() or not path.is_dir():
                raise ValueError(f'checkpoint is not a directory: {path}')
            entries.append((i, attempt, path))
    protected = set(protected)
    recent = {(i, n) for i, n, _ in entries[-keep:]}
    removed = []
    for i, attempt, path in entries:
        if i in protected or (i, attempt) in recent:
            continue
        size = _tree_bytes(path)
        record = {'kind': 'checkpoint', 'id': i, 'attempt': attempt, 'bytes': size}
        append(journal, {**record, 'action': 'delete_intent'})
        shutil.rmtree(path)
        append(journal, {**record, 'action': 'deleted'})
        removed.append((i, attempt))
    return removed
