"""Single-node Linux transfer of sealed SDPB archives. No matrix passes through a Python JSON decoder."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
import mmap
import os
import re
import secrets
import selectors
import socket
import stat
import struct
import subprocess
import tarfile
import threading
import time

from . import execute
from .sdpx_o2 import AXES, command, generator_env, number, require, validate_point
from .sdpx_sampled import save

NAMES = ("c", "plus_0", "plus_1")
MEMBERS = {"control.json", "objectives.json"} | {
    f"block_{kind}_{n}.json" for kind in ("info", "data") for n in range(34)
}
SIZE = 146, 34
LIMIT = 128 * 1024 * 1024


def check_receipt(row, point, index):
    require(row["schema"] == "sdpx-o2-memfd/1" and row["index"] == index
            and (row["precision"], row["lambda"], row["piv"]) == (512, 11, 119)
            and row["sigma_anchor"] == [0.515, 1.508], "wrong worker model or out-of-order reply")
    require(len(row["point"]) == 2 and all(isinstance(x, str) and abs(number(x) - number(y)) < number("1e-151")
                                           for x, y in zip(row["point"], point)), "wrong memory point")
    require(isinstance(row["objective_offset"], str) and number(row["objective_offset"]).is_finite(),
            "invalid objective constant")
    require(isinstance(row["files"], dict) and set(row["files"]) == MEMBERS
            and re.fullmatch("[0-9a-f]{64}", row["layout"]), "wrong sampled inventory")
    require(type(row["fd"]) is int and row["fd"] > 2 and type(row["size"]) is int and 1024 <= row["size"] <= LIMIT,
            "invalid memory descriptor")
    for key in ("setup_s", "build_s", "convert_s", "memory_s"):
        require(math.isfinite(row[key]) and row[key] >= 0, "invalid worker timing")


def pin(stack, pid, row):
    import fcntl
    # Some standalone CPython builds omit the Linux UAPI symbols. The four
    # low bits forbid further seals, shrinking, growing and writes.
    get_seals = getattr(fcntl, "F_GET_SEALS", 1024 + 10)
    fd = os.open(f"/proc/{pid}/fd/{row['fd']}", os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    stack.callback(os.close, fd)
    st = os.fstat(fd)
    require(stat.S_ISREG(st.st_mode) and st.st_size == row["size"] and fcntl.fcntl(fd, get_seals) & 15 == 15,
            "unsealed or truncated memory panel")
    return fd


@contextmanager
def archive(fd):
    with mmap.mmap(fd, 0, access=mmap.ACCESS_READ) as buf, tarfile.open(fileobj=buf, mode="r:") as tar:
        yield buf, tar


def verify(panel):
    row, fd = panel
    with archive(fd) as (buf, tar):
        seen = set()
        for m in tar:
            require(m.name in MEMBERS and m.name not in seen and m.isreg() and not m.sparse
                    and 0 < m.size <= len(buf) - m.offset_data, "invalid memory member")
            with memoryview(buf)[m.offset_data:m.offset_data + m.size] as view:
                require(hashlib.sha256(view).hexdigest() == row["files"][m.name], f"memory mismatch in {m.name}")
            seen.add(m.name)
        require(seen == MEMBERS, "incomplete memory archive")
        obj = json.load(tar.extractfile("objectives.json"))
        control = json.load(tar.extractfile("control.json"))
        require((len(obj["b"]), control["num_blocks"]) == SIZE and obj["constant"] == row["objective_offset"],
                "memory SDP dimensions or objective changed")


def materialize(panel, dest, manifest):
    """Only an optimal center becomes a regular SDPB directory, from the exact solve input."""
    row, fd = panel
    dest.mkdir()
    with archive(fd) as (buf, tar):
        for m in tar:
            require(m.name in MEMBERS and m.isreg(), "unexpected endpoint member")
            with (dest / m.name).open("xb") as out, memoryview(buf)[m.offset_data:m.offset_data + m.size] as view:
                require(hashlib.sha256(view).hexdigest() == row["files"][m.name], "endpoint digest mismatch")
                out.write(view)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("".join(f"{(dest / name).resolve()}\0" for name in sorted(MEMBERS)))


class Workers:
    """Warm generators belong to one Run only. A failed run closes every pipe."""
    def __init__(self):
        self.processes = []
        self.indices = {}

    def close(self):
        for p in self.processes:
            p.stdin.close()
        for p in self.processes:
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            p.stdout.close()
        self.processes.clear()
        self.indices.clear()

    def generate(self, stack, panels, program, points, logs, cores, stall):
        start = time.monotonic()
        require(cores > 0, "expected at least one generator core")
        require(tuple(points) == NAMES, "expected center, plus_0, plus_1 in coordinate order")
        queue = [(name, [points[name][axis] for axis in AXES]) for name in NAMES]
        for _, point in queue:
            validate_point(point)
        logs.mkdir(parents=True, exist_ok=True)
        if not self.processes:
            count = min(cores, len(queue))
            args = [*command(program, cores // count, 11), "--mode", "skydive"]
            for i in range(count):
                with (logs / f"worker_{i}.err").open("wb") as err:
                    proc = subprocess.Popen(args, env=generator_env(), stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=err, bufsize=0)
                self.processes.append(proc)
                self.indices[proc] = 0

        def submit(proc):
            name, point = queue.pop(0)
            request = json.dumps(point).encode() + b"\n"
            require(len(request) <= 4096 and proc.stdin.write(request) == len(request), "invalid worker request")
            ready.register(proc.stdout, selectors.EVENT_READ, (proc, name, point, bytearray()))

        with selectors.DefaultSelector() as ready:
            for proc in self.processes:
                submit(proc)
            while ready.get_map():
                events = ready.select(stall)
                if not events:
                    raise execute.Stalled(f"SDPX generator: no output for {stall:g} s")
                for event, _ in events:
                    proc, name, point, data = event.data
                    chunk = os.read(event.fd, 32768)
                    require(chunk and len(data) + len(chunk) <= 32768, f"bad worker reply for {name}, see worker stderr")
                    data.extend(chunk)
                    if b"\n" not in data:
                        continue
                    require(data.count(b"\n") == 1 and data.endswith(b"\n"), "unsolicited worker output")
                    ready.unregister(proc.stdout)
                    row = json.loads(data)
                    check_receipt(row, point, self.indices[proc])
                    self.indices[proc] += 1
                    panels[name] = row, pin(stack, proc.pid, row)
                    if queue:
                        submit(proc)
        return time.monotonic() - start


@contextmanager
def publish(panels, root):
    """The container gets descriptors via SCM_RIGHTS, never /proc/<driver>/fd."""
    root.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        ready = stack.enter_context(selectors.DefaultSelector())
        stop, wake = (stack.enter_context(s) for s in socket.socketpair())
        ready.register(stop, selectors.EVENT_READ)
        paths = {}
        for name in NAMES:
            path = root / f"{name}.blmem-{secrets.token_hex(16)}"
            sock = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
            sock.bind("\0" + path.name)
            sock.listen(512)
            sock.setblocking(False)
            ready.register(sock, selectors.EVENT_READ, panels[name][1])
            path.touch(exist_ok=False)  # SDPB dispatches regular paths to its archive reader
            stack.callback(path.unlink, missing_ok=True)
            paths[name] = path

        def serve():
            while True:
                for event, _ in ready.select():
                    if event.fileobj is stop:
                        return
                    try:
                        conn, _ = event.fileobj.accept()
                        with conn:
                            cred = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
                            if struct.unpack("3i", cred)[1] == os.geteuid():
                                socket.send_fds(conn, [b"1"], [event.data])
                    except (BlockingIOError, ConnectionError):
                        continue

        thread = threading.Thread(target=serve, name="sdpx-panels", daemon=True)
        thread.start()
        try:
            yield paths
        finally:
            wake.close()
            thread.join()


def prepare(stack, panels, root, logs, cores=3):
    require(set(panels) == set(NAMES), "incomplete memory panel set")
    layouts = {row["layout"] for row, _ in panels.values()}
    require(len(layouts) == 1, "sampled layout changed between neighbours")
    layout, = layouts
    with ThreadPoolExecutor(min(cores, len(panels))) as pool:
        list(pool.map(verify, panels.values()))
    hashes = {}
    for name in NAMES:
        row, _ = panels[name]
        hashes[name] = row["files"]
        save(logs / f"{name}.json", {k: v for k, v in row.items() if k not in ("files", "fd")})
    save(logs / "panels.json", dict(layout=layout, files=hashes))
    return stack.enter_context(publish(panels, root)), layout
