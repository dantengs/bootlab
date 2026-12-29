"""One single-node MPI job per sampled Skydive Run. No service outside the Run."""
import os
import secrets
import select
import socket
import struct
import subprocess
import time

from . import execute
from .errors import StepFailed
from .numbers import frac
from .skydive_journal import save_json
from .skydive_state import in_box, moved


def must_save(opts, stride, step, x, dive):
    """The first step, a batch boundary and every possible stopping edge."""
    if dive.verdict != "stepped" or step in (1, opts["max_steps"]) or step % stride == 0:
        return True
    if opts.get("stop_on_negative") and frac(dive.navigator) < 0:
        return True
    return not in_box(moved(x, dive.ext_step, 1), map(frac, opts["box_min"]), map(frac, opts["box_max"]))


def message(mode, generation, log, argv):
    # Match execve. Do not split on whitespace, interpret a shell or accept NUL.
    fields = [os.fsencode(str(v)) for v in (mode, generation, log, *argv)]
    if any(b"\0" in v for v in fields):
        raise StepFailed("invalid NUL in resident request")
    data = b"\0".join(fields) + b"\0"
    if len(data) > 1024*1024:
        raise StepFailed("resident request exceeds 1 MiB")
    return struct.pack("!I", len(data)) + data


class Session:
    def __init__(self, run):
        self.run = run
        self.mode = run.execution
        self.proc = self.channel = None
        self.procs = None
        self.log = run.dir / f"session-{time.time_ns()}"
        self.info = dict(mode=self.mode, calls=0)
        self.durable = True

    def _launch(self, argv, procs, log):
        site, node = self.run.site, self.run.node
        self.run.times.update(launch_ns=time.monotonic_ns(), launch_wall_ns=time.time_ns())
        return execute.launch(site, node, argv, procs, 1, node.mem_mb - site.driver_reserve_mb, True, log,
                              hosts=node.spread())

    def _wait(self, stream, deadline=None):
        # The solver's own stopping rules apply. Only the protocol handshake
        # has a deadline. Detect a dead launcher even if a rank still has an fd.
        while not select.select([stream], [], [], 0.5)[0]:
            if self.proc.poll() is not None:
                raise StepFailed(f"MPI session exited {self.proc.returncode}, see {self.log}.err")
            if deadline is not None and time.monotonic() >= deadline:
                raise StepFailed(f"MPI session startup timed out, see {self.log}.err")

    def _expect(self, byte, deadline=None):
        self._wait(self.channel, deadline)
        got = self.channel.recv(1)
        if got != byte:
            raise StepFailed(f"unexpected MPI session response {got!r}, see {self.log}.err")

    def _start(self, program, procs):
        key = secrets.token_hex(16)
        self.procs = procs
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind("\0" + key)
            server.listen(1)
            self.proc = self._launch([program, "--bootlab-session", key, "--precision", "512"], procs, self.log)
            deadline = time.monotonic() + 120
            self._wait(server, deadline)
            self.channel, _ = server.accept()
            peer = self.channel.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
            pid, uid, _ = struct.unpack("3i", peer)
            if uid != os.geteuid():
                raise StepFailed("unexpected MPI session owner")
            self._expect(b"R", deadline)
            self.info.update(root_pid=pid, ready_ns=time.monotonic_ns(), procs=procs)

    def __call__(self, argv, procs, log):
        if self.mode == "process":
            code = self._launch(argv, procs, log).wait()
            self.run.times["return_ns"] = time.monotonic_ns()
            return code
        try:
            if argv[0] != self.run.dynamical_sdp or self.procs not in (None, procs):
                raise StepFailed("resident solver or process layout changed")
            if self.proc is None:
                self._start(argv[0], procs)
            log.with_suffix(".cmd").write_text(" ".join(map(str, argv)) + "\n")
            self.before = self.run.ck_store.current_generation()
            data = message(self.mode, self.before, log, argv)
            self.info["calls"] += 1
            self.run.times.update(session=self.log.name, call=self.info["calls"], send_ns=time.monotonic_ns())
            self.channel.sendall(data)
            self._expect(b"K" if self.mode == "mpi" else b"?")
            self.run.times["response_ns"] = time.monotonic_ns()
            return 0
        except OSError as exc:
            raise StepFailed(f"MPI session failed, see {self.log}.err: {exc}") from exc

    def commit(self, x, step, dive):
        if self.mode in ("state", "resident"):
            # The worker has flushed the full step summaries. Only a valid
            # non-terminal result may remain volatile until the next batch.
            if dive.verdict == "aborted" and dive.reason.startswith("failed:"):
                raise StepFailed(f"resident output rejected: {dive.reason}")
            self.durable = must_save(self.run.opts, self.run.stride, step, x, dive)
            # A periodic save during this call advances the on-disk generation.
            # Finish that generation at the external step and bind the journal.
            if not self.durable and self.run.ck_store.current_generation() != self.before:
                self.durable = True
            self.run.times["decision_ns"] = time.monotonic_ns()
            try:
                self.channel.sendall(b"D" if self.durable else b"M")
                self._expect(b"K")
            except OSError as exc:
                raise StepFailed(f"MPI checkpoint failed, see {self.log}.err: {exc}") from exc
        if self.mode != "process":
            self.run.times.update(return_ns=time.monotonic_ns(), durable=self.durable)

    def close(self, *, failed=False):
        if self.proc is None:
            return
        proc, self.proc = self.proc, None
        self.info["stop_ns"] = time.monotonic_ns()
        try:
            if self.channel is not None:
                with self.channel:
                    if not failed:
                        self.channel.sendall(struct.pack("!I", 0))
            if failed:
                # Let every rank see socket EOF before resorting to signals.
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
            elif proc.wait(timeout=60) != 0:
                raise StepFailed(f"MPI session exit {proc.returncode}, see {self.log}.err")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            self.info.update(exit_ns=time.monotonic_ns(), code=proc.returncode, failed=failed)
            save_json(self.log.with_suffix(".json"), self.info)
