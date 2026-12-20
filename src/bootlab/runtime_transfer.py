"""Tar streams and direct TCP copies, independent of the launch scheduler."""
import io
import os
import shlex
import shutil
import socket
import subprocess
import tarfile
from pathlib import Path

from .runtime_site import Site

# Copies with transfer srun: a light srun step on the target runs receive.py (the site's python), node 0 sends
# its tar over a direct TCP connection. Through Slurm's own stdin forwarding a copy ran at 39 MB/s, and sbcast
# crashed with a bus error twice (2.6 GB: 70 and 68 s; sbcast core dumped); a direct
# connection runs at the network's speed. receive.py says how the receiver keeps other users out.
RECEIVE = Path(__file__).resolve().parent / "receive.py"


def small_tar(files: list) -> bytes:
    """A tar of small files of node 0 under their paths from / (for tar -C / -xf - on another node)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as t:
        for f in files:
            t.add(str(f), arcname=str(f).lstrip("/"))
    return buf.getvalue()


def tar_argv(site: Site, *args) -> list:
    """tar in the image, with the site's binds."""
    binds = [x for b in site.binds for x in ("--bind", b)]
    return ["apptainer", "exec", *binds, site.sif, "tar", *map(str, args)]


def remote_tar(site: Site, *args, before: str = "") -> str:
    """The same as a shell command on another node; before: shell text in front of tar in the same pipeline (a
    file list into tar -T -). Over ssh apptainer comes from multinode.remote_setup; an srun step has the
    driver's environment."""
    tar = " ".join(shlex.quote(a) for a in tar_argv(site, *args))
    setup = f"{site.multinode['remote_setup']} > /dev/null 2>&1; " if site.transfer == "ssh" else ""
    return f"{setup}{before}{tar}"


def _copy_process(argv, **kwargs):
    """A full stderr pipe can stop either end before the tar has reached EOF."""
    from tempfile import TemporaryFile
    errors = TemporaryFile()
    try:
        proc = subprocess.Popen(argv, stderr=errors, **kwargs)
    except BaseException:
        errors.close()
        raise
    proc.stderr = errors  # keep it for the diagnostic and close it with the other streams in Popen.__exit__
    return proc


def _copy_tail(proc):
    err = proc.stderr
    err.seek(max(0, err.seek(0, os.SEEK_END) - 1200))  # at most 300 UTF-8 characters needed
    return err.read(1200)


def _copy_error(send, recv, what):
    sent, received = send.wait(), recv.wait()
    if sent or received:
        tail = (_copy_tail(send) + _copy_tail(recv)).decode(errors="replace")[-300:]
        return f"{what}: tar exit {sent}/{received} {tail}"


def _close_copy(*processes):
    """Abort unfinished copies, reap the children and close all descriptors, including on partial launch."""
    for proc in processes:
        if proc is not None:
            with proc:
                if proc.poll() is None:
                    proc.kill()


def stream(send_argv: list, recv_argv: list, what: str, stdin: bytes = None):
    """send's stdout into recv's stdin (a tar pipe between two nodes). Finish with finish_streams."""
    send = _copy_process(send_argv, stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                         stdout=subprocess.PIPE)
    recv = None
    try:
        recv = _copy_process(recv_argv, stdin=send.stdout, stdout=subprocess.DEVNULL)
        send.stdout.close()
        if stdin is not None:
            with send.stdin:
                send.stdin.write(stdin)
        return send, recv, what
    except BaseException:
        _close_copy(send, recv)
        raise


def finish_streams(pipes: list) -> list:
    """Start the whole batch before waiting. Reap even a partially launched batch."""
    started = []
    try:
        started.extend(pipes)
        return [error for send, recv, what in started if (error := _copy_error(send, recv, what))]
    finally:
        for send, recv, _ in started:
            _close_copy(send, recv)


def tcp_stream(host: str, send_argv: list, recv_argv: list, bind: str, peer: str, token: str) -> str:
    """Run one authenticated receiver and send a stream, closing both processes even on partial launch."""
    env = {**os.environ, "BOOTLAB_COPY_TOKEN": token, "BOOTLAB_COPY_BIND": bind, "BOOTLAB_COPY_PEER": peer}
    recv = _copy_process(recv_argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    send = None
    try:
        with recv.stdout:
            line = recv.stdout.readline().strip()
        if not line.isdigit():
            recv.kill()
            recv.wait()
            return f"{host}: no receiver ({line!r} {_copy_tail(recv).decode(errors='replace')[-300:]})"
        send = _copy_process(send_argv, stdout=subprocess.PIPE)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as c:
            c.bind((peer, 0))
            c.settimeout(60)
            c.connect((bind, int(line)))
            c.settimeout(None)
            c.sendall(token.encode())
            with c.makefile("wb") as f:
                shutil.copyfileobj(send.stdout, f, 1 << 20)
            c.shutdown(socket.SHUT_WR)
        return _copy_error(send, recv, host)
    except OSError as e:
        return f"{host}: {e}"
    finally:
        _close_copy(send, recv)
