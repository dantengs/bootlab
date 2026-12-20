"""Real transfer subprocesses, without Slurm or SSH."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bootlab import execute  # noqa: E402


def child(code):
    # A regression must fail the test instead of leaving a child blocked in a pipe forever.
    return [sys.executable, "-B", "-c", """
import os, sys, threading
timer = threading.Timer(10, os._exit, (98,))
timer.daemon = True
timer.start()
""" + code]


NOISY = "sys.stderr.buffer.write(b'x' * (1 << 20)); sys.stderr.flush()\n"


class Transfers(unittest.TestCase):
    def setUp(self):
        self.children = []
        popen = subprocess.Popen

        def record(*args, **kwargs):
            proc = popen(*args, **kwargs)
            self.children.append(proc)
            return proc

        self.enterContext(mock.patch.object(execute.subprocess, "Popen", side_effect=record))

    def tearDown(self):
        for proc in self.children:
            self.assertIsNotNone(proc.returncode)
            self.assertNotEqual(proc.returncode, 98, "transfer stalled")
            for f in (proc.stdin, proc.stdout, proc.stderr):
                if f is not None:
                    self.assertTrue(f.closed)

    def test_stderr_on_both_ends_and_large_stdin(self):
        sender = child(NOISY + "sys.stdout.buffer.write(sys.stdin.buffer.read())")
        receiver = child(NOISY + "assert sys.stdin.buffer.read() == b'a' * (1 << 20)")
        pipe = execute.stream(sender, receiver, "copy", b"a" * (1 << 20))
        self.assertEqual(execute.finish_streams([pipe]), [])

    def test_sender_failure_and_bounded_tail(self):
        sender = child(NOISY + "sys.stderr.write('last'); sys.exit(7)")
        receiver = child("sys.stdin.buffer.read()")
        pipe = execute.stream(sender, receiver, "copy")
        self.assertEqual(execute.finish_streams([pipe]), ["copy: tar exit 7/0 " + "x" * 296 + "last"])

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux find and awk")
    def test_local_tree_size_with_spaces(self):
        with tempfile.TemporaryDirectory(prefix="bootlab files ") as tmp:
            d = Path(tmp)
            (d / "one").write_bytes(b"1")
            (d / "two").write_bytes(b"123")
            self.assertEqual(execute.tree_size(None, SimpleNamespace(host="here"), "here", d), (2, 4))

    def test_copy_checks_all_peers_in_one_step_and_reports_bad_host(self):
        site = SimpleNamespace(transfer="srun", multinode={}, python=sys.executable)
        node = SimpleNamespace(others=["p1", "p2"])
        replies = [{}, {"p1": "1 5\n", "p2": "1 3\n"}]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(execute, "on_hosts", side_effect=replies) as run, \
                mock.patch.object(execute, "tar_argv"), mock.patch.object(execute, "tcp_copy", return_value=None):
            src = Path(tmp) / "sdp"
            src.mkdir()
            (src / "f").write_bytes(b"12345")
            with self.assertRaisesRegex(execute.StepFailed, "to p2: .*want"):
                execute.distribute(site, node, src)
        self.assertEqual(run.call_count, 2)  # one mkdir and one verification across both nodes
        self.assertEqual(run.call_args.args[3], node.others)

    def test_partial_launch_reaps_previous_pair_and_new_sender(self):
        sleeper = child("import time; time.sleep(30)")
        receivers = [sleeper, [sys.executable + ".missing"]]
        site = SimpleNamespace(transfer="ssh", multinode={"copy_streams": 2})
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(execute, "on_hosts"), \
                mock.patch.object(execute, "tar_argv", return_value=sleeper), mock.patch.object(execute, "remote_tar"), \
                mock.patch.object(execute, "remote_argv", side_effect=receivers):
            src = Path(tmp) / "sdp"
            src.mkdir()
            (src / "a").touch()
            (src / "b").touch()
            with self.assertRaises(FileNotFoundError):
                execute.distribute(site, SimpleNamespace(others=["peer"]), src)
            self.assertEqual(list(Path(tmp).iterdir()), [src])
        self.assertEqual(len(self.children), 3)

    def tcp(self, receiver, sender):
        with mock.patch.object(execute, "srun_light", return_value=child(receiver)), \
                mock.patch.object(execute, "copy_address", return_value="127.0.0.1"):
            return execute.tcp_copy(SimpleNamespace(python=sys.executable), SimpleNamespace(host="local"),
                                    "peer", child(sender), Path("."))

    def test_tcp_both_exit_codes_and_receiver_diagnostics(self):
        receiver = NOISY + """
import socket
with socket.socket() as server:
    server.bind(('127.0.0.1', 0))
    server.listen()
    print(server.getsockname()[1], flush=True)
    with server.accept()[0] as client:
        with client.makefile('rb') as f:
            assert f.read() == os.environ['BOOTLAB_COPY_TOKEN'].encode() + b'data'
sys.stderr.write('end')
sys.exit(9)
"""
        sender = NOISY + "sys.stdout.buffer.write(b'data'); sys.exit(7)"
        self.assertEqual(self.tcp(receiver, sender), "peer: tar exit 7/9 " + "x" * 297 + "end")

    def test_tcp_no_receiver(self):
        error = self.tcp(NOISY + "print('failed', flush=True)", "pass")
        self.assertEqual(error, "peer: no receiver (b'failed' " + "x" * 300 + ")")
        self.assertEqual(len(self.children), 1)

    def test_tcp_socket_failure_reaps_both_children(self):
        sleep = "import time; time.sleep(30)"
        with mock.patch.object(execute.socket, "socket", side_effect=OSError("socket failed")):
            self.assertEqual(self.tcp("print(1234, flush=True); " + sleep, sleep), "peer: socket failed")
        self.assertEqual(len(self.children), 2)
