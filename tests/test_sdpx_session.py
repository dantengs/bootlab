"""Small Linux protocol, restart and timing checks. No MPI installation is needed."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace as Namespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools/sdpx_navigator")]
from bootlab import inputs, sdpx_o2 as o2, sdpx_session as worker, sdpx_skydive as sky
from bootlab.errors import StepFailed
import session_timing as timing


class SessionPolicy(unittest.TestCase):
    def test_save_boundaries(self):
        options = dict(max_steps=15, box_min=["0", "0"], box_max=["1", "1"])
        x = {"a": "0.5", "b": "0.9"}
        d = Namespace(verdict="stepped", navigator="-1", ext_step=["0", "0.1"])
        self.assertEqual([i for i in range(1, 16) if worker.must_save(options, 4, i, x, d)], [1, 4, 8, 12, 15])
        self.assertTrue(worker.must_save(dict(options, stop_on_negative=True), 4, 2, x, d))
        d.ext_step[1] += "0000000000000000000000000000000001"
        self.assertTrue(worker.must_save(options, 4, 2, x, d))
        d.ext_step = None
        for d.verdict in ("aborted", "optimal"):
            self.assertTrue(worker.must_save(options, 4, 2, x, d))

    def test_config(self):
        base = dict(program=sys.executable, sha256=o2.file_sha256(sys.executable))
        def load(**opts):
            return o2.generator(Namespace(generators={"sdpx-o2": {**base, **opts}}))
        self.assertEqual(load(), base)
        with self.assertRaisesRegex(SystemExit, "memory"):
            load(execution="resident")
        for mode, stride in (("process", 2), ("mpi", 2), ("resident", 0), ("state", True),
                             ("state", "1"), ("invalid", 1)):
            with self.subTest(mode=mode, stride=stride), self.assertRaises(SystemExit):
                load(transport="memory", execution=mode, checkpoint_stride=stride)

    def test_request_is_an_argv(self):
        raw = worker.message("resident", 7, "test log", ["p", "1e-10", "--point", "' $value", ""])
        self.assertEqual(struct.unpack("!I", raw[:4])[0], len(raw)-4)
        self.assertEqual(raw[4:].split(b"\0"), [b"resident", b"7", b"test log", b"p",
                                               b"1e-10", b"--point", b"' $value", b"", b""])
        for text in ("a\0b", "x" * 1048576):
            with self.assertRaises(StepFailed):
                worker.message("mpi", 1, "log", [text])

    def test_atomic_journal(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sky.run_identity, "verify"):
            run = sky.Skydive.__new__(sky.Skydive)
            run.p, run.node, run.dir, run.opts = object(), object(), Path(tmp), {}
            run.ck_store, run.session, run.pending, run.costs = Mock(), Namespace(durable=False), [], {}
            path = run.dir/"solves.jsonl"
            path.write_text('{"step": 1}')  # old rows can lack a final newline
            run.record(dict(step=2, procs=2))
            self.assertEqual(run.records(), 2)
            self.assertEqual(path.read_text(), '{"step": 1}')
            run.ck_store.prune.assert_not_called()
            run.session.durable = True
            run.record(dict(step=3, procs=2))
            self.assertEqual(run.records(), 3)
            self.assertEqual([json.loads(s)["step"] for s in path.read_text().splitlines()], [1, 2, 3])
            run.ck_store.record_path.assert_called_once_with(3)
            run.ck_store.prune.assert_called_once_with(3, inputs.KEEP_CHECKPOINTS)
            prefix = path.read_bytes()
            run.session.durable = False
            run.record(dict(step=4, procs=2))
            run.session.durable = True
            run.ck_store.kept_layout.side_effect = ValueError("invalid destination")
            with self.assertRaises(ValueError):
                run.record(dict(step=5, procs=2))
            self.assertEqual(path.read_bytes(), prefix)
            self.assertEqual(run.ck_store.prune.call_count, 1)

    def test_terminal_batch_waits_for_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sky.run_identity, "verify"):
            run = sky.Skydive.__new__(sky.Skydive)
            run.p, run.node, run.dir, run.opts = object(), object(), Path(tmp), {}
            run.ck_store, run.session, run.pending, run.costs = Mock(), Namespace(durable=False), [], {}
            path = run.dir/"solves.jsonl"
            path.write_text('{"step": 1}\n')
            run.record(dict(step=2, procs=2, verdict="stepped"))
            run.session.durable = True
            run.record(dict(step=3, procs=2, verdict="optimal"))
            self.assertEqual(run.records(), 3)
            self.assertEqual(len(path.read_text().splitlines()), 1)
            with patch.object(sky.skydive.Run, "keep_endpoint", side_effect=OSError("copy failed")):
                with self.assertRaises(OSError):
                    run.keep_endpoint()
            self.assertEqual(len(path.read_text().splitlines()), 1)
            run.ck_store.prune.assert_not_called()
            with patch.object(sky.skydive.Run, "keep_endpoint"):
                run.keep_endpoint()
            self.assertEqual(len(path.read_text().splitlines()), 3)
            run.ck_store.prune.assert_called_once_with(3, inputs.KEEP_CHECKPOINTS)

    def test_clock_checks(self):
        with self.assertRaisesRegex(ValueError, "monotonic"):
            timing.span(3, 2)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            timing.one("event 1\nevent 2\n", "event ")
        s = dict(root_input_outside_s=1., root_updates_s=1., root_termination_s=0.)
        order = ("begin parameters blocks grid input load_begin memory constructor setup workspace_create "
                 "initialized updates_begin updates_end loop_end summary output decision snapshot cleanup diagnostics end")
        marks = {v: i*10**9 for i, v in enumerate(order.split())}
        parts = timing.body(marks, s, "resident", False, False, False)
        self.assertEqual(sum(parts.values()), 20.)
        self.assertEqual((parts["read"], parts["updates"], parts["write"]), (1., 1., 0.))
        with self.assertRaisesRegex(ValueError, "unexpected"):
            timing.body(marks, s, "resident", False, False, True)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            timing.body(marks, s | dict(root_updates_s=2.), "resident", False, False, False)


FAKE = r"""
import socket, struct, sys
with socket.socket(socket.AF_UNIX) as c:
    c.connect('\0'+sys.argv[1])
    c.sendall(b'R')
    while True:
        n, = struct.unpack('!I', c.recv(4, socket.MSG_WAITALL))
        if n == 0:
            break
        v = c.recv(n, socket.MSG_WAITALL).split(b'\0')
        if v[4] == b'fail':
            sys.exit(12)
        if v[0] != b'mpi':
            c.sendall(b'?')
            assert c.recv(1) == v[4]
        c.sendall(b'K')
"""


@unittest.skipUnless(sys.platform == "linux", "abstract AF_UNIX sockets")
class LinuxSession(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.program = sys.executable
        self.opts = dict(max_steps=5, box_min=["0"], box_max=["1"])
        self.run = Namespace(dir=self.root, times={}, stride=3, opts=self.opts, execution="resident",
                             dynamical_sdp=self.program, ck_store=Namespace(current_generation=lambda: 1))

    def client(self):
        obj = worker.Session(self.run)
        def launch(argv, *args):
            return subprocess.Popen([sys.executable, "-c", FAKE, argv[2]])
        obj._launch = Mock(side_effect=launch)
        self.addCleanup(obj.close, failed=True)
        return obj

    def test_one_launch_and_clean_stop(self):
        w = self.client()
        for i, flag in enumerate(("D", "M", "D", "M", "D"), 1):
            self.assertEqual(w([self.program, flag], 2, self.root/f"request {i}"), 0)
            w.commit(dict(x="0.1"), i, Namespace(verdict="stepped", ext_step=["0"]))
            self.assertEqual(w.durable, flag == "D")
        with self.assertRaisesRegex(StepFailed, "layout changed"):
            w([self.program, "D"], 3, self.root/"failed")
        p = w.proc
        w.close()
        w.close()
        w._launch.assert_called_once()
        self.assertEqual(p.poll(), 0)
        self.assertEqual(w.info["calls"], 5)
        self.assertFalse(w.info["failed"])

    def test_dead_worker_never_acks(self):
        self.run.execution = "mpi"
        w = self.client()
        self.assertEqual(w([self.program, "ok"], 2, self.root/"one"), 0)
        with self.assertRaisesRegex(StepFailed, "session"):
            w([self.program, "fail"], 2, self.root/"bad")
        w.close(failed=True)
        self.assertNotEqual(w.info["code"], 0)
        w._launch.assert_called_once()

    def test_periodic_checkpoint_forces_publication(self):
        w = self.client()
        w([self.program, "D"], 2, self.root/"intermediate")
        # SDPB's independent checkpointInterval elapsed during a non-boundary call.
        self.run.ck_store.current_generation = lambda: 2
        w.commit({"x": "0.2"}, 2, Namespace(verdict="stepped", ext_step=["0"]))
        self.assertTrue(w.durable)
        w.close()
