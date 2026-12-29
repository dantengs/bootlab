"""Linux IPC tests with tiny synthetic archives. No production inputs or MPI required."""
from contextlib import ExitStack
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bootlab import execute, inputs, sdpx_memory as mem, sdpx_o2 as o2, sdpx_skydive, skydive_step


def points():
    return skydive_step.points(o2.AXES, dict(zip(o2.AXES, o2.REFERENCE)), "1e-30")


def fake(panel):
    import fcntl
    fd = os.memfd_create("test", os.MFD_ALLOW_SEALING)
    hashes = {}
    with os.fdopen(fd, "wb", closefd=False) as stream, tarfile.open(fileobj=stream, mode="w") as tar:
        for name in sorted(mem.MEMBERS):
            data = {"id": panel}
            if name == "control.json":
                data = {"num_blocks": 34}
            if name == "objectives.json":
                data = {"constant": "-3e-72", "b": ["0"] * 146}
            raw = json.dumps(data).encode()
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
            hashes[name] = hashlib.sha256(raw).hexdigest()
    fcntl.fcntl(fd, getattr(fcntl, "F_ADD_SEALS", 1033), 15)
    return dict(schema="sdpx-o2-memfd/1", precision=512, piv=119, sigma_anchor=[0.515, 1.508],
                fd=fd, size=os.fstat(fd).st_size, files=hashes, layout="a" * 64, objective_offset="-3e-72",
                setup_s=0., build_s=0., convert_s=0., memory_s=0., **{"lambda": 11})


@unittest.skipUnless(sys.platform == "linux" and hasattr(os, "memfd_create"), "Linux memfd")
class Stream(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.worker = self.root / "worker"
        self.worker.write_text(f"""#!{sys.executable}
import json, os, sys
sys.path.insert(0, {str(Path(__file__).parent)!r})
from test_sdpx_memory import fake
assert '--no-cascade' in sys.argv and sys.argv[-2:] == ['--mode', 'skydive']
assert os.environ['OPENBLAS_NUM_THREADS'] == '1'
previous = None
for i, line in enumerate(sys.stdin):
    if previous is not None:
        os.close(previous)
    row = fake(line)
    previous = row['fd']
    print(json.dumps(dict(row, point=json.loads(line), index=i)), flush=True)
""")
        self.worker.chmod(0o700)
        self.workers = mem.Workers()
        self.addCleanup(self.workers.close)

    def test_order_warm_reuse_and_endpoint(self):
        with ExitStack() as stack:
            panels = {}
            self.workers.generate(stack, panels, self.worker, points(), self.root, 1, 10)
            pid, = self.workers.processes
            paths, digest = mem.prepare(stack, panels, self.root / "sdp", self.root)
            self.assertEqual(digest, "a" * 64)
            self.assertEqual([p.stem for p in paths.values()], list(mem.NAMES))
            # One worker has reused its FD twice. All three sealed panels still differ.
            for name in reversed(mem.NAMES):
                path = paths[name]
                self.assertEqual(path.stat().st_size, 0)
                with socket.socket(socket.AF_UNIX) as client:
                    client.settimeout(3)
                    client.connect("\0" + path.name)
                    tag, fds, _, _ = socket.recv_fds(client, 1, 1)
                    self.assertEqual(tag, b"1")
                    fd, = fds
                    with os.fdopen(fd, "rb"), mem.archive(fd) as (_, tar):
                        raw = json.load(tar.extractfile("block_data_0.json"))["id"]
                        self.assertEqual(json.loads(raw), list(points()[name].values()))
                        with self.assertRaises(OSError):
                            os.write(fd, b"bad")
            self.workers.generate(stack, {}, self.worker, points(), self.root, 1, 10)
            self.assertEqual(self.workers.processes, [pid])
            self.assertEqual(self.workers.indices[pid], 6)
            manifest = self.root / "sampled/c/sampled.nsv"
            mem.materialize(panels["c"], self.root / "sdp/c", manifest)
        self.assertFalse(any(p.exists() for p in paths.values()))
        names = [Path(s) for s in manifest.read_text().split("\0") if s]
        self.assertEqual({p.name: o2.file_sha256(p) for p in names}, panels["c"][0]["files"])
        for _, fd in panels.values():
            with self.assertRaises(OSError):
                os.fstat(fd)
        self.workers.close()
        self.assertEqual(pid.returncode, 0)

    def test_wrong_point_index_and_corruption(self):
        with ExitStack() as stack:
            panels = {}
            self.workers.generate(stack, panels, self.worker, points(), self.root, 3, 10)
            row, fd = panels["c"]
            for mismatch in (dict(index=1), dict(piv=1), dict(layout="bad"), dict(size=0),
                             dict(point=list(points()["plus_1"].values())), dict(precision=256)):
                with self.subTest(mismatch=mismatch), self.assertRaises(ValueError):
                    mem.check_receipt(row | mismatch, o2.REFERENCE, 0)
            panels["plus_0"][0]["layout"] = "b" * 64
            with self.assertRaisesRegex(ValueError, "layout changed"):
                mem.prepare(stack, panels, self.root / "sdp", self.root)
            row["files"]["objectives.json"] = "a" * 64
            with self.assertRaisesRegex(ValueError, "mismatch"):
                mem.verify((row, fd))
            unsealed = os.memfd_create("mutable", os.MFD_ALLOW_SEALING)
            stack.callback(os.close, unsealed)
            os.ftruncate(unsealed, row["size"])
            with self.assertRaisesRegex(ValueError, "unsealed"):
                mem.pin(stack, os.getpid(), row | dict(fd=unsealed))

    def test_timeout_and_worker_exit(self):
        for code, err in [("import time;time.sleep(5)", execute.Stalled), ("exit(1)", ValueError)]:
            with self.subTest(err=err), ExitStack() as stack:
                self.worker.write_text(f"#!{sys.executable}\n{code}\n")
                try:
                    with self.assertRaises(err):
                        self.workers.generate(stack, {}, self.worker, points(), self.root, 1,
                                              0.01 if err is execute.Stalled else 10)
                finally:
                    for proc in self.workers.processes:
                        if proc.poll() is None:
                            proc.kill()
                    self.workers.close()

    def test_site_and_resume(self):
        gen = dict(program=sys.executable, sha256=o2.file_sha256(sys.executable), transport="memory")
        site = SimpleNamespace(generators={"sdpx-o2": gen}, scratch=self.root, sif="unused",
                               pmp2sdp="unused", dynamical_sdp="dynamical_sdp")
        problem = inputs.load(ROOT / "examples/o2-sdpx/run-left.toml")
        with self.assertRaisesRegex(SystemExit, "single Linux"):
            sdpx_skydive.Skydive(problem, site, SimpleNamespace(multi=True), self.root)
        node = SimpleNamespace(multi=False)
        run = sdpx_skydive.Skydive(problem, site, node, self.root)
        self.assertEqual(run.sdp_size(None), mem.SIZE)
        gen["transport"] = "files"
        with self.assertRaisesRegex(SystemExit, "transport changed"):
            sdpx_skydive.Skydive(problem, site, node, self.root)
        gen["transport"] = "other"
        with self.assertRaisesRegex(SystemExit, "files or memory"):
            sdpx_skydive.Skydive(problem, site, node, self.root)
