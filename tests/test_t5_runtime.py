"""Local-only probes of scratch and job ownership. No Slurm, SSH or real process signalling."""
import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bootlab import bench, cli, execute, report, runtime_hosts, runtime_process, skydive_step


class Runtime(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.run_dir = self.base / "runs" / "example"
        self.run_dir.mkdir(parents=True)
        self.work = self.base / "local disk" / "example"
        self.site = SimpleNamespace(transfer="ssh", python=None, driver_reserve_mb=1000)
        self.node = execute.Node("local", "cpu", 8, 10000)

    def prepare(self):
        execute.prepare_scratch(self.site, self.node, self.run_dir, self.work)

    def test_no_cleanup_without_a_claim_or_outside_it(self):
        with self.assertRaises(execute.StepFailed):
            execute.clear(self.site, self.node, self.run_dir)
        self.prepare()
        for path in (self.run_dir, self.work.parent, self.work / ".." / "other"):
            with self.subTest(path=path), self.assertRaises(execute.StepFailed):
                execute.clear(self.site, self.node, path)
        with self.assertRaisesRegex(SystemExit, "another run"):
            execute.prepare_scratch(self.site, self.node, self.base / "other", self.work)
        (self.work / runtime_hosts._OWNER).unlink()
        with self.assertRaisesRegex(execute.StepFailed, "ownership"):
            execute.clear(self.site, self.node, self.work)
        self.assertTrue(self.run_dir.is_dir())

    def test_recognise_legacy_run_but_not_an_unrelated_folder(self):
        (self.run_dir / "run.toml").touch()
        (self.work / "step_4").mkdir(parents=True)
        with self.assertRaisesRegex(SystemExit, "unowned"):
            self.prepare()
        report.emit(self.run_dir, report.item("scratch", str(self.work)), echo=False)
        other = self.work / "thesis"
        other.mkdir()
        with self.assertRaisesRegex(SystemExit, "unowned"):
            self.prepare()
        other.rmdir()
        self.prepare()
        self.assertTrue((self.work / "step_4").is_dir())
        execute.clear(self.site, self.node, self.work)
        self.assertTrue((self.run_dir / "run.toml").exists())

    def test_hard_link_probe_does_not_touch_stale_paths(self):
        old = self.base / f".bootlab-link-probe-{os.getpid()}"
        other = old.with_name(old.name + ".link")
        old.write_text("original")
        other.write_text("another")
        execute.check_hard_links(self.base)
        self.assertEqual((old.read_text(), other.read_text()), ("original", "another"))
        self.assertEqual(set(self.base.glob(".bootlab-link-probe-*")), {old, other})

    def test_missing_python_only_blocks_srun_copy(self):
        self.site.transfer = "srun"
        self.node.hosts = ["local", "peer"]
        with self.assertRaisesRegex(SystemExit, "site.python"):
            self.prepare()
        self.assertFalse(self.work.exists())
        with mock.patch.object(execute, "on_hosts") as remote, \
                self.assertRaisesRegex(execute.StepFailed, "site.python"):
            execute.distribute(self.site, self.node, self.work)
        remote.assert_not_called()
        with mock.patch.object(execute, "copy_address") as lookup, \
                self.assertRaisesRegex(execute.StepFailed, "site.python"):
            execute.tcp_copy(self.site, self.node, "peer", [], self.work)
        lookup.assert_not_called()
        self.node.shared = True
        self.prepare()
        execute.clear(self.site, self.node, self.work)

    def test_resume_k_zero_rechecked_against_actual_capacity(self):
        mem = dict(node_type="cpu", procs=bench.pmp2sdp_procs(8, 2), precision=512,
                   peak_mb=2000, k=0, measured_at_step=1)
        run = SimpleNamespace(node=self.node, site=self.site, build=SimpleNamespace(sdp_mem=mem),
                              p=SimpleNamespace(solver_precision=lambda: 512),
                              detail_changed=mock.Mock(), pmp2sdp="converter")
        args = (run, 2, {"c": "in", "plus_0": "in2"}, self.work, self.run_dir, 512)
        with mock.patch.object(execute, "build_sdps", return_value=({}, [])) as launch:
            for self.node.mem_mb in (500, 2500):
                with self.assertRaises(execute.StepFailed):
                    skydive_step.build_sdps(*args)
            launch.assert_not_called()
            self.node.mem_mb = 3500
            skydive_step.build_sdps(*args)
            self.assertEqual((run.build.sdp_mem["k"], launch.call_args.args[6]), (1, 1))

    def test_watchdog_never_cancels_other_recent_steps(self):
        site = SimpleNamespace(pmp2sdp="/opt/pmp2sdp", rank_env="r", sif="s", binds=[], driver_reserve_mb=0)
        argv = ["pmp2sdp", "--precision", "512", "--input", "c.nsv", "--output", str(self.work / "c")]
        steps = set()
        for pid, cmd in enumerate((argv, ["env", "echo", *argv], [*argv[:-1], "other"]), 1):
            step = self.base / f"step_{pid}"
            steps.add(step)
            task = step / "user" / "task_0"
            task.mkdir(parents=True)
            (task / "cgroup.procs").write_text(f"{pid}\n")
            (self.base / str(pid)).mkdir()
            (self.base / str(pid) / "cmdline").write_bytes("\0".join(cmd).encode() + b"\0")
        with mock.patch.object(execute, "job_cgroup", return_value=self.base), \
                mock.patch.object(execute, "srun_steps", side_effect=[set(), steps, steps]), \
                mock.patch.object(execute, "start") as start, \
                mock.patch.object(execute, "node_used_mb", return_value=100), \
                mock.patch.object(execute, "step_memory", return_value=(999, 1000, 1000)) as memory, \
                mock.patch.object(execute, "conversion_step",
                                  lambda d, cmds: runtime_process.conversion_step(d, cmds, self.base)), \
                mock.patch.dict(os.environ, {"SLURM_JOB_ID": "42"}), \
                mock.patch.object(execute.subprocess, "run") as cancel:
            start.return_value.poll.return_value = None
            with self.assertRaisesRegex(execute.StepFailed, "wave was cancelled"):
                execute.build_sdps(site, self.node, {"c": "c.nsv"}, self.work, 512, self.run_dir, 1, 1)
        memory.assert_called_once_with(self.base / "step_1")
        cancel.assert_called_once_with(["scancel", "42.1"])

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux procfs")
    def test_legacy_relative_resume_checked_from_driver_cwd(self):
        proc = self.base / "proc"
        process = proc / "42"
        (process / "fd").mkdir(parents=True)
        (process / "cwd").symlink_to(self.run_dir.parent)
        (process / "stat").write_text("42 (a ) b) S 1 42 " + "0 " * 16 + "200\n")
        (process / "cmdline").write_bytes(b"python3\0-m\0bootlab.cli\0resume\0example\0")
        old = {"pid": 42, "pgid": 42}

        def live(**changes):
            return execute.driver_running(self.run_dir, {**old, **changes}, for_stop=True, proc=proc)

        self.assertTrue(live())
        self.assertTrue(live(starttime="200"))
        self.assertFalse(live(starttime="100"))
        self.assertFalse(live(pgid=43))
        lock = self.run_dir / ".driver.lock"
        lock.touch()
        (process / "fd" / "4").symlink_to(lock)
        self.assertTrue(live())
        (process / "cwd").unlink()
        self.assertTrue(live())
        (process / "cmdline").write_bytes(b"cat\0.driver.lock\0")
        with self.assertRaisesRegex(SystemExit, "cannot verify"):
            live()
        (process / "cmdline").write_bytes(b"python3\0-I\0-c\0" + cli.BOOT.encode() + b"\0/src\0regress\0run\0a.toml\0")
        self.assertTrue(live())
        prefix = b"/lib/ld-linux-x86-64.so.2\0--library-path\0/so\0--argv0\0bin/python3\0"
        (process / "cmdline").write_bytes(prefix + (process / "cmdline").read_bytes())
        self.assertTrue(live())

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux procfs")
    def test_stop_rechecks_identity_before_signals(self):
        info = dict(pid=42, pgid=42, host=socket.gethostname().split(".")[0])
        (self.run_dir / "driver.pid").write_text(json.dumps(info))
        with mock.patch.object(execute, "driver_running", side_effect=[True, False]) as identity, \
                mock.patch.object(cli.inputs, "load", return_value=SimpleNamespace(run={}, builtin=False)), \
                mock.patch.object(execute, "site_name", return_value="local"), \
                mock.patch.object(execute, "load_site", return_value=SimpleNamespace(dynamical_sdp="dive")), \
                mock.patch.object(execute, "solver_ranks", return_value=[43]), \
                mock.patch.object(os, "kill") as kill, mock.patch.object(os, "killpg") as group:
            cli.cmd_stop(SimpleNamespace(run_dir=self.run_dir, wait=0))
        self.assertEqual(identity.call_count, 2)
        kill.assert_not_called()
        group.assert_not_called()

    def test_stop_signals_the_selected_solver_ranks(self):
        info = dict(pid=42, pgid=42, host=socket.gethostname().split('.')[0])
        (self.run_dir / 'driver.pid').write_text(json.dumps(info))
        problem = SimpleNamespace(run={'feasibility': {}}, builtin=False)
        site = SimpleNamespace(dynamical_sdp='dynamical_sdp', sdpb='/opt/bin/sdpb')
        with mock.patch.object(execute, 'driver_running', return_value=True), \
                mock.patch.object(cli.inputs, 'load', return_value=problem), \
                mock.patch.object(execute, 'site_name', return_value='local'), \
                mock.patch.object(execute, 'load_site', return_value=site), \
                mock.patch.object(execute, 'solver_ranks', return_value=[43, 44]) as ranks, \
                mock.patch.object(execute, 'group_alive', return_value=False), \
                mock.patch.object(os, 'kill') as kill, mock.patch.object(os, 'killpg', create=True) as group:
            for run, program in [({'feasibility': {}}, 'sdpb_3.1.0'),
                                 ({'feasibility': {'sdpb_version': '3.0sky'}}, 'sdpb_3.0sky'),
                                 ({'skydive': {}}, 'dynamical_sdp')]:
                problem.run = run
                cli.cmd_stop(SimpleNamespace(run_dir=self.run_dir, wait=0))
                ranks.assert_called_once_with(42, program)
                self.assertEqual(kill.call_args_list, [mock.call(43, cli.signal.SIGTERM), mock.call(44, cli.signal.SIGTERM)])
                ranks.reset_mock()
                kill.reset_mock()
            problem.run = {'feasibility': {'sdpb_version': '3.0sky'}}
            (self.run_dir / 'feasibility-inputs.json').write_text(json.dumps(
                {'pmp2sdp': 'pmp2sdp_3.1.0', 'sdpb': 'sdpb_3.1.0'}))
            cli.cmd_stop(SimpleNamespace(run_dir=self.run_dir, wait=0))
            ranks.assert_called_once_with(42, 'sdpb_3.1.0')
        group.assert_not_called()

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux path semantics")
    def test_local_replaced_parent_and_old_links_refused(self):
        other = self.base / "other"
        (other / "step_2").mkdir(parents=True)
        self.work.parent.mkdir()
        self.work.symlink_to(other)
        with self.assertRaisesRegex(SystemExit, "symlink"):
            self.prepare()
        self.work.unlink()
        self.prepare()
        (self.work / "wide").symlink_to(other)
        with self.assertRaisesRegex(execute.StepFailed, "symlink"):
            execute.clear(self.site, self.node, self.work / "wide" / "step_2")
        self.assertTrue((other / "step_2").is_dir())

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux path semantics")
    def test_peer_symlink_rejected_on_claim_and_repeat_cleanup(self):
        self.node.hosts = ["local", "peer"]
        peer = self.base / "peer disk" / self.work.name
        victim = self.base / "history"
        (victim / "step_1").mkdir(parents=True)
        peer.parent.mkdir()
        peer.symlink_to(victim)

        def emulate(site, node, script, hosts):
            self.assertEqual(hosts, ["peer"])
            translated = script.replace(str(self.work.parent), str(peer.parent))
            r = subprocess.run(["bash", "-c", translated], capture_output=True)
            if r.returncode:
                raise execute.StepFailed(r.stderr.decode())

        with mock.patch.object(runtime_hosts, "on_hosts", emulate):
            with self.assertRaises(execute.StepFailed):
                self.prepare()
            peer.unlink()
            self.prepare()
            (self.work / "step_1").mkdir()
            (peer / "step_1").mkdir()
            execute.discard_step(self.site, self.node, self.work / "step_1")
            self.assertFalse((peer / "step_1").exists())
            self.assertFalse((self.work / "step_1").exists())
            peer.rename(peer.with_name("claimed"))
            peer.symlink_to(victim)
            with self.assertRaises(execute.StepFailed):
                execute.discard_step(self.site, self.node, self.work / "step_1")
            self.assertTrue((victim / "step_1").exists())

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux shell probe")
    def test_probe_preserves_pid_collision_and_only_expands_variables(self):
        def emulate(site, node, script, hosts):
            setup = 'old="$ROOT/.bootlab-probe-$$"; mkdir "$old"; echo sentinel > "$old/f"\n'
            # srun tags stdout and stderr together; an unset variable cannot add a stray error line.
            r = subprocess.run(["bash", "-c", setup + script], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, check=True,
                               cwd=self.base, env={"ROOT": str(self.base), "PATH": os.environ["PATH"]})
            return {"local": r.stdout.decode()}

        with mock.patch.object(runtime_hosts, "on_hosts", emulate):
            values = execute.probe_dirs(self.site, self.node,
                                        ["$ROOT", "$ROOT/$(touch wrong)", "$TMPDIR", "$ROOT/$UNSET"], ["local"])
        self.assertEqual([v[1] for v in values["local"]], ["1", "1", "0", "0"])
        self.assertFalse((self.base / "wrong").exists())
        old, = self.base.glob(".bootlab-probe-*")
        self.assertEqual((old / "f").read_text().strip(), "sentinel")
